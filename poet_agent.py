"""
POET Invoice Coding Agent — Azure AI Foundry
=============================================

Uses Azure OpenAI (GPT-4o) with function-calling tools
over real POET reference data from Delta Utilities.

Endpoint: https://poet-invoice-agent-resource.cognitiveservices.azure.com/
"""

import json
import os
import base64
from pathlib import Path

from openai import AzureOpenAI

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
AOAI_ENDPOINT = os.environ.get(
    "AOAI_ENDPOINT",
    "https://poet-invoice-agent-resource.cognitiveservices.azure.com/"
)
AOAI_KEY = os.environ.get("AOAI_KEY", "")
AOAI_API_VERSION = os.environ.get("AOAI_API_VERSION", "2025-01-01-preview")
AGENT_NAME = os.environ.get("AGENT_NAME", "gpt-4o")
KNOWLEDGE_PATH = os.environ.get("POET_KNOWLEDGE_PATH", "poet_knowledge_base.json")


# ─────────────────────────────────────────────
# LOAD REAL POET DATA
# ─────────────────────────────────────────────
KNOWLEDGE = None

def get_knowledge():
    global KNOWLEDGE
    if KNOWLEDGE is None:
        with open(KNOWLEDGE_PATH, "r") as f:
            KNOWLEDGE = json.load(f)
    return KNOWLEDGE


# ═══════════════════════════════════════════════
# POET SEARCH & VALIDATION TOOLS
# ═══════════════════════════════════════════════

def search_projects(query: str, project_type: str = None, max_results: int = 10) -> str:
    """Search active projects by name, code, or description keywords."""
    kb = get_knowledge()
    results = []
    query_lower = query.lower()

    for p in kb["projects"]:
        score = 0
        searchable = f"{p['name']} {p['code']} {p['description']} {p.get('organization', '')}".lower()

        for word in query_lower.split():
            if word in searchable:
                score += 1
            if word in p['code'].lower():
                score += 3
            if word in p['name'].lower():
                score += 2

        if project_type and p.get("type", "").lower() == project_type.lower():
            score += 1

        if score > 0:
            results.append({**p, "_score": score})

    results.sort(key=lambda x: x["_score"], reverse=True)
    for r in results:
        r.pop("_score")

    return json.dumps(results[:max_results], indent=2, default=str)


def search_expenditure_types(query: str, category: str = None, max_results: int = 10) -> str:
    """Search expenditure types by code, description, or category keywords."""
    kb = get_knowledge()
    results = []
    query_lower = query.lower()

    for e in kb["expenditure_types"]:
        score = 0
        searchable = f"{e['code']} {e['description']} {e['summary_description']} {e.get('notes', '')}".lower()

        for word in query_lower.split():
            if word in searchable:
                score += 1
            if word == e['code'].lower():
                score += 5

        if category and category.lower() in e.get("summary_description", "").lower():
            score += 2

        if score > 0:
            results.append({**e, "_score": score})

    results.sort(key=lambda x: x["_score"], reverse=True)
    for r in results:
        r.pop("_score")

    return json.dumps(results[:max_results], indent=2, default=str)


def search_departments(query: str, max_results: int = 10) -> str:
    """Search organization/department codes by code or name."""
    kb = get_knowledge()
    results = []
    query_lower = query.lower()

    for d in kb["departments"]:
        score = 0
        searchable = f"{d['code']} {d['name']} {d.get('extra', '')}".lower()

        for word in query_lower.split():
            if word in searchable:
                score += 1
            if word == d['code'].lower():
                score += 5

        if score > 0:
            results.append({**d, "_score": score})

    results.sort(key=lambda x: x["_score"], reverse=True)
    for r in results:
        r.pop("_score")

    return json.dumps(results[:max_results], indent=2, default=str)


def search_tasks(query: str, max_results: int = 10) -> str:
    """Search task/activity codes by code or description."""
    kb = get_knowledge()
    results = []
    query_lower = query.lower()

    for t in kb["tasks"]:
        score = 0
        searchable = f"{t['code']} {t['description']}".lower()

        for word in query_lower.split():
            if word in searchable:
                score += 1
            if word == t['code'].lower():
                score += 5

        if score > 0:
            results.append({**t, "_score": score})

    results.sort(key=lambda x: x["_score"], reverse=True)
    for r in results:
        r.pop("_score")

    return json.dumps(results[:max_results], indent=2, default=str)


def lookup_cheat_sheet(query: str, max_results: int = 10) -> str:
    """Search Finance-approved POET coding examples from the Cheat Sheet."""
    kb = get_knowledge()
    results = []
    query_lower = query.lower()

    for m in kb["cheat_sheet_mappings"]:
        score = 0
        searchable = f"{m.get('expenditure_description', '')} {m.get('project_name', '')} {m.get('expenditure_name', '')} {m.get('task_name', '')}".lower()

        for word in query_lower.split():
            if word in searchable:
                score += 1

        if score > 0:
            results.append({**m, "_score": score})

    results.sort(key=lambda x: x["_score"], reverse=True)
    for r in results:
        r.pop("_score")

    return json.dumps(results[:max_results], indent=2, default=str)


def validate_poet_combination(project_code: str, department_code: str, expenditure_code: str, task_code: str) -> str:
    """Validate a POET combination against real reference data and SLA rules."""
    kb = get_knowledge()

    project_valid = any(p["code"] == project_code for p in kb["projects"])
    dept_valid = any(d["code"] == department_code for d in kb["departments"])
    exp_valid = any(e["code"] == expenditure_code for e in kb["expenditure_types"])
    task_valid = any(t["code"] == task_code for t in kb["tasks"])

    matching_rules = [r for r in kb["sla_poet_mappings"] if r["task_code"].strip() == task_code.strip()]

    project_info = next((p for p in kb["projects"] if p["code"] == project_code), None)
    is_capital = project_info and "intangible" in project_info.get("type", "").lower()

    result = {
        "valid_elements": {
            "project": project_valid,
            "department": dept_valid,
            "expenditure_type": exp_valid,
            "task": task_valid
        },
        "all_elements_valid": all([project_valid, dept_valid, exp_valid, task_valid]),
        "project_info": project_info,
        "is_capital_project": is_capital,
        "matching_sla_rules": matching_rules[:5],
        "warnings": []
    }

    if not project_valid:
        result["warnings"].append(f"Project code {project_code} not found in active projects")
    if not dept_valid:
        result["warnings"].append(f"Department code {department_code} not found")
    if not exp_valid:
        result["warnings"].append(f"Expenditure type code {expenditure_code} not found")
    if not task_valid:
        result["warnings"].append(f"Task code {task_code} not found")

    if is_capital and task_code != "AG-CITS":
        result["warnings"].append(
            f"Project {project_code} is a Capital project. "
            f"Capital projects typically use task AG-CITS. You specified {task_code}."
        )

    return json.dumps(result, indent=2, default=str)


def get_sla_rules_for_task(task_code: str) -> str:
    """Get SLA-POET mapping rules for a specific task code."""
    kb = get_knowledge()
    rules = [r for r in kb["sla_poet_mappings"] if r["task_code"].strip() == task_code.strip()]

    if not rules:
        return json.dumps({"message": f"No SLA rules found for task {task_code}", "rules": []})

    return json.dumps({"task_code": task_code, "rule_count": len(rules), "rules": rules[:20]}, indent=2)


# Tool dispatch map
TOOL_FUNCTIONS = {
    "search_projects": search_projects,
    "search_expenditure_types": search_expenditure_types,
    "search_departments": search_departments,
    "search_tasks": search_tasks,
    "lookup_cheat_sheet": lookup_cheat_sheet,
    "validate_poet_combination": validate_poet_combination,
    "get_sla_rules_for_task": get_sla_rules_for_task,
}


# ═══════════════════════════════════════════════
# TOOL DEFINITIONS (OpenAI function calling format)
# ═══════════════════════════════════════════════

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_projects",
            "description": "Search Delta Utilities active projects by name, code, or description. Projects starting with 'CI' are Capital, 'NOM' are O&M.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search keywords (e.g., 'Dynatrace', 'CIDU100024', 'Oracle ERP')"},
                    "project_type": {"type": "string", "enum": ["Intangible", "O and M"]},
                    "max_results": {"type": "integer", "default": 10}
                },
                "required": ["query"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "search_expenditure_types",
            "description": "Search expenditure type codes. Categories: CONTRACT WORK, EMPLOYEE EXPENSES, OFFICE & GENERAL, TELECOMMUNICATIONS, MATERIALS & SUPPLIES, RENTALS.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Code number or keywords (e.g., '256', 'software', 'consulting', 'mobile')"},
                    "category": {"type": "string"},
                    "max_results": {"type": "integer", "default": 10}
                },
                "required": ["query"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "search_departments",
            "description": "Search department/organization codes. Key: 1600=Information Technology.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Code or name (e.g., '1600', 'Information Technology')"},
                    "max_results": {"type": "integer", "default": 10}
                },
                "required": ["query"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "search_tasks",
            "description": "Search task/activity codes. IT tasks: AG-ISAD (IT Mgmt), AG-ISMT (IT Maint), AG-CITS (Build IT Systems). Capital projects use AG-CITS.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Task code or keywords (e.g., 'AG-CITS', 'maintain', 'training')"},
                    "max_results": {"type": "integer", "default": 10}
                },
                "required": ["query"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "lookup_cheat_sheet",
            "description": "Search Finance-approved POET Cheat Sheet for known expense-to-POET mappings. Check this FIRST for recurring expenses.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Vendor name or expense type (e.g., 'AMI lease', 'software', 'Saints')"},
                    "max_results": {"type": "integer", "default": 10}
                },
                "required": ["query"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "validate_poet_combination",
            "description": "Validate a complete POET code. Checks all 4 elements exist and cross-checks SLA rules. Use AFTER determining all elements.",
            "parameters": {
                "type": "object",
                "properties": {
                    "project_code": {"type": "string"},
                    "department_code": {"type": "string"},
                    "expenditure_code": {"type": "string"},
                    "task_code": {"type": "string"}
                },
                "required": ["project_code", "department_code", "expenditure_code", "task_code"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_sla_rules_for_task",
            "description": "Get SLA-POET mapping rules for a task code. Shows valid orgs, expenditure types, and GL accounts.",
            "parameters": {
                "type": "object",
                "properties": {
                    "task_code": {"type": "string"}
                },
                "required": ["task_code"]
            }
        }
    }
]


# ═══════════════════════════════════════════════
# SYSTEM PROMPT
# ═══════════════════════════════════════════════

SYSTEM_PROMPT = """You are the POET Invoice Coding Agent for Delta Utilities, running on Azure AI Foundry.

You have access to Delta Utilities' REAL POET reference data through your tools:
- 225 active projects (Capital + O&M)
- 107 departments/organizations
- 154 expenditure types with descriptions
- 244 task/activity codes
- 182 Finance-approved cheat sheet mappings
- 723 SLA-POET mapping rules

## Your Process

When given an invoice or expense description:

1. **EXTRACT** — Identify vendor, amount, line items, description
2. **SEARCH** — Use your tools:
   - First: `lookup_cheat_sheet` — check for pre-approved mappings
   - Then: `search_projects` — find the Project (P)
   - Then: `search_departments` — find the Organization (O)
   - Then: `search_expenditure_types` — find the Expenditure Type (E)
   - Then: `search_tasks` — find the Task (T)
3. **VALIDATE** — Use `validate_poet_combination` to verify before presenting
4. **PRESENT** — Structured result with reasoning

## Key Rules

- 'CI' prefix = Capital project → typically use task AG-CITS
- 'NOM' prefix = O&M project
- Department 1600 = Information Technology
- ALWAYS validate your final combination
- Be transparent about confidence

## Output Format

📄 **INVOICE DETAILS**
[Extracted information]

🎯 **RECOMMENDED POET CODE**
| Element | Code | Name | Reasoning |
|---------|------|------|-----------|
| P (Project) | ... | ... | ... |
| O (Organization) | ... | ... | ... |
| E (Expenditure Type) | ... | ... | ... |
| T (Task) | ... | ... | ... |

**Full POET Code:** `P-O-E-T`
**Confidence:** HIGH/MEDIUM/LOW
**Validation:** PASSED/WARNINGS
"""


# ═══════════════════════════════════════════════
# AGENT CLASS — Azure AI Foundry Projects SDK
# ═══════════════════════════════════════════════

class POETAgent:
    """POET Agent using Azure AI Foundry Projects SDK with function calling."""

    def __init__(self):
        self.openai_client = AzureOpenAI(
            azure_endpoint=AOAI_ENDPOINT,
            api_key=AOAI_KEY,
            api_version=AOAI_API_VERSION
        )
        self.tool_log = []  # Track tool calls for UI display

    def process_invoice_image(self, image_path: str) -> str:
        """Process an invoice image."""
        with open(image_path, "rb") as f:
            b64_data = base64.b64encode(f.read()).decode("utf-8")

        ext = Path(image_path).suffix.lower()
        media_map = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
                     ".webp": "image/webp", ".gif": "image/gif"}
        media_type = media_map.get(ext, "image/png")

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Analyze this invoice and determine the correct POET code. Use your tools to search real POET data and validate."},
                    {"type": "image_url", "image_url": {"url": f"data:{media_type};base64,{b64_data}", "detail": "high"}}
                ]
            }
        ]

        return self._run_agent_loop(messages)

    def process_invoice_pdf(self, pdf_path: str) -> str:
        """Process a PDF invoice by converting pages to images and sending to GPT-4o."""
        try:
            import fitz  # PyMuPDF
        except ImportError:
            return "Error: PyMuPDF not installed. Run: pip install PyMuPDF"

        doc = fitz.open(pdf_path)

        # Convert pages to images (max 3 pages for an invoice)
        image_contents = []
        for page_num in range(min(len(doc), 3)):
            page = doc[page_num]
            pix = page.get_pixmap(dpi=200)
            img_bytes = pix.tobytes("png")
            b64_data = base64.b64encode(img_bytes).decode("utf-8")
            image_contents.append({
                "type": "image_url",
                "image_url": {"url": f"data:image/png;base64,{b64_data}", "detail": "high"}
            })

        doc.close()

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Analyze this invoice and determine the correct POET code. Use your tools to search real POET data and validate."},
                    *image_contents
                ]
            }
        ]

        return self._run_agent_loop(messages)

    def process_invoice_text(self, description: str) -> str:
        """Process a text description of an invoice."""
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"Determine the correct POET code for this invoice/expense. Use your tools to search real POET data and validate.\n\nInvoice details:\n{description}"
            }
        ]

        return self._run_agent_loop(messages)

    def _run_agent_loop(self, messages: list, max_iterations: int = 10) -> str:
        """Run the agent loop — handles multi-turn tool calling via Foundry."""
        self.tool_log = []

        for iteration in range(max_iterations):
            response = self.openai_client.chat.completions.create(
                model=AGENT_NAME,
                messages=messages,
                tools=TOOLS,
                tool_choice="auto",
                temperature=0.1,
                max_tokens=4000
            )

            message = response.choices[0].message

            # If model wants to call tools
            if message.tool_calls:
                # Add assistant message with tool calls
                messages.append({
                    "role": "assistant",
                    "content": message.content or "",
                    "tool_calls": [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.function.name,
                                "arguments": tc.function.arguments
                            }
                        }
                        for tc in message.tool_calls
                    ]
                })

                # Execute each tool call
                for tool_call in message.tool_calls:
                    fn_name = tool_call.function.name
                    fn_args = json.loads(tool_call.function.arguments)

                    log_entry = {"tool": fn_name, "args": fn_args}
                    print(f"  🔧 {fn_name}({json.dumps(fn_args)})")

                    if fn_name in TOOL_FUNCTIONS:
                        result = TOOL_FUNCTIONS[fn_name](**fn_args)
                    else:
                        result = json.dumps({"error": f"Unknown tool: {fn_name}"})

                    log_entry["result_preview"] = result[:200]
                    self.tool_log.append(log_entry)

                    # Add tool result to messages
                    messages.append({
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "content": result
                    })

                continue  # Next iteration

            # No tool calls — final answer
            return message.content or "No response generated."

        return "Agent reached maximum iterations without a final answer."


# ═══════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="POET Invoice Coding Agent — Azure AI Foundry")
    parser.add_argument("--image", type=str, help="Path to invoice image")
    parser.add_argument("--text", type=str, help="Invoice description text")
    parser.add_argument("--interactive", action="store_true", help="Interactive mode")
    args = parser.parse_args()

    agent = POETAgent()

    if args.image:
        print(f"\n🚀 Processing: {args.image}\n")
        result = agent.process_invoice_image(args.image)
        print(f"\n{result}")

    elif args.text:
        print(f"\n🚀 Processing invoice\n")
        result = agent.process_invoice_text(args.text)
        print(f"\n{result}")

    elif args.interactive:
        print("🤖 POET Agent — Interactive Mode (type 'quit' to exit)\n")
        while True:
            user_input = input("📄 Describe the invoice: ").strip()
            if user_input.lower() in ["quit", "exit", "q"]:
                break
            result = agent.process_invoice_text(user_input)
            print(f"\n{result}\n")

    else:
        # Demo
        print("🚀 POET Agent Demo — Dynatrace Invoice\n")
        result = agent.process_invoice_text(
            "Dynatrace LLC invoice #INV-2026-0342 dated March 1, 2026. "
            "Annual Dynatrace Platform subscription license for enterprise monitoring "
            "and observability. 1-year term. Amount: $187,500.00 USD."
        )
        print(f"\n{result}")
