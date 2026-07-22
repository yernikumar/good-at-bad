"""
billing_agent.py
=================
A single-file LangGraph agent for billing information updates.

- Behavior/rules come from SKILL.md (loaded as the system prompt).
- Data is an in-memory mock store (mirrors billing_data.pdf).
- LLM calls go through LiteLLM to a Gemini model served by your gateway.

SETUP
-----
    pip install langgraph langchain-core litellm pdfplumber --break-system-packages

    Edit the CONNECTION CONFIG section below with your API base / key / model,
    and make sure SKILL.md and billing_data.pdf sit next to this script (or
    change the paths below to point at them).

RUN
---
    python billing_agent.py

NOTE ON "NO HARDCODED DATA"
----------------------------
Nothing in the DATA or BEHAVIOR is hardcoded:
  - Agent behavior/rules  -> loaded from SKILL_PATH (SKILL.md) at startup
  - Customer/billing data -> parsed from BILLING_PDF_PATH at startup (via pdfplumber)
Only the connection config below (API base/key/model, file paths) is set
directly in code, as requested.
"""

import re
import sys
import json
import uuid
from pathlib import Path
from typing import Annotated, TypedDict

import pdfplumber
import litellm

# ---------------------------------------------------------------------------
# 0. CONNECTION CONFIG (set directly here)
# ---------------------------------------------------------------------------

LITELLM_API_BASE = "https://vz-genai-llm-gateway-litellm.verizon.com"
LITELLM_API_KEY = "sk-L5SG3UrZzKFbzOAg1zExFw"
MODEL = "gemini-1.5-pro"          # match the model name configured on your gateway

SKILL_PATH = Path("/content/SKILL.md")
BILLING_PDF_PATH = Path("/content/billing_data.pdf")
from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages

# ---------------------------------------------------------------------------
# 1. LOAD SKILL DOC
# ---------------------------------------------------------------------------

if not SKILL_PATH.exists():
    sys.exit(f"ERROR: SKILL.md not found at '{SKILL_PATH}'.")
if not BILLING_PDF_PATH.exists():
    sys.exit(f"ERROR: Billing data PDF not found at '{BILLING_PDF_PATH}'.")

SKILL_TEXT = SKILL_PATH.read_text()

SYSTEM_PROMPT = f"""You are a billing support assistant. Follow the rules and
conversation flow defined in the skill document below EXACTLY. Always use the
provided tools to read or change real account data — never invent balances,
charges, or account details.

--- SKILL DOCUMENT (SKILL.md) ---
{SKILL_TEXT}
--- END SKILL DOCUMENT ---
"""

# ---------------------------------------------------------------------------
# 2. DATA STORE — parsed from BILLING_PDF_PATH at startup (nothing hardcoded)
# ---------------------------------------------------------------------------

def _money_to_float(s: str) -> float:
    return float(re.sub(r"[^0-9.\-]", "", s or "0") or 0)


def load_db_from_pdf(pdf_path: Path) -> dict:
    """
    Parses the billing PDF's three tables (Customer Accounts, Billing
    Addresses, Recent Charges) into the same DB structure the agent's
    tools operate on. Expected columns per table:

      Customer Accounts: Customer ID | Name | Email | Payment Method | Autopay | Balance Due
      Billing Addresses: Customer ID | Address
      Recent Charges:    Charge ID | Customer ID | Date | Description | Amount | Status
    """
    db: dict = {}
    addresses: dict = {}
    charges_by_customer: dict = {}

    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            for table in page.extract_tables():
                if not table or len(table) < 2:
                    continue
                header = [(h or "").strip() for h in table[0]]
                rows = table[1:]

                if header[:2] == ["Customer ID", "Name"]:
                    for row in rows:
                        cust_id, name, email, payment_method, autopay, balance_due = row
                        db[cust_id] = {
                            "name": name,
                            "email": email,
                            "payment_method": payment_method,
                            "autopay": (autopay or "").strip().upper() == "ON",
                            "balance_due": _money_to_float(balance_due),
                            "address": "",
                            "charges": [],
                        }

                elif header[:2] == ["Customer ID", "Address"]:
                    for row in rows:
                        cust_id, address = row
                        addresses[cust_id] = address

                elif header[:2] == ["Charge ID", "Customer ID"]:
                    for row in rows:
                        charge_id, cust_id, date, description, amount, status = row
                        charges_by_customer.setdefault(cust_id, []).append({
                            "charge_id": charge_id,
                            "date": date,
                            "description": description,
                            "amount": _money_to_float(amount),
                            "status": status,
                        })

    for cust_id, acct in db.items():
        acct["address"] = addresses.get(cust_id, "")
        acct["charges"] = charges_by_customer.get(cust_id, [])

    if not db:
        sys.exit(
            f"ERROR: No customer account table found in '{pdf_path}'. "
            f"Check the PDF matches the expected table format (see SKILL.md)."
        )
    return db


DB = load_db_from_pdf(BILLING_PDF_PATH)
DISPUTES = {}  # dispute_id -> dispute record, populated at runtime

# ---------------------------------------------------------------------------
# 3. TOOLS (business logic)
# ---------------------------------------------------------------------------

def get_billing_info(customer_id: str) -> dict:
    """Fetch a customer's current billing profile and recent charges."""
    acct = DB.get(customer_id)
    if not acct:
        return {"error": f"No account found for customer_id '{customer_id}'."}
    return {"customer_id": customer_id, **acct}


def update_payment_method(customer_id: str, card_number: str, exp_month: int, exp_year: int) -> dict:
    """Update the payment method (card) on a customer's account."""
    acct = DB.get(customer_id)
    if not acct:
        return {"error": f"No account found for customer_id '{customer_id}'."}

    digits = card_number.replace(" ", "").replace("-", "")
    if not digits.isdigit() or len(digits) != 16:
        return {"error": "card_number must be 16 digits."}
    if not (1 <= exp_month <= 12):
        return {"error": "exp_month must be between 1 and 12."}

    last4 = digits[-4:]
    acct["payment_method"] = f"Card ****{last4} (exp {exp_month:02d}/{exp_year})"
    return {"success": True, "customer_id": customer_id, "payment_method": acct["payment_method"]}


def update_billing_address(customer_id: str, address: str) -> dict:
    """Update the billing address on a customer's account."""
    acct = DB.get(customer_id)
    if not acct:
        return {"error": f"No account found for customer_id '{customer_id}'."}
    if not address or len(address.strip()) < 5:
        return {"error": "address looks invalid, please provide a full address."}

    acct["address"] = address.strip()
    return {"success": True, "customer_id": customer_id, "address": acct["address"]}


def set_autopay(customer_id: str, enabled: bool) -> dict:
    """Turn autopay on or off for a customer's account."""
    acct = DB.get(customer_id)
    if not acct:
        return {"error": f"No account found for customer_id '{customer_id}'."}

    acct["autopay"] = bool(enabled)
    return {"success": True, "customer_id": customer_id, "autopay": acct["autopay"]}


def file_dispute(customer_id: str, charge_id: str, reason: str) -> dict:
    """File a dispute against a specific charge on a customer's account."""
    acct = DB.get(customer_id)
    if not acct:
        return {"error": f"No account found for customer_id '{customer_id}'."}

    charge = next((c for c in acct["charges"] if c["charge_id"] == charge_id), None)
    if not charge:
        return {"error": f"No charge '{charge_id}' found on account '{customer_id}'."}

    dispute_id = f"DSP-{uuid.uuid4().hex[:6].upper()}"
    DISPUTES[dispute_id] = {
        "dispute_id": dispute_id,
        "customer_id": customer_id,
        "charge_id": charge_id,
        "reason": reason,
        "status": "Under review",
    }
    charge["status"] = "Disputed"
    return {"success": True, "dispute_id": dispute_id, "status": "Under review"}


TOOL_FUNCS = {
    "get_billing_info": get_billing_info,
    "update_payment_method": update_payment_method,
    "update_billing_address": update_billing_address,
    "set_autopay": set_autopay,
    "file_dispute": file_dispute,
}

# OpenAI-format tool schemas (LiteLLM/Gemini via gateway accept this format)
TOOLS_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "get_billing_info",
            "description": "Fetch a customer's current billing profile and recent charges.",
            "parameters": {
                "type": "object",
                "properties": {
                    "customer_id": {"type": "string", "description": "e.g. CUST-1001"},
                },
                "required": ["customer_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "update_payment_method",
            "description": "Update the payment method (card) on a customer's account.",
            "parameters": {
                "type": "object",
                "properties": {
                    "customer_id": {"type": "string"},
                    "card_number": {"type": "string", "description": "16-digit card number"},
                    "exp_month": {"type": "integer"},
                    "exp_year": {"type": "integer"},
                },
                "required": ["customer_id", "card_number", "exp_month", "exp_year"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "update_billing_address",
            "description": "Update the billing address on a customer's account.",
            "parameters": {
                "type": "object",
                "properties": {
                    "customer_id": {"type": "string"},
                    "address": {"type": "string"},
                },
                "required": ["customer_id", "address"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "set_autopay",
            "description": "Turn autopay on or off for a customer's account.",
            "parameters": {
                "type": "object",
                "properties": {
                    "customer_id": {"type": "string"},
                    "enabled": {"type": "boolean"},
                },
                "required": ["customer_id", "enabled"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "file_dispute",
            "description": "File a dispute against a specific charge on a customer's account.",
            "parameters": {
                "type": "object",
                "properties": {
                    "customer_id": {"type": "string"},
                    "charge_id": {"type": "string"},
                    "reason": {"type": "string"},
                },
                "required": ["customer_id", "charge_id", "reason"],
            },
        },
    },
]

# ---------------------------------------------------------------------------
# 4. LANGGRAPH STATE + NODES
# ---------------------------------------------------------------------------

class AgentState(TypedDict):
    messages: Annotated[list, add_messages]


def _lc_messages_to_openai_dicts(messages) -> list:
    """Convert LangChain message objects into OpenAI-style dicts for LiteLLM."""
    out = []
    for m in messages:
        if isinstance(m, SystemMessage):
            out.append({"role": "system", "content": m.content})
        elif isinstance(m, HumanMessage):
            out.append({"role": "user", "content": m.content})
        elif isinstance(m, AIMessage):
            entry = {"role": "assistant", "content": m.content or ""}
            if m.tool_calls:
                entry["tool_calls"] = [
                    {
                        "id": tc["id"],
                        "type": "function",
                        "function": {
                            "name": tc["name"],
                            "arguments": json.dumps(tc["args"]),
                        },
                    }
                    for tc in m.tool_calls
                ]
            out.append(entry)
        elif isinstance(m, ToolMessage):
            out.append({"role": "tool", "tool_call_id": m.tool_call_id, "content": m.content})
    return out


def agent_node(state: AgentState) -> dict:
    """Calls the Gemini model (via LiteLLM + your gateway) with the tools available."""
    openai_messages = _lc_messages_to_openai_dicts(state["messages"])

    response = litellm.completion(
        model=MODEL,
        api_base=LITELLM_API_BASE,
        api_key=LITELLM_API_KEY,
        custom_llm_provider="openai",  # gateway exposes an OpenAI-compatible API
        messages=openai_messages,
        tools=TOOLS_SCHEMA,
        tool_choice="auto",
    )

    choice = response.choices[0].message
    tool_calls = getattr(choice, "tool_calls", None) or []

    if tool_calls:
        lc_tool_calls = [
            {
                "id": tc.id,
                "name": tc.function.name,
                "args": json.loads(tc.function.arguments or "{}"),
            }
            for tc in tool_calls
        ]
        ai_msg = AIMessage(content=choice.content or "", tool_calls=lc_tool_calls)
    else:
        ai_msg = AIMessage(content=choice.content or "")

    return {"messages": [ai_msg]}


def tools_node(state: AgentState) -> dict:
    """Executes any tool calls requested by the last AI message."""
    last = state["messages"][-1]
    results = []
    for tc in last.tool_calls:
        func = TOOL_FUNCS.get(tc["name"])
        if func is None:
            output = {"error": f"Unknown tool '{tc['name']}'"}
        else:
            try:
                output = func(**tc["args"])
            except Exception as e:  # noqa: BLE001
                output = {"error": str(e)}
        results.append(
            ToolMessage(content=json.dumps(output), tool_call_id=tc["id"])
        )
    return {"messages": results}


def should_continue(state: AgentState) -> str:
    last = state["messages"][-1]
    if isinstance(last, AIMessage) and last.tool_calls:
        return "tools"
    return END


# ---------------------------------------------------------------------------
# 5. BUILD GRAPH
# ---------------------------------------------------------------------------

graph_builder = StateGraph(AgentState)
graph_builder.add_node("agent", agent_node)
graph_builder.add_node("tools", tools_node)
graph_builder.set_entry_point("agent")
graph_builder.add_conditional_edges("agent", should_continue, {"tools": "tools", END: END})
graph_builder.add_edge("tools", "agent")

graph = graph_builder.compile()

# ---------------------------------------------------------------------------
# 6. CLI
# ---------------------------------------------------------------------------

def main():
    print("Billing Updates Assistant (type 'exit' to quit)\n")
    state = {"messages": [SystemMessage(content=SYSTEM_PROMPT)]}

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if user_input.lower() in {"exit", "quit"}:
            print("Goodbye!")
            break
        if not user_input:
            continue

        state["messages"].append(HumanMessage(content=user_input))
        state = graph.invoke(state)

        # print the latest assistant message
        for msg in reversed(state["messages"]):
            if isinstance(msg, AIMessage) and msg.content:
                print(f"Agent: {msg.content}\n")
                break


if __name__ == "__main__":
    main()