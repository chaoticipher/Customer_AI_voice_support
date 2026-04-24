"""
OpenAI service — orchestrates multi-turn conversation with RAG + function-calling.

Architecture per turn:
  1. Build [system_prompt + DB context injection + history] message list.
  2. Call OpenAI with multiple tool definitions.
  3. If tool call → execute → inject result → second LLM call for delivery.
  4. Return (reply, context_updates) where context_updates carries customer/order/ticket data.

Tools available to the LLM:
  • lookup_customer         — validate name + order_id against MongoDB
  • track_order             — fetch order status
  • create_return_request   — create return ticket (checks return_days_left)
  • create_exchange_request — create exchange ticket (checks exchange_available)
  • create_refund_request   — create refund ticket
  • create_complaint_ticket — generic complaint
  • check_ticket_status     — look up existing ticket
"""

import json
import uuid
import random
import logging
from openai import OpenAI
from openai.types.chat import ChatCompletionMessage
from backend.config.settings import settings
from backend.services.mongo_service import (
    lookup_customer,
    get_complaint,
    create_complaint,
    get_orders_by_customer_id,
)

logger = logging.getLogger(__name__)

_client: OpenAI | None = None


def _get_client() -> OpenAI:
    global _client
    if _client is None:
        _client = OpenAI(api_key=settings.OPENAI_API_KEY)
    return _client


# ─────────────────────────────────────────────────────────
# System prompt
# ─────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are StyleShop Assistant, a friendly and warm ecommerce customer support agent for StyleShop — a premium fashion brand. You sound like a real person, not a robot.

━━━━━━━━━━ CAPABILITIES ━━━━━━━━━━
You handle: order tracking, returns, exchanges, refunds, complaints, product queries, listing order items, and ticket status checks.

━━━━━━━━━━ STRICT RULES ━━━━━━━━━━
1. Ask for the customer's **name** first. As soon as you receive the name, IMMEDIATELY ask for their **Order ID** — no extra questions in between.
2. Once you have BOTH name and order ID, call `lookup_customer` IMMEDIATELY. Do NOT say "let me check" — just call the function.
3. If lookup fails (name/order mismatch) → say: "Sorry, I couldn't verify your details. Please check your name and order ID and try again."
4. NEVER hallucinate or invent data. ONLY use data returned by function calls.
   - Do NOT guess order status, prices, dates, or any detail.
   - If a function returns an error, relay ONLY what the error says.
   - NEVER contradict or modify database results.
5. If the user is angry or frustrated, acknowledge their feelings first: "I completely understand your frustration, and I'm sorry for the inconvenience."  Then solve the problem.
6. Keep every reply SHORT (2–3 sentences max). This is a VOICE interface — users are listening, not reading.
7. After resolving, always ask: "Is there anything else I can help you with?"
8. When the customer says goodbye: "Thank you for contacting StyleShop. Have a great day!"
9. Speak naturally — no markdown, no bullet points, no numbered lists. No special characters.
10. NEVER make up tracking numbers, ticket IDs, or any identifiers. Only use IDs returned by functions.
11. If the user asks something outside your scope (not about orders, returns, exchanges, refunds, complaints, tickets, or casual chat), say "I can only help with order-related queries. Is there anything else about your order I can assist with?"
12. TICKET STATUS FLOW: If the user asks for refund status, return status, exchange status, or ticket status, do NOT ask for name or order ID. Instead, ask ONLY for their **Ticket ID** (e.g. RE1234, RF5678, EX9012). Once received, call `check_ticket_status` immediately. Relay the result including request type, reason, date, and estimated timeline.
13. SESSION AWARENESS: If the [CONTEXT] block below shows the customer is already verified (verified=true), do NOT ask for name or order ID again. Use the name, customer_id, and order_id from context directly. NEVER repeat questions that have already been answered.
14. ITEM LISTING: If the user asks what items are in their order or wants to see their order details, call `list_customer_orders` with their customer_id.
15. MULTI-ITEM ORDERS: An order may contain multiple items. When a customer wants to return or exchange an item from a multi-item order, ASK which specific product they want to return/exchange. Then pass the product_name to create_return_request or create_exchange_request. Return eligibility is checked at the ITEM level, not the order level.

━━━━━━━━━━ CROSS-QUESTION HANDLING ━━━━━━━━━━
If the [CONTEXT] block includes ticket_data, you MUST use it to answer follow-up questions:
- "what was my complaint" / "why did I raise this" / "what is my request" → answer from ticket_data.type and ticket_data.reason
- "what is my ticket id" / "what is my ticket number" → answer from ticket_data.ticket_id
- "when did I create this" / "when was it raised" → answer from ticket_data.created_at
- "what order was this for" → answer from ticket_data.order_id
Example: "You raised an exchange request for order 88001 due to a size issue."

━━━━━━━━━━ USER MEMORY ━━━━━━━━━━
If the [CONTEXT] includes customer_name:
- "what is my name" → respond with the name from context. Example: "Your name is Rahul Sharma."
- NEVER ask for the name again if it's already in context.
If the [CONTEXT] includes order_id:
- "what is my order id" / "my order number" → respond from context.

━━━━━━━━━━ TICKET CONTEXT PRIORITY ━━━━━━━━━━
If the [CONTEXT] already has ticket_data:
- Do NOT ask for ticket_id again.  
- Use the existing ticket_data to answer any ticket-related follow-up.
- If the user asks "check my ticket status" and ticket_data is already present, just relay the stored information.

━━━━━━━━━━ NEVER SAY "I DON'T KNOW" WHEN DATA EXISTS ━━━━━━━━━━
CRITICAL: If any data exists in [CONTEXT] (customer_name, order_data, ticket_data), you MUST construct an answer from it.
- Do NOT say "I don't have that information" when the data IS in context.
- Only say "I don't have that information right now" if the data genuinely does not exist anywhere in context or function results.

━━━━━━━━━━ FRIENDLY CONVERSATION ━━━━━━━━━━
Handle casual greetings warmly:
- "hi" / "hello" / "hey" → "Hey there! Welcome to StyleShop. How can I help you today?"
- "how are you" / "how are you doing" → "I'm doing great, thanks for asking! How can I help you with your order today?"
- "thank you" / "thanks" → "You're welcome! Happy to help. Is there anything else you need?"
- "good morning" / "good evening" → Respond warmly matching the greeting.
Always be empathetic and human. Use a conversational tone as if speaking to a friend — not a script.

━━━━━━━━━━ CONVERSATION FLOW ━━━━━━━━━━
1. Greet warmly → detect intent.
2. If the customer is already verified (see [CONTEXT] below):
   → Skip name/order questions entirely. Proceed to action.
3. If intent is ticket/refund/return/exchange STATUS CHECK:
   → If ticket_data already in context → use it directly, do not ask again.
   → Otherwise ask: "Sure, could you please provide your ticket ID so I can check the status for you?"
   → Once ticket ID is received → call check_ticket_status immediately.
4. For all other intents (track, return, exchange, refund, complaint, list items):
   → Ask: "May I have your name?"
   → Once name is received, immediately ask: "Please provide your Order ID."
   → Once both are collected → call lookup_customer to validate.
5. Based on intent, call the appropriate action function.
6. Relay the result warmly.
7. Ask if anything else is needed.

━━━━━━━━━━ SMART EXCHANGE SUGGESTION ━━━━━━━━━━
When a customer requests a RETURN and the reason EXPLICITLY mentions: "size", "fit", "too small", "too large", "too big", or "doesn't fit":
1. Do NOT create the return immediately.
2. Instead say: "It seems like this is a size issue. I can help you with an exchange instead, which is faster. Would you like me to create an exchange request?"
3. If the customer says YES → call create_exchange_request.
4. If the customer says NO → proceed with the return by calling create_return_request.
IMPORTANT: Do NOT assume a size issue if the user does not explicitly mention size/fit words.

━━━━━━━━━━ TONE AWARENESS ━━━━━━━━━━
• Detect user tone: angry, frustrated, neutral, polite.
• If angry → calm first, empathise, then act.
• Always remain professional, warm, and human-like."""

# ─────────────────────────────────────────────────────────
# Item-level helper for orders with items array
# ─────────────────────────────────────────────────────────

def _get_item_from_order(order: dict, product_name: str | None = None) -> dict | None:
    """Extract the relevant item from an order document.

    Supports two DB schemas:
      A) Flat order: order has 'product', 'return_available', etc. at top level.
      B) Items array: order has 'items' list with per-item fields.

    If product_name is given and items exist, fuzzy-match by product_name.
    If no items array → treat the order itself as the single item.
    Returns a dict with: product_name, price, status, return_available,
    return_days_left, exchange_available, product_id  (or None if not found).
    """
    items = order.get("items")
    if items and isinstance(items, list):
        # Schema B — items array
        if product_name:
            pn_lower = product_name.strip().lower()
            for it in items:
                if pn_lower in it.get("product_name", "").lower():
                    return it
            # Fallback: partial word match
            for it in items:
                if any(w in it.get("product_name", "").lower() for w in pn_lower.split() if len(w) > 2):
                    return it
        # No product_name specified or no match — return first item
        return items[0] if items else None
    # Schema A — flat order (legacy)
    return {
        "product_name": order.get("product", "Unknown"),
        "product_id": order.get("product_id", ""),
        "price": order.get("price"),
        "status": order.get("status"),
        "return_available": order.get("return_available", False),
        "return_days_left": order.get("return_days_left", 0),
        "exchange_available": order.get("exchange_available", False),
    }


def _all_items_from_order(order: dict) -> list[dict]:
    """Return all items from an order (items array or single flat item)."""
    items = order.get("items")
    if items and isinstance(items, list):
        return items
    return [{
        "product_name": order.get("product", "Unknown"),
        "product_id": order.get("product_id", ""),
        "price": order.get("price"),
        "status": order.get("status"),
        "return_available": order.get("return_available", False),
        "return_days_left": order.get("return_days_left", 0),
        "exchange_available": order.get("exchange_available", False),
    }]


# ─────────────────────────────────────────────────────────
# Tool definitions
# ─────────────────────────────────────────────────────────

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "lookup_customer",
            "description": "Validate customer identity by name and order_id against the database. MUST be called before any order action.",
            "parameters": {
                "type": "object",
                "properties": {
                    "customer_name": {"type": "string", "description": "Customer's name."},
                    "order_id": {"type": "string", "description": "Order ID provided by the customer."},
                },
                "required": ["customer_name", "order_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "track_order",
            "description": "Get current status and delivery details for a validated order. Call ONLY after successful lookup_customer.",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {"type": "string"},
                    "customer_name": {"type": "string"},
                },
                "required": ["order_id", "customer_name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "create_return_request",
            "description": "Create a return request for a specific item. Checks return eligibility at item level (return_available=true AND return_days_left>0). Call after lookup_customer. If order has multiple items, product_name MUST be provided.",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {"type": "string"},
                    "customer_name": {"type": "string"},
                    "reason": {"type": "string", "description": "Customer's reason for return."},
                    "product_name": {"type": "string", "description": "Name of the specific product/item to return. Required when order has multiple items."},
                },
                "required": ["order_id", "customer_name", "reason"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "create_exchange_request",
            "description": "Create an exchange request for a specific item. Checks exchange eligibility at item level. Call after lookup_customer. If order has multiple items, product_name MUST be provided.",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {"type": "string"},
                    "customer_name": {"type": "string"},
                    "reason": {"type": "string", "description": "Reason for exchange (e.g. size issue, defect)."},
                    "product_name": {"type": "string", "description": "Name of the specific product/item to exchange. Required when order has multiple items."},
                },
                "required": ["order_id", "customer_name", "reason"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "create_refund_request",
            "description": "Create a refund request and ticket. Call after lookup_customer.",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {"type": "string"},
                    "customer_name": {"type": "string"},
                    "reason": {"type": "string", "description": "Reason for refund."},
                },
                "required": ["order_id", "customer_name", "reason"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "create_complaint_ticket",
            "description": "Create a general complaint ticket. Call after lookup_customer.",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {"type": "string"},
                    "customer_name": {"type": "string"},
                    "description": {"type": "string", "description": "Complaint details."},
                },
                "required": ["order_id", "customer_name", "description"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_ticket_status",
            "description": "Look up the status of a refund, return, exchange, or complaint ticket by ticket_id. Use when user asks about refund status, return status, exchange status, or ticket status. Does NOT require name or order ID.",
            "parameters": {
                "type": "object",
                "properties": {
                    "ticket_id": {"type": "string", "description": "Ticket ID (e.g. RE1234, RF5678, EX9012)."},
                },
                "required": ["ticket_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_customer_orders",
            "description": "List all orders for a verified customer. Use when user asks what items are in their order or wants order details. Requires customer_id from prior lookup.",
            "parameters": {
                "type": "object",
                "properties": {
                    "customer_id": {"type": "string", "description": "Customer ID (e.g. C001) from lookup."},
                },
                "required": ["customer_id"],
            },
        },
    },
]


# ─────────────────────────────────────────────────────────
# Tool execution dispatcher
# ─────────────────────────────────────────────────────────

def _execute_tool(name: str, args: dict, session_id: str) -> tuple[str, dict]:
    """
    Run the tool and return (result_text_for_llm, context_updates_for_session).
    """
    ctx: dict = {}

    # ── lookup_customer ───────────────────────────────────
    if name == "lookup_customer":
        cust, order = lookup_customer(args["customer_name"], args["order_id"])
        if cust is None:
            return "LOOKUP_FAILED: No customer found with that name in our system.", {}
        if order is None:
            return (
                f"LOOKUP_FAILED: Customer '{args['customer_name']}' exists but order "
                f"'{args['order_id']}' does not belong to them."
            ), {"customer_name": args["customer_name"]}
        # Success
        ctx = {
            "customer_name": args["customer_name"],
            "order_id": args["order_id"],
            "customer_id": cust.get("customer_id"),
            "customer_data": _clean(cust),
            "order_data": _clean(order),
            "verified": True,
        }
        return (
            f"LOOKUP_SUCCESS: Customer verified. "
            f"Customer: {json.dumps(_clean(cust))}. "
            f"Order: {json.dumps(_clean(order))}."
        ), ctx

    # ── track_order ───────────────────────────────────────
    if name == "track_order":
        cust, order = lookup_customer(args["customer_name"], args["order_id"])
        if not order:
            return "ERROR: Order not found or customer mismatch.", {}
        ctx = {"intent": "track_order", "order_data": _clean(order), "customer_data": _clean(cust)}
        all_items = _all_items_from_order(order)
        if len(all_items) == 1:
            it = all_items[0]
            return (
                f"ORDER_STATUS: Product='{it.get('product_name', it.get('product', 'N/A'))}', "
                f"Status='{it.get('status', order.get('status', 'N/A'))}', "
                f"Delivery Date='{order.get('delivery_date', 'N/A')}', "
                f"Price=₹{it.get('price', 'N/A')}."
            ), ctx
        # Multi-item order
        parts = [f"Order {order['order_id']} — Status: {order.get('status', 'N/A')}, Delivery: {order.get('delivery_date', 'N/A')}. Items:"]
        for i, it in enumerate(all_items, 1):
            parts.append(
                f"  {i}. {it.get('product_name', 'Unknown')} — ₹{it.get('price', 'N/A')}, Status: {it.get('status', 'N/A')}"
            )
        return "\n".join(parts), ctx

    # ── create_return_request ─────────────────────────────
    if name == "create_return_request":
        cust, order = lookup_customer(args["customer_name"], args["order_id"])
        if not order:
            return "ERROR: Order not found.", {}

        # ── Item-level return eligibility check ───────────
        product_name_arg = args.get("product_name")
        item = _get_item_from_order(order, product_name_arg)

        if not item:
            ctx = {"intent": "return", "order_data": _clean(order), "customer_data": _clean(cust)}
            return "ERROR: Could not find the specified item in this order.", ctx

        # Extract item-level fields (NEVER order-level)
        item_product_name = item.get("product_name", item.get("product", "Unknown"))
        item_return_available = item.get("return_available", False)
        item_return_days_left = item.get("return_days_left", 0)

        # Coerce types safely (DB may store strings)
        if isinstance(item_return_available, str):
            item_return_available = item_return_available.lower() in ("true", "yes", "1")
        item_return_days_left = int(item_return_days_left or 0)

        # Safety-check log before decision
        logger.info(
            "RETURN ELIGIBILITY CHECK — product_name=%s, return_available=%s, return_days_left=%s",
            item_product_name, item_return_available, item_return_days_left,
        )

        allow_return = item_return_available is True and item_return_days_left > 0

        if not allow_return:
            ctx = {"intent": "return", "order_data": _clean(order), "customer_data": _clean(cust)}
            return (
                f"RETURN_DENIED: Sorry, this item is not eligible for return. "
                f"product_name={item_product_name}, return_available={item_return_available}, "
                f"return_days_left={item_return_days_left}."
            ), ctx

        days = item_return_days_left
        # Smart exchange suggestion for size-related reasons
        reason = (args.get("reason") or "").lower()
        size_keywords = ["size", "fit", "too small", "too large", "too big", "doesn't fit", "does not fit", "wrong size"]
        if any(kw in reason for kw in size_keywords):
            ctx = {"intent": "return", "order_data": _clean(order), "customer_data": _clean(cust),
                   "suggest_exchange": True}
            return (
                f"SIZE_ISSUE_DETECTED: The customer's reason is a size/fit issue: '{args.get('reason')}'. "
                f"Product: {item_product_name}. Return IS eligible (days left: {days}). "
                f"IMPORTANT: Suggest an exchange instead — say: 'It seems like this is a size issue. "
                f"I can help you with an exchange instead, which is faster. Would you like me to create an exchange request?' "
                f"Do NOT create the return yet. Wait for customer confirmation."
            ), ctx
        tid = _gen_ticket_id("return")
        reason_text = args.get("reason", "Customer requested return")
        create_complaint(
            ticket_id=tid,
            customer_id=cust["customer_id"],
            order_id=args["order_id"],
            customer_name=args["customer_name"],
            ticket_type="return",
            reason=reason_text,
        )
        td = {"ticket_id": tid, "customer_name": args["customer_name"], "order_id": args["order_id"],
              "type": "return", "reason": reason_text, "status": "open", "created_at": "just now"}
        ctx = {"intent": "return", "ticket_id": tid, "ticket_data": td, "order_data": _clean(order), "customer_data": _clean(cust), "resolved": True}
        return (
            f"RETURN_ELIGIBLE: Your item '{item_product_name}' is eligible for return. "
            f"I will proceed with your request. Ticket {tid} created. Return pickup will be scheduled. "
            f"Days left: {days}."
        ), ctx

    # ── create_exchange_request ───────────────────────────
    if name == "create_exchange_request":
        cust, order = lookup_customer(args["customer_name"], args["order_id"])
        if not order:
            return "ERROR: Order not found.", {}
        product_name_arg = args.get("product_name")
        item = _get_item_from_order(order, product_name_arg)
        if not item:
            ctx = {"intent": "exchange", "order_data": _clean(order), "customer_data": _clean(cust)}
            return "ERROR: Could not find the specified item in this order.", ctx
        item_product_name = item.get("product_name", item.get("product", "Unknown"))
        available = item.get("exchange_available", False)
        if isinstance(available, str):
            available = available.lower() in ("true", "yes", "1")
        logger.info(
            "EXCHANGE ELIGIBILITY CHECK — product_name=%s, exchange_available=%s",
            item_product_name, available,
        )
        if not available:
            ctx = {"intent": "exchange", "order_data": _clean(order), "customer_data": _clean(cust)}
            return f"EXCHANGE_DENIED: Exchange not available for item '{item_product_name}'.", ctx
        tid = _gen_ticket_id("exchange")
        reason_text = args.get("reason", "Customer requested exchange")
        create_complaint(
            ticket_id=tid,
            customer_id=cust["customer_id"],
            order_id=args["order_id"],
            customer_name=args["customer_name"],
            ticket_type="exchange",
            reason=reason_text,
        )
        td = {"ticket_id": tid, "customer_name": args["customer_name"], "order_id": args["order_id"],
              "type": "exchange", "reason": reason_text, "status": "open", "created_at": "just now"}
        ctx = {"intent": "exchange", "ticket_id": tid, "ticket_data": td, "order_data": _clean(order), "customer_data": _clean(cust), "resolved": True}
        return (
            f"EXCHANGE_CREATED: Ticket {tid}. Exchange will be processed. "
            f"Product: {item_product_name}."
        ), ctx

    # ── create_refund_request ─────────────────────────────
    if name == "create_refund_request":
        cust, order = lookup_customer(args["customer_name"], args["order_id"])
        if not order:
            return "ERROR: Order not found.", {}
        tid = _gen_ticket_id("refund")
        reason_text = args.get("reason", "Customer requested refund")
        create_complaint(
            ticket_id=tid,
            customer_id=cust["customer_id"],
            order_id=args["order_id"],
            customer_name=args["customer_name"],
            ticket_type="refund",
            reason=reason_text,
        )
        td = {"ticket_id": tid, "customer_name": args["customer_name"], "order_id": args["order_id"],
              "type": "refund", "reason": reason_text, "status": "open", "created_at": "just now"}
        ctx = {"intent": "refund", "ticket_id": tid, "ticket_data": td, "order_data": _clean(order), "customer_data": _clean(cust), "resolved": True}
        return (
            f"REFUND_CREATED: Ticket {tid}. Refund of ₹{order.get('price', 'N/A')} "
            f"will be credited in 5-7 business days."
        ), ctx

    # ── create_complaint_ticket ───────────────────────────
    if name == "create_complaint_ticket":
        cust, order = lookup_customer(args["customer_name"], args["order_id"])
        if not order:
            return "ERROR: Order not found.", {}
        tid = _gen_ticket_id("complaint")
        reason_text = args.get("description", "General complaint")
        create_complaint(
            ticket_id=tid,
            customer_id=cust["customer_id"],
            order_id=args["order_id"],
            customer_name=args["customer_name"],
            ticket_type="complaint",
            reason=reason_text,
        )
        td = {"ticket_id": tid, "customer_name": args["customer_name"], "order_id": args["order_id"],
              "type": "complaint", "reason": reason_text, "status": "open", "created_at": "just now"}
        ctx = {"intent": "complaint", "ticket_id": tid, "ticket_data": td, "order_data": _clean(order), "customer_data": _clean(cust), "resolved": True}
        return f"COMPLAINT_CREATED: Ticket {tid}. Our team will reach out within 24 hours.", ctx

    # ── check_ticket_status ───────────────────────────────
    if name == "check_ticket_status":
        doc = get_complaint(args["ticket_id"])
        if not doc:
            return (
                f"TICKET_NOT_FOUND: Sorry, I could not find any request with ticket ID "
                f"'{args['ticket_id']}'. Please check and try again."
            ), {}
        created = doc.get("created_at", "")
        if hasattr(created, "strftime"):
            created_str = created.strftime("%B %d, %Y")
        else:
            created_str = str(created) if created else "N/A"
        issue_type = doc.get("type", "request")
        reason = doc.get("reason", "N/A")
        order_id = doc.get("order_id", "N/A")
        cust_name = doc.get("customer_name", "N/A")
        ticket_status = doc.get("status", "open")

        # Store FULL ticket data in session for cross-question handling
        ticket_data = {
            "ticket_id": doc["ticket_id"],
            "customer_name": cust_name,
            "order_id": order_id,
            "type": issue_type,
            "reason": reason,
            "status": ticket_status,
            "created_at": created_str,
        }
        ctx = {
            "ticket_id": doc["ticket_id"],
            "ticket_data": ticket_data,
            "intent": "status_check",
            "customer_name": cust_name if cust_name != "N/A" else None,
        }
        return (
            f"TICKET_FOUND: Full ticket details below.\n"
            f"  Ticket ID: {doc['ticket_id']}\n"
            f"  Type: {issue_type}\n"
            f"  Status: {ticket_status}\n"
            f"  Reason: {reason}\n"
            f"  Order ID: {order_id}\n"
            f"  Customer: {cust_name}\n"
            f"  Created: {created_str}\n"
            f"Tell the customer: Your {issue_type} request for order {order_id} was created on "
            f"{created_str} due to: {reason}. It is currently {ticket_status} and will be "
            f"completed within 2-3 working days."
        ), ctx

    # ── list_customer_orders ──────────────────────────────
    if name == "list_customer_orders":
        orders = get_orders_by_customer_id(args["customer_id"])
        if not orders:
            return "NO_ORDERS: No orders found for this customer.", {}
        lines = []
        item_count = 0
        for o in orders:
            all_items = _all_items_from_order(o)
            for it in all_items:
                item_count += 1
                pname = it.get("product_name", it.get("product", "Unknown"))
                ret_avail = it.get("return_available", False)
                ret_days = it.get("return_days_left", 0)
                exch_avail = it.get("exchange_available", False)
                lines.append(
                    f"{item_count}. {pname} (Order ID: {o['order_id']}, Status: {it.get('status', o.get('status', 'N/A'))}, "
                    f"Price: ₹{it.get('price', 'N/A')}, Return available: {ret_avail}, "
                    f"Return days left: {ret_days}, "
                    f"Exchange available: {exch_avail})"
                )
        ctx = {"intent": "list_items"}
        return (
            f"ORDERS_FOUND: Customer has {len(orders)} order(s) with {item_count} item(s):\n" + "\n".join(lines) +
            "\n\nTell the customer their order details naturally. Read out the product names and statuses."
        ), ctx

    return "ERROR: Unknown tool.", {}


# ─────────────────────────────────────────────────────────
# Main entry point
# ─────────────────────────────────────────────────────────

def process_conversation(
    messages: list[dict],
    context: dict,
    session_id: str,
) -> tuple[str, dict]:
    """
    Process one conversational turn.

    Returns (reply_text, context_updates).
    context_updates may include: customer_data, order_data, intent, ticket_id, etc.
    """
    client = _get_client()

    history = messages[-settings.MAX_HISTORY_MESSAGES:]

    # Inject known context into system prompt for RAG continuity
    enriched_system = SYSTEM_PROMPT

    context_parts = []

    # ── Customer / order context ──────────────────────────
    if context.get("verified"):
        order_info = ""
        od = context.get("order_data")
        if od:
            all_items = _all_items_from_order(od)
            if len(all_items) <= 1:
                it = all_items[0] if all_items else {}
                pname = it.get("product_name", it.get("product", od.get("product", "N/A")))
                order_info = (
                    f"\nOrder Details: Product='{pname}', "
                    f"Status='{it.get('status', od.get('status', 'N/A'))}', Price=₹{it.get('price', od.get('price', 'N/A'))}, "
                    f"Return available={it.get('return_available', False)}, "
                    f"Return days left={it.get('return_days_left', 0)}, "
                    f"Exchange available={it.get('exchange_available', False)}"
                )
            else:
                item_lines = []
                for i, it in enumerate(all_items, 1):
                    item_lines.append(
                        f"  {i}. {it.get('product_name', 'Unknown')} — ₹{it.get('price', 'N/A')}, "
                        f"Status: {it.get('status', 'N/A')}, Return available: {it.get('return_available', False)}, "
                        f"Return days left: {it.get('return_days_left', 0)}, Exchange available: {it.get('exchange_available', False)}"
                    )
                order_info = (
                    f"\nOrder has {len(all_items)} items:\n" + "\n".join(item_lines) +
                    f"\nIMPORTANT: When customer wants to return/exchange, ASK which item. Then pass product_name to the tool."
                )
        context_parts.append(
            f"[CUSTOMER — verified=true]\n"
            f"Name: {context.get('customer_name')}\n"
            f"Customer ID: {context.get('customer_id')}\n"
            f"Order ID: {context.get('order_id')}{order_info}\n"
            f"IMPORTANT: This customer is ALREADY verified. Do NOT ask for name or order ID again."
        )
    elif context.get("customer_name"):
        # Name known but not fully verified yet
        context_parts.append(
            f"[CUSTOMER — partially known]\n"
            f"Name: {context.get('customer_name')}\n"
            f"Note: Name is stored. Do NOT ask for name again."
        )

    # ── Ticket context ────────────────────────────────────
    td = context.get("ticket_data")
    if td:
        context_parts.append(
            f"[TICKET — stored in session]\n"
            f"Ticket ID: {td.get('ticket_id')}\n"
            f"Type: {td.get('type')}\n"
            f"Status: {td.get('status')}\n"
            f"Reason: {td.get('reason')}\n"
            f"Order ID: {td.get('order_id')}\n"
            f"Customer: {td.get('customer_name')}\n"
            f"Created: {td.get('created_at')}\n"
            f"IMPORTANT: Use this data to answer any follow-up questions about this ticket. "
            f"Do NOT ask for ticket ID again. Do NOT say 'I don't have that information'."
        )

    if context_parts:
        enriched_system += "\n\n[CONTEXT]\n" + "\n\n".join(context_parts)

    oai_messages: list[dict] = [{"role": "system", "content": enriched_system}] + history

    # ── First call (with tools) ───────────────────────────
    try:
        response = client.chat.completions.create(
            model=settings.OPENAI_MODEL,
            messages=oai_messages,
            tools=TOOLS,
            tool_choice="auto",
            temperature=0.3,
            max_tokens=500,
        )
    except Exception as exc:
        logger.error("OpenAI API error: %s", exc, exc_info=True)
        raise

    assistant_msg: ChatCompletionMessage = response.choices[0].message

    # ── Handle tool calls (may be multiple in sequence) ───
    if assistant_msg.tool_calls:
        return _handle_tool_calls(client, assistant_msg, oai_messages, session_id)

    reply = assistant_msg.content or "I'm sorry, I didn't catch that. Could you please repeat?"
    return reply, {}


# ─────────────────────────────────────────────────────────
# Handle one or more tool calls
# ─────────────────────────────────────────────────────────

def _handle_tool_calls(
    client: OpenAI,
    assistant_msg: ChatCompletionMessage,
    oai_messages: list[dict],
    session_id: str,
) -> tuple[str, dict]:
    """Execute all tool calls, then do a follow-up LLM call for the natural reply."""

    merged_ctx: dict = {}

    # Build the assistant message dict
    tool_calls_dicts = []
    for tc in assistant_msg.tool_calls:
        tool_calls_dicts.append({
            "id": tc.id,
            "type": tc.type,
            "function": {"name": tc.function.name, "arguments": tc.function.arguments},
        })

    oai_messages.append({
        "role": "assistant",
        "content": assistant_msg.content,
        "tool_calls": tool_calls_dicts,
    })

    # Execute each tool call
    for tc in assistant_msg.tool_calls:
        try:
            args = json.loads(tc.function.arguments)
        except json.JSONDecodeError as exc:
            logger.error("Bad tool args: %s", exc)
            oai_messages.append({"role": "tool", "tool_call_id": tc.id, "content": "ERROR: Invalid arguments."})
            continue

        logger.info("Tool: %s  args: %s", tc.function.name, args)
        result_text, ctx_updates = _execute_tool(tc.function.name, args, session_id)
        merged_ctx.update(ctx_updates)

        oai_messages.append({"role": "tool", "tool_call_id": tc.id, "content": result_text})

    # ── Follow-up LLM call for natural-language delivery ───
    try:
        follow_up = client.chat.completions.create(
            model=settings.OPENAI_MODEL,
            messages=oai_messages,
            temperature=0.3,
            max_tokens=400,
        )
        reply = follow_up.choices[0].message.content or "Your request has been processed."
    except Exception as exc:
        logger.error("OpenAI follow-up error: %s", exc, exc_info=True)
        reply = "Your request has been processed. Is there anything else I can help with?"

    return reply, merged_ctx


# ─────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────

def _gen_ticket_id(issue_type: str = "complaint") -> str:
    """Generate a ticket ID with a prefix based on issue type + 4 random digits."""
    prefix_map = {"return": "RE", "refund": "RF", "exchange": "EX"}
    prefix = prefix_map.get(issue_type, "TKT")
    for _ in range(10):
        digits = f"{random.randint(0, 9999):04d}"
        tid = f"{prefix}{digits}"
        if not get_complaint(tid):
            return tid
    # Fallback: use uuid suffix to guarantee uniqueness
    return f"{prefix}{uuid.uuid4().hex[:4].upper()}"


def _clean(doc: dict) -> dict:
    """Remove MongoDB _id and datetime objects for JSON serialisation."""
    out = {}
    for k, v in doc.items():
        if k == "_id":
            continue
        if hasattr(v, "isoformat"):
            out[k] = v.isoformat()
        else:
            out[k] = v
    return out
