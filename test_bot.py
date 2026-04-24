"""
Automated test suite for StyleShop voice bot — Item-level Return Eligibility.
Run: python test_bot.py
"""
import json
import requests

BASE = "http://localhost:8000"
API  = f"{BASE}/api/v1/chat"

PASS = "\033[92mPASS\033[0m"
FAIL = "\033[91mFAIL\033[0m"

total = passed = 0

def test(label, condition, extra=""):
    """Helper to run and record a simple test case."""
    global total, passed
    total += 1
    mark = PASS if condition else FAIL
    print(f"  [{mark}] {label}" + (f" — {extra}" if extra else ""))
    if condition:
        passed += 1

from backend.services.openai_service import _execute_tool, _get_item_from_order, _all_items_from_order
from backend.services.mongo_service import lookup_customer, get_orders_by_customer_id

# ──────────────────────────────────────────────────────────
print("\n=== TEST 1: _get_item_from_order — Items Array (order 88001) ===")
_, order88 = lookup_customer("Test User", "88001")
test("Order 88001 found", order88 is not None)
if order88:
    test("Has items array", isinstance(order88.get("items"), list), f"items count={len(order88.get('items',[]))}")

    # By product_name
    item_nike = _get_item_from_order(order88, "Nike Revolution Running Shoes")
    test("Find Nike shoes by exact name", item_nike is not None and "Nike" in item_nike.get("product_name",""))
    item_puma = _get_item_from_order(order88, "Puma")
    test("Find Puma by partial name", item_puma is not None and "Puma" in item_puma.get("product_name",""))
    item_zara = _get_item_from_order(order88, "Zara Printed Hoodie")
    test("Find Zara hoodie", item_zara is not None and "Zara" in item_zara.get("product_name",""))

    # Item-level fields
    test("Nike return_available=True", item_nike.get("return_available") is True)
    test("Nike return_days_left=7", item_nike.get("return_days_left") == 7)

    # All items
    all_items = _all_items_from_order(order88)
    test("_all_items_from_order returns 5 items", len(all_items) == 5, f"got {len(all_items)}")

# ──────────────────────────────────────────────────────────
print("\n=== TEST 2: _get_item_from_order — Flat Order (legacy, e.g. 20001) ===")
_, order20 = lookup_customer("Rahul Sharma", "20001")
if order20:
    item_flat = _get_item_from_order(order20)
    test("Flat order returns item dict", item_flat is not None)
    test("Flat item has product_name", item_flat.get("product_name") is not None, f"product_name={item_flat.get('product_name')}")
    test("Flat item has return_available", "return_available" in item_flat)
else:
    test("Order 20001 found for flat test", False)

# ──────────────────────────────────────────────────────────
print("\n=== TEST 3: Return Eligible — Items Array (order 88001, Nike) ===")
result, ctx = _execute_tool("create_return_request", {
    "customer_name": "Test User",
    "order_id": "88001",
    "reason": "I don't like the color",
    "product_name": "Nike Revolution Running Shoes",
}, "test-return-items-001")
test("NOT RETURN_DENIED", "RETURN_DENIED" not in result, result[:120])
test("RETURN_ELIGIBLE", "RETURN_ELIGIBLE" in result, result[:120])
test("Mentions Nike", "Nike" in result)

# ──────────────────────────────────────────────────────────
print("\n=== TEST 4: Return Eligible — Items Array (order 88001, Zara Hoodie) ===")
result2, ctx2 = _execute_tool("create_return_request", {
    "customer_name": "Test User",
    "order_id": "88001",
    "reason": "Changed my mind",
    "product_name": "Zara Printed Hoodie",
}, "test-return-items-002")
test("NOT RETURN_DENIED", "RETURN_DENIED" not in result2, result2[:120])
test("RETURN_ELIGIBLE", "RETURN_ELIGIBLE" in result2, result2[:120])
test("Mentions Zara", "Zara" in result2)

# ──────────────────────────────────────────────────────────
print("\n=== TEST 5: Return Eligible — Flat Order (legacy order 20017) ===")
# Suresh Patel's order 20017 (Shoes, return_available=true, days=2)
result3, ctx3 = _execute_tool("create_return_request", {
    "customer_name": "Suresh Patel",
    "order_id": "20017",
    "reason": "Defective",
}, "test-return-flat-001")
test("Flat order return NOT denied", "RETURN_DENIED" not in result3, result3[:120])

# ──────────────────────────────────────────────────────────
print("\n=== TEST 6: Return Denied — Flat Order (legacy, ineligible) ===")
from backend.config.db import get_db
from backend.config.settings import settings
db = get_db()
order9 = db[settings.COLL_ORDERS].find_one({"order_id": "20009"}, {"_id": 0})
cust9 = db[settings.COLL_CUSTOMERS].find_one({"customer_id": order9["customer_id"]}, {"_id": 0}) if order9 else None
if cust9:
    result4, _ = _execute_tool("create_return_request", {
        "customer_name": cust9["name"],
        "order_id": "20009",
        "reason": "Damaged",
    }, "test-return-denied-001")
    test("Ineligible flat order DENIED", "RETURN_DENIED" in result4, result4[:120])
    test("Denied msg has 'not eligible'", "not eligible for return" in result4)

# ──────────────────────────────────────────────────────────
print("\n=== TEST 7: Exchange Eligible — Items Array (order 88001) ===")
result5, ctx5 = _execute_tool("create_exchange_request", {
    "customer_name": "Test User",
    "order_id": "88001",
    "reason": "Wrong size",
    "product_name": "Adidas Track Jacket",
}, "test-exchange-items-001")
test("Exchange NOT denied", "EXCHANGE_DENIED" not in result5, result5[:120])
test("EXCHANGE_CREATED", "EXCHANGE_CREATED" in result5)
test("Mentions Adidas", "Adidas" in result5)

# ──────────────────────────────────────────────────────────
print("\n=== TEST 8: Size Issue → Exchange Suggestion (items array) ===")
result6, ctx6 = _execute_tool("create_return_request", {
    "customer_name": "Test User",
    "order_id": "88001",
    "reason": "too small, wrong size",
    "product_name": "Levi's Straight Fit Jeans",
}, "test-size-items-001")
test("SIZE_ISSUE_DETECTED", "SIZE_ISSUE" in result6, result6[:120])
test("suggest_exchange in ctx", ctx6.get("suggest_exchange") is True)

# ──────────────────────────────────────────────────────────
print("\n=== TEST 9: list_customer_orders — Items Array ===")
result7, _ = _execute_tool("list_customer_orders", {"customer_id": "C777"}, "test-list-001")
test("ORDERS_FOUND", "ORDERS_FOUND" in result7)
test("Lists Nike shoes", "Nike Revolution" in result7)
test("Lists Puma T-shirt", "Puma" in result7)
test("Lists all 5 items", "5 item" in result7, result7[:80])

# ──────────────────────────────────────────────────────────
print("\n=== TEST 10: API Health ===")
resp = requests.get(f"{BASE}/health")
test("Health 200", resp.status_code == 200)
test("MongoDB connected", resp.json().get("mongodb") == "connected")

# ──────────────────────────────────────────────────────────
print("\n=== TEST 11: API — Greeting unaffected ===")
r = requests.post(API, json={"message": "Hello", "session_id": "itemfix-greet"})
test("Greeting 200", r.status_code == 200)
test("Reply has text", len(r.json().get("reply", "")) > 5)

# ──────────────────────────────────────────────────────────
print("\n=== TEST 12: API — Ticket status unaffected ===")
r2 = requests.post(API, json={"message": "Check refund status", "session_id": "itemfix-ticket"})
test("Ticket 200", r2.status_code == 200)
reply = r2.json().get("reply", "").lower()
test("Asks for ticket ID", "ticket" in reply, reply[:100])

# ──────────────────────────────────────────────────────────
print("\n=== TEST 13: API — Full return flow with multi-item order ===")
sid = "itemfix-return-e2e"
requests.post(API, json={"message": "Hi, I want to return something", "session_id": sid})
requests.post(API, json={"message": "Test User", "session_id": sid})
r3 = requests.post(API, json={"message": "88001", "session_id": sid})
test("Order verified 200", r3.status_code == 200)
reply3 = r3.json().get("reply", "")
# Bot should ask which item (since multi-item) or proceed
test("Bot responds (no server error)", len(reply3) > 0, reply3[:120])
test("Bot does NOT say 'not available' or 'expired'",
     "not available" not in reply3.lower() and "expired" not in reply3.lower(), reply3[:120])

# ──────────────────────────────────────────────────────────
print(f"\n{'='*55}")
print(f"Results: {passed}/{total} tests passed")
print('='*55)
if passed == total:
    print("ALL TESTS PASSED — item-level return fix verified!")
else:
    print(f"WARNING: {total - passed} test(s) failed.")
