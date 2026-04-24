"""
Mongo service — RAG data-access layer.

All reads from the *business* collections (customer_data, order_data, complain_data)
live here.  Other services never query these collections directly.

Lookup flow:
  1. lookup_customer(name, order_id)
     → search customer_data for matching name (case-insensitive)
     → get customer_id
     → verify order_id belongs to that customer_id in order_data
     → return (customer_doc, order_doc) or (None, None)

  2. get_order_by_id(order_id)
  3. create_complaint / get_complaint
"""

import logging
import re
from datetime import datetime
from backend.config.db import get_db
from backend.config.settings import settings

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────
# Order-ID normalisation helpers
# ─────────────────────────────────────────────────────────

def _normalize_order_id(raw: str) -> str:
    """Strip non-digit characters from an order ID string."""
    return re.sub(r'\D', '', raw.strip())


def _order_id_candidates(normalized: str) -> list[str]:
    """Generate order_id candidates for fuzzy matching.

    Voice recognition often adds extra digits (e.g. "200001" instead of "20001").
    Returns the original + de-duplicated + last-5 variants.
    """
    candidates = [normalized]
    if len(normalized) > 5:
        # Remove one char from each run of consecutive duplicates:
        # "500001" → "50001", "200001" → "20001"
        reduced = re.sub(r'(\d)\1+', lambda m: m.group(0)[:-1], normalized)
        if reduced not in candidates:
            candidates.append(reduced)
        # Last 5 digits
        last5 = normalized[-5:]
        if last5 not in candidates:
            candidates.append(last5)
    return candidates


# ─────────────────────────────────────────────────────────
# Customer + Order lookup  (the "RAG retrieval" step)
# ─────────────────────────────────────────────────────────

def lookup_customer(name: str, order_id: str) -> tuple[dict | None, dict | None]:
    """
    Validate customer identity by matching name → customer_id → order_id.

    Returns (customer_doc, order_doc) with _id stripped, or (None, None)
    if the customer is not found or the order doesn't match.
    """
    db = get_db()
    if db is None:
        logger.warning("lookup_customer called but MongoDB unavailable.")
        return None, None

    # Case-insensitive name search
    name_regex = re.compile(f"^{re.escape(name.strip())}$", re.IGNORECASE)
    customer = db[settings.COLL_CUSTOMERS].find_one(
        {"name": name_regex},
        {"_id": 0},
    )

    if not customer:
        logger.info("Customer not found for name='%s'", name)
        return None, None

    customer_id = customer.get("customer_id")

    # Normalise the order ID and try candidate variations
    normalized = _normalize_order_id(order_id)
    candidates = _order_id_candidates(normalized)
    # Also keep the raw value in case it's already correct (e.g. "ORD1001")
    if order_id.strip() not in candidates:
        candidates.insert(0, order_id.strip())

    order = None
    matched_oid = None
    for candidate in candidates:
        order = db[settings.COLL_ORDERS].find_one(
            {"order_id": candidate, "customer_id": customer_id},
            {"_id": 0},
        )
        if order:
            matched_oid = candidate
            break

    if not order:
        logger.info(
            "Order not found for customer_id='%s' (name='%s') — tried candidates %s",
            customer_id, name, candidates,
        )
        return customer, None

    logger.info("Lookup success — customer_id=%s  order_id=%s (input='%s')", customer_id, matched_oid, order_id)
    return customer, order


def get_order_by_id(order_id: str) -> dict | None:
    """Fetch a single order document (no customer validation)."""
    db = get_db()
    if db is None:
        return None
    return db[settings.COLL_ORDERS].find_one({"order_id": order_id}, {"_id": 0})


def get_customer_by_name(name: str) -> dict | None:
    """Fetch a customer by exact name (case-insensitive)."""
    db = get_db()
    if db is None:
        return None
    name_regex = re.compile(f"^{re.escape(name.strip())}$", re.IGNORECASE)
    return db[settings.COLL_CUSTOMERS].find_one({"name": name_regex}, {"_id": 0})


# ─────────────────────────────────────────────────────────
# Complaint / Ticket operations
# ─────────────────────────────────────────────────────────

def create_complaint(
    ticket_id: str,
    customer_id: str,
    order_id: str,
    customer_name: str,
    ticket_type: str,
    reason: str,
) -> dict:
    """Insert a complaint/ticket into complain_data and return the doc."""
    db = get_db()
    now = datetime.utcnow()
    doc = {
        "ticket_id": ticket_id,
        "customer_id": customer_id,
        "order_id": order_id,
        "customer_name": customer_name,
        "type": ticket_type,
        "reason": reason,
        "status": "open",
        "created_at": now,
        "updated_at": now,
    }
    if db is not None:
        db[settings.COLL_COMPLAINTS].insert_one({**doc})  # copy so _id isn't added to our dict
    else:
        logger.warning("Complaint created in-memory only (MongoDB unavailable): %s", ticket_id)
    logger.info("Complaint created: %s  type=%s  order=%s", ticket_id, ticket_type, order_id)
    return doc


def get_complaint(ticket_id: str) -> dict | None:
    """Fetch a complaint by ticket_id."""
    db = get_db()
    if db is None:
        return None
    return db[settings.COLL_COMPLAINTS].find_one({"ticket_id": ticket_id}, {"_id": 0})


def get_complaints_by_customer(customer_id: str) -> list[dict]:
    """Return all complaints for a given customer."""
    db = get_db()
    if db is None:
        return []
    return list(
        db[settings.COLL_COMPLAINTS]
        .find({"customer_id": customer_id}, {"_id": 0})
        .sort("created_at", -1)
        .limit(20)
    )


def get_orders_by_customer_id(customer_id: str) -> list[dict]:
    """Fetch all orders belonging to a given customer_id."""
    db = get_db()
    if db is None:
        return []
    return list(
        db[settings.COLL_ORDERS]
        .find({"customer_id": customer_id}, {"_id": 0})
        .limit(20)
    )


# ─────────────────────────────────────────────────────────
# Indexes (called once on startup)
# ─────────────────────────────────────────────────────────

def ensure_indexes() -> None:
    db = get_db()
    if db is None:
        logger.info("Skipping business indexes — MongoDB unavailable.")
        return
    try:
        db[settings.COLL_CUSTOMERS].create_index("customer_id", background=True)
        db[settings.COLL_CUSTOMERS].create_index("name", background=True)
        db[settings.COLL_ORDERS].create_index("order_id", background=True)
        db[settings.COLL_ORDERS].create_index("customer_id", background=True)
        db[settings.COLL_COMPLAINTS].create_index("ticket_id", background=True)
        db[settings.COLL_COMPLAINTS].create_index("customer_id", background=True)
        logger.info("Business-collection indexes ensured.")
    except Exception as exc:
        logger.warning("Index creation skipped: %s", exc)


# ─────────────────────────────────────────────────────────
# Seed sample data (idempotent — skips if data exists)
# ─────────────────────────────────────────────────────────

def seed_sample_data() -> None:
    """Insert demo customers/orders if collections are empty."""
    db = get_db()
    if db is None:
        logger.info("Skipping seed — MongoDB unavailable.")
        return

    if db[settings.COLL_CUSTOMERS].estimated_document_count() > 0:
        logger.info("Seed skipped — customer_data already has documents.")
        return

    customers = [
        {"customer_id": "CUST001", "name": "Siddhant Kumar", "email": "siddhant@styleshop.com", "phone": "+91-9876543210"},
        {"customer_id": "CUST002", "name": "Priya Sharma",   "email": "priya@styleshop.com",    "phone": "+91-9876543211"},
        {"customer_id": "CUST003", "name": "Rahul Verma",    "email": "rahul@styleshop.com",     "phone": "+91-9876543212"},
        {"customer_id": "CUST004", "name": "Ananya Singh",   "email": "ananya@styleshop.com",    "phone": "+91-9876543213"},
        {"customer_id": "CUST005", "name": "John Doe",       "email": "john@styleshop.com",      "phone": "+1-555-0100"},
    ]

    orders = [
        {
            "order_id": "ORD1001", "customer_id": "CUST001",
            "product": "Classic White Sneakers", "status": "out_for_delivery",
            "delivery_date": "2026-04-05", "return_days_left": 14,
            "return_available": True, "exchange_available": True,
            "price": 2499,
        },
        {
            "order_id": "ORD1002", "customer_id": "CUST001",
            "product": "Denim Jacket - Blue", "status": "delivered",
            "delivery_date": "2026-03-20", "return_days_left": 0,
            "return_available": False, "exchange_available": False,
            "price": 3999,
        },
        {
            "order_id": "ORD1003", "customer_id": "CUST002",
            "product": "Silk Saree - Maroon", "status": "shipped",
            "delivery_date": "2026-04-07", "return_days_left": 30,
            "return_available": True, "exchange_available": True,
            "price": 5499,
        },
        {
            "order_id": "ORD1004", "customer_id": "CUST003",
            "product": "Running Shoes - Black", "status": "processing",
            "delivery_date": "2026-04-10", "return_days_left": 30,
            "return_available": True, "exchange_available": True,
            "price": 3299,
        },
        {
            "order_id": "ORD1005", "customer_id": "CUST004",
            "product": "Summer Floral Dress", "status": "delivered",
            "delivery_date": "2026-03-15", "return_days_left": 5,
            "return_available": True, "exchange_available": True,
            "price": 1899,
        },
        {
            "order_id": "ORD1006", "customer_id": "CUST005",
            "product": "Leather Wallet - Brown", "status": "delivered",
            "delivery_date": "2026-03-28", "return_days_left": 10,
            "return_available": True, "exchange_available": False,
            "price": 999,
        },
    ]

    db[settings.COLL_CUSTOMERS].insert_many(customers)
    db[settings.COLL_ORDERS].insert_many(orders)
    logger.info("Seeded %d customers and %d orders.", len(customers), len(orders))
