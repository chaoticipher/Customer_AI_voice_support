"""
Order service — thin helper for order-related queries.

Primary business logic now lives in openai_service._execute_tool(), which
calls mongo_service directly.  This module provides utility functions that
can be used independently of the LLM flow (e.g. admin dashboards, scripts).
"""

import logging
from backend.services.mongo_service import lookup_customer, get_order_by_id

logger = logging.getLogger(__name__)


def get_order_status(order_id: str) -> dict | None:
    """Return the order document for a given order_id, or None."""
    return get_order_by_id(order_id)


def verify_customer_order(name: str, order_id: str) -> tuple[dict | None, dict | None]:
    """Validate name + order_id and return (customer, order) or (None, None)."""
    return lookup_customer(name, order_id)
