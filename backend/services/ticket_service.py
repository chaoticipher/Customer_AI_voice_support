"""
Ticket service — thin wrappers around mongo_service complaint operations.

The complain_data collection is the single source of truth for all tickets
(returns, exchanges, refunds, complaints).
"""

import logging
from backend.services.mongo_service import (
    create_complaint,
    get_complaint,
    get_complaints_by_customer,
    ensure_indexes as _ensure_complaint_indexes,
)

logger = logging.getLogger(__name__)


def get_ticket(ticket_id: str) -> dict | None:
    """Fetch a single complaint/ticket by its ticket_id."""
    return get_complaint(ticket_id)


def get_tickets_for_customer(customer_id: str) -> list[dict]:
    """Return all tickets for a customer."""
    return get_complaints_by_customer(customer_id)


def ensure_indexes() -> None:
    """Delegate to mongo_service for complaint indexes initialization."""
    _ensure_complaint_indexes()
