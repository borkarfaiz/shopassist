"""The demo's customers: fictional accounts that any visitor may act as, instead of signing in.

Plain data with no imports, so the chat page can use it without touching the database.
"""

# (id, name, email)
CUSTOMERS = [
    (1, "Aarav Sharma", "aarav@example.com"),
    (2, "Priya Nair", "priya@example.com"),
    (3, "Daniel Kim", "daniel@example.com"),
    (4, "Sofia Rossi", "sofia@example.com"),
    (5, "Liam O'Brien", "liam@example.com"),
]

DEMO_CUSTOMERS: dict[int, str] = {customer_id: name for customer_id, name, _ in CUSTOMERS}
