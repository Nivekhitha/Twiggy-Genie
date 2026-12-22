# Decisions
- **Confirmation in code:** IDs are random, per user, expire in 5 minutes and are bound to the cart. Replays return the same order.
- **Limit of that guarantee:** the server proves a preview happened, not that a human said yes. A model can call both tools. The web agent must gate `place_order` on a user click or "yes"; external clients rely on their tool-approval prompt. The same applies to the over-₹2,000 step (counted over 10 minutes to catch split orders).
- **Ask vs act:** search and cart edits are reversible, so act. Ask once if a missing detail changes the result. Ordering always needs a yes.
- **Injection:** pattern filtering is only a backstop. Diet, allergen and budget checks never read catalogue prose.
- **State:** catalogue is seeded in memory; users, carts and orders are in SQLite (single instance). Order status is derived from elapsed time.
- **Assumptions:** delivery point is the city centre; travel is 3 min/km straight-line.
