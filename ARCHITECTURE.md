# Architecture

## Runtime diagram

```text
Browser / MCP client
        |
        | HTTP / SSE
        v
server.py (FastMCP + Starlette routes)
        |
        +--> core.py (profile, cart, preview, order rules)
        |       |
        |       +--> SQLite (users/carts/confirms/orders)
        |       +--> data/*.json (catalogue)
        |
        +--> chat.py (history, pending previews, confirmation gate)
                |
                +--> llm.py (Groq/Gemini adapter)
                +--> MCP tools in server.py
```

The browser sends chat messages to `/api/chat`. `chat.py` calls the MCP tools
through a private Streamable HTTP session and streams text/tool events back to
the browser. `place_order` is excluded from model-visible tools; the backend
calls it only after a user action.

## Data model

### SQLite

- `users`: `id`, hashed bearer token, JSON profile, email/password hash.
- `carts`: one JSON item map per user.
- `confirms`: random confirmation ID, user ID, cart snapshot, expiry and
  optional order ID.
- `orders`: user ID, JSON lines, total, restaurant ID, creation time and
  cancellation flag.

Profiles contain diet, normalized allergens, city, default budget and address.
Fresh eval tokens receive a default city-centre address.

### Catalogue

- `data/restaurants.json`: R001-R120, city, cuisine, coordinates, rating,
  open-hours string and open flag.
- `data/dishes.json`: D0001-D3000, restaurant ID, name, diet/Jain flags,
  spice level, allergens, price, preparation minutes and rating.
- `data/intents.json`: official 40-intent evaluation set. Expectations remain
  unchanged.

IDs are strings and are preserved exactly.

## Key flows

1. Signup/login creates or rotates a bearer token.
2. Profile updates replace the saved profile; cart/order checks require
   address, diet/allergen and budget rules.
3. Chat can search, inspect menus and edit a cart. A preview creates a
   per-user, per-session confirmation ticket.
4. Only exact typed `yes` or the confirmation button can invoke `_confirm`.
   Any other message drops a pending preview.
5. `place_order` validates the cart snapshot, expiry, budget/high-value rule
   and restaurant open state before inserting an order.
6. Order status is derived from elapsed time and pushed over SSE.

## Trade-offs

- **SQLite vs distributed database:** simple and reliable for one instance,
  but not horizontally scalable. `DB_PATH` should point to persistent storage
  in production.
- **City-centre address:** eval users receive a default city-centre address;
  real web users enter an address. Delivery travel is a straight-line estimate
  at 3 minutes/km.
- **Simulated status:** avoids external logistics APIs but is not real
  restaurant status.
- **Model-visible catalogue:** names and attributes are sent as data. Restaurant
  descriptions are omitted.
- **Confirmation gate:** the model cannot call `place_order`; the backend
  requires exact typed `yes` or the button action. The confirmation ID also
  expires and is bound to the cart snapshot.
- **Prompt plus server enforcement:** the prompt guides tool selection, while
  core checks remain authoritative for address, diet, allergens, budget,
  open-hours and cart integrity.
- **Eval reliability:** the official runner uses real server state and tool
  results. It does not judge success from reply text.
