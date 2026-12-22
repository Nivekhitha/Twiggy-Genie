# Twiggy Genie (core)
Commerce rules and MCP server. **Not yet run or tested.**

    pip install -r requirements.txt
    pytest
    python server.py
    curl -X POST localhost:8000/api/eval/token -H 'content-type: application/json' \
      -d '{"diet":"veg","allergens":["peanuts"],"city":"chennai","budget":500}'

Connect MCP Inspector (Streamable HTTP) to `http://localhost:8000/mcp` with `Authorization: Bearer <token>`.

## Still to build
- M1 sign-up/login and address; M4/G1-G3 Genie web agent, UI, live push, preference memory
- M6 eval runner (25+ intents) and its metrics
- Public GitHub repo and deployment (needs a persistent disk for `DB_PATH`, through 31 Jan 2027)
