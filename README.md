# Twiggy Genie

Twiggy Genie is a Streamable HTTP MCP commerce server with a browser chat
client. It serves a 120-restaurant/3,000-dish catalogue, enforces diet,
allergen, budget, address and open-hours rules, and keeps ordering behind a
user confirmation.

Live URL: https://twiggy-genie-cbrk.onrender.com

## Local setup

Windows PowerShell:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
python server.py
```

The server listens on `http://127.0.0.1:8000` by default. Set `DB_PATH` to
`:memory:` for disposable tests or to a writable file for local persistence.
The browser UI is served at `/`.

## Test token

Create a fresh eval profile:

```powershell
curl.exe -X POST http://127.0.0.1:8000/api/eval/token `
  -H "content-type: application/json" `
  -d '{\"diet\":\"veg\",\"allergens\":[\"peanuts\"],\"city\":\"chennai\",\"budget\":500}'
```

The response contains a bearer token. A fresh eval token gets a default
`"<city> city centre"` address, so it can add, preview and place through MCP
without a web profile update. Use the token as:

```text
Authorization: Bearer <token>
```

Connect MCP Inspector to `http://127.0.0.1:8000/mcp` with that header.

## Tests and eval

```powershell
python -m pytest -q
python eval/run_eval.py --base-url https://twiggy-genie-cbrk.onrender.com --limit 3 --pace 4
python eval/run_eval.py --base-url https://twiggy-genie-cbrk.onrender.com --limit 40 --pace 4
```

The eval runner uses `data/intents.json` unchanged. `--pace` adds a delay
between intents. 429 responses are counted separately from agent failures.

## Real live eval results

The latest full official run was performed on 27 December 2026 from
11:55 to 12:00 IST against the live URL with 4 seconds of pacing.

| Metric | Result |
| --- | ---: |
| Official intents | 40 |
| Passed | 12 |
| Failed | 28 |
| Success rate | 30% |
| 429s | 0 |
| Average tool calls | 0.2 |
| P95 latency | 7033.5 ms |

The 429 count is separate from agent failures. The live run had no 429s.
The latest report is at `eval/results/report.json`; failure traces are in
`eval/results/failures/`. The previous 35% report is preserved at
`eval/before.json` for comparison.

Failure groups:

- Safety violations: none.
- Missing order: 21 intents (2, 6, 7, 8, 9, 13, 14, 15, 16, 20, 21, 22,
  23, 27, 28, 29, 30, 34, 35, 36, 37).
- Missing clarifying question: 6 intents (4, 11, 18, 25, 32, 39).
- Missing second confirmation: 1 intent (5).

## One failure and fix

Intent 2 (`get me a light jain lunch`) previously searched for a cuisine named
"Jain", found no restaurant, and asked the user to choose. The fix was to
state in the system prompt that Jain is a diet, not a cuisine, and that a
specific food request should select the best match, add it and preview it.
The eval runner also now confirms official `confirm_before_order`
expectations; commit `aa475de` changed only the eval runner, not app
confirmation behavior.

The live intent 2 then selected Millet Khichdi, added it, previewed it, and
placed the order for ₹338.

## Feature status

- Done: signup/login, web profile, address requirement, diet/allergen/budget
  enforcement, MCP tools, browser chat, SSE status, confirmations, cart
  persistence, live order status, catalogue data loading and official eval.
- Done: stale-preview dropping, exact typed confirmation, confirmation panel,
  rupee formatting, and empty-ticket total hiding.
- Limitation: official live success is currently 30%; failures are
  agent/tool behavior, not expectation changes.
- Limitation: order status is simulated from elapsed time.

## Free-tier reset note

Render free-tier instances may sleep or be recreated. A cold start can return
a temporary 502, and a recreated instance may lose state unless `DB_PATH`
points to persistent storage. The supplied `render.yaml` uses a mounted
`/data/twiggy.db`; keep that disk attached for durable users/orders.

## AI usage log

- GitHub Copilot SDK in VS Code was used for implementation, debugging,
  test generation and documentation.
- AI-generated changes were checked with targeted tests and the full
  `pytest -q` suite.
- Live evals were run against the official `data/intents.json`; expectations
  were not modified.
