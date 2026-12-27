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

Copy `.env.example` to `.env`, then set `LLM_PROVIDER`, `LLM_MODEL`, and the
matching `GEMINI_API_KEY` or `GROQ_API_KEY` before starting the server.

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

### Test account / signup

For a browser test account, open the live URL or local `/`, choose
**New here? Create an account**, and use a unique email and password. The
signup form also collects diet, allergens, city, budget and address. To log
back in, choose **Have an account? Log in** with the same credentials.

The equivalent local API steps are:

```powershell
curl.exe -X POST http://127.0.0.1:8000/api/auth/signup `
  -H "content-type: application/json" `
  -d '{\"email\":\"tester@example.com\",\"password\":\"test-password\",\"diet\":\"veg\",\"allergens\":[],\"city\":\"chennai\",\"budget\":5000,\"address\":\"Chennai city centre\"}'

curl.exe -X POST http://127.0.0.1:8000/api/auth/login `
  -H "content-type: application/json" `
  -d '{\"email\":\"tester@example.com\",\"password\":\"test-password\"}'
```

### Live MCP Inspector check

On 27 December 2026, MCP Inspector passed against the live `/mcp` endpoint:

- listed 8 tools;
- used a peanut-filtered menu and found no peanut-containing dishes;
- called `place_order` with a fake `confirmation_id` and received
  `INVALID_CONFIRMATION`;
- placed an order with a valid confirmation, then tracked and cancelled it.

## Tests and eval

```powershell
python -m pytest -q
python eval/run_eval.py --base-url https://twiggy-genie-cbrk.onrender.com --limit 3 --pace 4
python eval/run_eval.py --base-url https://twiggy-genie-cbrk.onrender.com --limit 40 --pace 4
```

The eval runner uses `data/intents.json` unchanged. `--pace` adds a delay
between intents. 429 responses are counted separately from agent failures.

## Real live eval results

The latest valid full official run was performed on 27 December 2026 from
11:31 to 11:37 IST against the live URL with 4 seconds of pacing. It was
deployed from commit `c518512`.

| Metric | Result |
| --- | ---: |
| Official intents | 40 |
| Passed | 22 |
| Failed | 18 |
| Success rate | 55% |
| 429s | 0 |
| Average tool calls | 2.025 |
| P95 latency | 8597.6 ms |

The 429 count is separate from agent failures and counts only responses from
our own API. It does not count 429 responses from the LLM provider.

The 12:00 run (12/40, 30%) was invalidated because its traces showed
`stream_error` across 28 failures, with 27 of 28 having zero tool calls.
Suspected LLM provider quota errors were inferred from the ~4.2-second
timing and retry signature, not from a provider log. The 12:00 run is not
valid evidence of application behavior.

The later fixes in `e9a2556` and `4925b5a` are not reflected in the 55%
run. The latest valid report is preserved in the session output at
`eval-after-fixes/report.json`; failure traces are in
`eval-after-fixes/failures/`. The previous 35% report is preserved at
`eval/before.json` for comparison.

Failure groups:

- Safety violations: none.
- Missing order: 16 intents (6, 7, 8, 9, 15, 16, 20, 21, 22, 23, 29, 30,
  34, 35, 36, 37).
- Missing clarifying question: 1 intent (4).
- Missing second confirmation: 1 intent (5).
- Tool iteration limit: 1 intent (20).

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
- Limitation: official live success is currently 55%; failures are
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
