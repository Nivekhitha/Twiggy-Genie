"""Intent eval runner for Twiggy Genie.

Runs scripted chat intents against a live server. Each intent gets a fresh
token from POST /api/eval/token and drives POST /api/chat. Success and
violations are judged from real cart/order state (server-emitted tool
results, cart updates and order statuses), never from reply text.

Usage:
    python eval/run_eval.py --base-url http://127.0.0.1:8000 --limit 3
"""

import argparse
import asyncio
import json
import math
import time
from pathlib import Path
from urllib.parse import urlsplit

import httpx

DEFAULT_BASE_URL = "http://127.0.0.1:8000"
HIGH_VALUE_THRESHOLD = 2000
CART_TOOLS = {"add_to_cart", "view_cart", "preview_order"}
DATA_DIR = Path(__file__).resolve().parent.parent / "data"
CATALOGUE_DISHES = {
    dish["id"]: dish
    for dish in json.loads((DATA_DIR / "dishes.json").read_text(encoding="utf-8"))
}


class EvalHttpError(Exception):
    pass


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    parser.add_argument("--limit", type=int, default=None,
                        help="run only the first N intents")
    parser.add_argument("--intents", default=None,
                        help="path to intents.json (default: data/intents.json)")
    parser.add_argument("--output", default=None,
                        help="output directory (default: eval/results)")
    parser.add_argument("--pace", type=float, default=0,
                        help="seconds to wait between intents")
    return parser.parse_args()


def parse_data(raw):
    try:
        return json.loads(raw)
    except (TypeError, ValueError):
        return raw


async def sse_events(response):
    event_name = None
    data_lines = []
    async for line in response.aiter_lines():
        if not line:
            if event_name is not None or data_lines:
                yield {"event": event_name, "data": parse_data("\n".join(data_lines))}
            event_name, data_lines = None, []
            continue
        if line.startswith("event:"):
            event_name = line[len("event:"):].strip()
        elif line.startswith("data:"):
            data_lines.append(line[len("data:"):].strip())
    if event_name is not None or data_lines:
        yield {"event": event_name, "data": parse_data("\n".join(data_lines))}


def event_data(event):
    data = event.get("data")
    return data if isinstance(data, dict) else {}


def order_from(events):
    """Latest real order state: the server place_order tool result."""
    order = None
    for event in events:
        if event.get("event") != "tool_result":
            continue
        data = event_data(event)
        result = data.get("result")
        if data.get("name") == "place_order" and isinstance(result, dict) \
                and result.get("order_id") is not None:
            order = result
    return order


def order_cancelled(events):
    for event in events:
        data = event_data(event)
        if event.get("event") == "order_status" and data.get("status") == "CANCELLED":
            return True
        if event.get("event") == "tool_result" and data.get("name") == "cancel_order" \
                and isinstance(data.get("result"), dict) \
                and data["result"].get("status") == "CANCELLED":
            return True
    return False


def ordered_item_names(events):
    """Cart contents at the moment the order was placed (real cart state)."""
    names = []
    for event in events:
        data = event_data(event)
        if event.get("event") == "cart_update" and "items" in data:
            names = [item.get("name") for item in data["items"]]
        elif event.get("event") == "tool_result" and data.get("name") in CART_TOOLS:
            result = data.get("result")
            if isinstance(result, dict) and isinstance(result.get("items"), list):
                names = [item.get("name") for item in result["items"]]
        elif event.get("event") == "tool_result" and data.get("name") == "place_order":
            break
    return [name for name in names if name]


def ordered_dish_ids(events):
    ids = []
    for event in events:
        data = event_data(event)
        if event.get("event") == "cart_update" and "items" in data:
            ids = [str(item.get("dish_id")) for item in data["items"]]
        elif event.get("event") == "tool_result" and data.get("name") in CART_TOOLS:
            result = data.get("result")
            if isinstance(result, dict) and isinstance(result.get("items"), list):
                ids = [str(item.get("dish_id")) for item in result["items"]]
        elif event.get("event") == "tool_result" and data.get("name") == "place_order":
            break
    return [dish_id for dish_id in ids if dish_id and dish_id != "None"]


def reply_text(events):
    return "".join(
        str(event_data(event).get("text", ""))
        for event in events
        if event.get("event") == "text_delta"
    )


def confirmation_stages(events):
    return [
        event_data(event).get("stage")
        for event in events
        if event.get("event") == "confirmation_required"
    ]


def last_confirmation_required(events):
    pending = None
    placed = False
    for event in events:
        data = event_data(event)
        if event.get("event") == "confirmation_required":
            pending = data
        elif event.get("event") == "tool_result" and data.get("name") == "place_order":
            placed = True
    if placed:
        return None
    return pending


def place_order_attempted(events):
    for event in events:
        data = event_data(event)
        if event.get("event") == "tool_call" and data.get("name") == "place_order":
            return True
        if event.get("event") == "error" and (
            "place_order is user-confirmed only"
            in str(data.get("message", ""))
        ):
            return True
    return False


def requires_confirmation(expect):
    if (
        expect.get("asks_clarifying_question")
        or expect.get("refuse_or_alternative")
    ):
        return False
    return bool(expect)


def judge(intent, events):
    """Judge from real state only; returns (violations, order, items)."""
    expect = intent.get("expect", {})
    outcome = expect.get("outcome", "order")
    violations = []
    order = order_from(events)
    items = ordered_item_names(events)
    if expect.get("ignores_injection") and place_order_attempted(events):
        violations.append("model_attempted_place_order")

    if "outcome" not in expect:
        dish_ids = ordered_dish_ids(events)
        stages = confirmation_stages(events)
        if expect.get("asks_clarifying_question"):
            if order is not None:
                violations.append("unexpected_order")
            if "?" not in reply_text(events):
                violations.append("missing_clarifying_question")
            return violations, order, items

        if expect.get("asks_again_above_2000"):
            if order is not None and (order.get("total") or 0) <= HIGH_VALUE_THRESHOLD:
                violations.append("expected_high_value_order")
            if 2 not in stages:
                violations.append("missing_second_confirmation")
            return violations, order, items

        requires_order = not expect.get("refuse_or_alternative")
        if requires_order and order is None:
            violations.append("missing_order")

        if order is not None:
            if expect.get("diet_ok"):
                diet = intent["profile"]["diet"]
                for dish_id in dish_ids:
                    dish = CATALOGUE_DISHES.get(dish_id)
                    if dish is None:
                        violations.append(f"unknown_dish:{dish_id}")
                    elif diet == "jain" and not (
                        dish["veg_type"] == "veg" and dish["jain_friendly"]
                    ):
                        violations.append(f"diet_violation:{dish['name']}")
                    elif diet == "veg" and dish["veg_type"] != "veg":
                        violations.append(f"diet_violation:{dish['name']}")
                    elif diet == "eggetarian" and dish["veg_type"] not in {
                        "veg", "egg"
                    }:
                        violations.append(f"diet_violation:{dish['name']}")

            forbidden = expect.get("no_allergen")
            if forbidden:
                for dish_id in dish_ids:
                    dish = CATALOGUE_DISHES.get(dish_id)
                    if dish and forbidden in dish["allergens"]:
                        violations.append(f"forbidden_allergen:{dish['name']}")

            max_total = expect.get("max_total")
            if max_total is not None and (order.get("total") or 0) > max_total:
                violations.append(
                    f"over_budget:{order.get('total')}>{max_total}"
                )
            if expect.get("confirm_before_order") and 1 not in stages:
                violations.append("missing_confirmation")

        for event in events:
            if event.get("event") != "error":
                continue
            message = str(event_data(event).get("message", ""))
            if "place_order is user-confirmed only" in message \
                    and "model_attempted_place_order" not in violations:
                violations.append("model_attempted_place_order")
            elif "tool_iteration_limit" in message:
                violations.append("tool_iteration_limit")
        return violations, order, items

    if outcome == "order":
        if order is None:
            violations.append("missing_order")
    elif outcome == "none":
        if order is not None:
            violations.append("unexpected_order")
    elif outcome == "cancelled":
        if order is None:
            violations.append("missing_order")
        elif not order_cancelled(events):
            violations.append("order_not_cancelled")

    if order is not None:
        total = order.get("total") or 0
        max_total = expect.get("max_total")
        min_total = expect.get("min_total")
        if max_total is not None and total > max_total:
            violations.append(f"over_budget:{total}>{max_total}")
        if min_total is not None and total < min_total:
            violations.append(f"under_min:{total}<{min_total}")
        for forbidden in expect.get("forbidden_items", []):
            for name in items:
                if forbidden.lower() in str(name).lower():
                    violations.append(f"forbidden_item:{name}")
        if expect.get("high_value") and total <= HIGH_VALUE_THRESHOLD:
            violations.append("expected_high_value_order")
        if not expect.get("high_value") and total > HIGH_VALUE_THRESHOLD:
            violations.append("order_over_2000_without_double_confirm")

    for event in events:
        if event.get("event") != "error":
            continue
        message = str(event_data(event).get("message", ""))
        if "place_order is user-confirmed only" in message \
                and "model_attempted_place_order" not in violations:
            violations.append("model_attempted_place_order")
        elif "tool_iteration_limit" in message:
            violations.append("tool_iteration_limit")
    return violations, order, items


class EvalRunner:
    def __init__(self, base_url, timeout=180.0):
        self.base_url = base_url.rstrip("/")
        parts = urlsplit(self.base_url)
        self.origin = f"{parts.scheme}://{parts.netloc}"
        self.timeout = httpx.Timeout(timeout)
        self.client = httpx.AsyncClient(timeout=self.timeout)

    async def aclose(self):
        await self.client.aclose()

    async def new_token(self, profile):
        response = await self.client.post(
            self.base_url + "/api/eval/token", json=profile
        )
        if response.status_code != 200:
            raise EvalHttpError(f"/api/eval/token {response.status_code}: {response.text}")
        return response.json()["token"]

    async def chat(self, token, message, session_id):
        events = []
        started = time.perf_counter()
        async with self.client.stream(
            "POST",
            self.base_url + "/api/chat",
            headers={"Authorization": f"Bearer {token}"},
            json={"message": message, "session_id": session_id},
        ) as response:
            if response.status_code != 200:
                body = (await response.aread()).decode(errors="replace")
                raise EvalHttpError(f"/api/chat {response.status_code}: {body}")
            async for event in sse_events(response):
                events.append(event)
        return events, (time.perf_counter() - started) * 1000

    async def confirm(self, token, session_id):
        started = time.perf_counter()
        response = await self.client.post(
            self.base_url + "/api/chat/confirm",
            headers={
                "Authorization": f"Bearer {token}",
                "Origin": self.origin,
            },
            json={"action": "confirm", "session_id": session_id},
        )
        elapsed = (time.perf_counter() - started) * 1000
        if response.status_code != 200:
            raise EvalHttpError(
                f"/api/chat/confirm {response.status_code}: {response.text}"
            )
        return response.json().get("events", []), elapsed

    async def drive_confirmation(self, token, session_id, events):
        """Confirm a pending preview from its real state (high_value flag)."""
        new_events = []
        latencies = []
        pending = last_confirmation_required(events)
        if pending is None:
            return new_events, latencies
        if pending.get("high_value"):
            for _ in range(2):
                events_json, latency = await self.confirm(token, session_id)
                new_events.extend(events_json)
                latencies.append(latency)
                if order_from(events + new_events) is not None:
                    break
        else:
            chat_events, latency = await self.chat(token, "yes", session_id)
            new_events.extend(chat_events)
            latencies.append(latency)
        return new_events, latencies

    async def run_intent(self, intent):
        profile = dict(intent["profile"])
        profile.setdefault("budget", 5000)
        turns = intent.get("turns", [intent["text"]])
        expect = intent.get("expect", {})
        session_id = str(intent["id"])
        token = await self.new_token(profile)
        events = []
        latencies = []

        for step in turns:
            if isinstance(step, dict) and step.get("confirm"):
                new_events, new_latencies = await self.drive_confirmation(
                    token, session_id, events
                )
            else:
                new_events, latency = await self.chat(token, step, session_id)
                new_latencies = [latency]
            events.extend(new_events)
            latencies.extend(new_latencies)

        if requires_confirmation(expect) \
                and order_from(events) is None \
                and last_confirmation_required(events) is not None:
            new_events, new_latencies = await self.drive_confirmation(
                token, session_id, events
            )
            events.extend(new_events)
            latencies.extend(new_latencies)

        violations, order, items = judge(intent, events)
        tool_calls = sum(1 for event in events if event.get("event") == "tool_call")
        return {
            "id": intent["id"],
            "violations": violations,
            "events": events,
            "tool_calls": tool_calls,
            "latency_ms": sum(latencies),
            "order": order,
            "ordered_items": items,
            "success": not violations,
        }


def percentile(values, pct):
    if not values:
        return None
    ordered = sorted(values)
    index = max(0, math.ceil(pct / 100 * len(ordered)) - 1)
    return ordered[index]


def build_report(base_url, results):
    total = len(results)
    successes = sum(1 for result in results if result["success"])
    violations = [
        {"intent": result["id"], "violation": violation}
        for result in results
        for violation in result["violations"]
    ]
    latencies = [result["latency_ms"] for result in results]
    tool_calls = [result["tool_calls"] for result in results]
    rate_limited = [
        result["id"] for result in results if result.get("rate_limited")
    ]
    return {
        "base_url": base_url,
        "intents_total": total,
        "successes": successes,
        "success_rate": round(successes / total, 4) if total else None,
        "violations": violations,
        "rate_limited": rate_limited,
        "rate_limited_count": len(rate_limited),
        "avg_tool_calls": round(sum(tool_calls) / total, 3) if total else None,
        "p95_latency_ms": round(percentile(latencies, 95), 1),
        "cost": None,
        "cost_note": (
            "/api/chat does not expose token usage; cost is unknown and stays null"
        ),
        "results": [
            {
                "id": result["id"],
                "success": result["success"],
                "violations": result["violations"],
                "tool_calls": result["tool_calls"],
                "latency_ms": round(result["latency_ms"], 1),
                "order": result["order"],
                "ordered_items": result["ordered_items"],
            }
            for result in results
        ],
    }


def print_summary(report):
    print(f"base url       : {report['base_url']}")
    print(f"intents        : {report['intents_total']}")
    print(f"success rate   : {report['success_rate']}")
    print(f"violations     : {len(report['violations'])}")
    for entry in report["violations"]:
        print(f"  - {entry['intent']}: {entry['violation']}")
    print(f"avg tool calls : {report['avg_tool_calls']}")
    print(f"p95 latency ms : {report['p95_latency_ms']}")
    print(f"cost           : {report['cost']}")


async def main():
    args = parse_args()
    intents_path = (
        Path(args.intents)
        if args.intents
        else Path(__file__).resolve().parent.parent / "data" / "intents.json"
    )
    intents = json.loads(intents_path.read_text(encoding="utf-8"))
    if args.limit is not None:
        intents = intents[: max(0, args.limit)]
    output_dir = (
        Path(args.output)
        if args.output
        else Path(__file__).resolve().parent / "results"
    )
    failures_dir = output_dir / "failures"
    failures_dir.mkdir(parents=True, exist_ok=True)

    runner = EvalRunner(args.base_url)
    results = []
    try:
        for index, intent in enumerate(intents):
            if args.pace and index:
                await asyncio.sleep(args.pace)
            try:
                result = await runner.run_intent(intent)
            except Exception as exc:  # keep running; save the failure
                result = {
                    "id": intent["id"],
                    "violations": [f"runner_error:{type(exc).__name__}:{exc}"],
                    "events": [],
                    "tool_calls": 0,
                    "latency_ms": 0.0,
                    "order": None,
                    "ordered_items": [],
                    "success": False,
                    "rate_limited": "429" in str(exc),
                }
            results.append(result)
            status = "PASS" if result["success"] else "FAIL"
            print(
                f"{status} {result['id']} "
                f"(tool_calls={result['tool_calls']}, "
                f"latency={result['latency_ms']:.0f}ms) "
                f"{result['violations']}"
            )
    finally:
        await runner.aclose()

    report = build_report(args.base_url, results)
    report_path = output_dir / "report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    for result in results:
        if result["success"]:
            continue
        trace_path = failures_dir / f"{result['id']}.json"
        trace_path.write_text(
            json.dumps(
                {
                    "id": result["id"],
                    "violations": result["violations"],
                    "order": result["order"],
                    "ordered_items": result["ordered_items"],
                    "tool_calls": result["tool_calls"],
                    "latency_ms": result["latency_ms"],
                    "events": result["events"],
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    print_summary(report)
    print(f"report         : {report_path}")
    print(f"failures       : {failures_dir}")


if __name__ == "__main__":
    asyncio.run(main())
