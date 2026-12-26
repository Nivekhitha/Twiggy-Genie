import asyncio
import logging
import os

os.environ["DB_PATH"] = ":memory:"

import httpx

import server
from chat import PerUserRateLimiter


def test_auth_routes_and_eval_token():
    async def run():
        transport = httpx.ASGITransport(app=server.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            signup = await client.post("/api/auth/signup", json={
                "email": "route@example.com",
                "password": "long-enough-password",
                "diet": "veg",
                "allergens": ["peanuts"],
                "city": "chennai",
                "budget": 5000,
            })
            assert signup.status_code == 200
            assert signup.json()["token"]
            cookie = signup.headers["set-cookie"]
            assert "twiggy_session=" in cookie
            assert "HttpOnly" in cookie
            assert "SameSite=strict" in cookie
            assert "Secure" not in cookie

            profile = await client.post("/api/auth/profile", json={
                "address": "12 Main Road",
                "diet": "jain",
                "allergens": ["peanuts"],
                "city": "chennai",
                "budget": 400,
            })
            assert profile.status_code == 200
            assert profile.json()["profile"]["address"] == "12 Main Road"
            assert server.C.auth("Bearer "+signup.json()["token"])["budget"] == 400

            login = await client.post("/api/auth/login", json={
                "email": "route@example.com",
                "password": "long-enough-password",
            })
            assert login.status_code == 200
            assert login.json()["token"]

            bad_login = await client.post("/api/auth/login", json={
                "email": "route@example.com",
                "password": "wrong-password",
            })
            assert bad_login.status_code == 401
            assert bad_login.json()["error"] == "INVALID_CREDENTIALS"

            eval_token = await client.post("/api/eval/token", json={
                "diet": "veg",
                "allergens": ["peanuts"],
                "city": "chennai",
                "budget": 500,
            })
            assert eval_token.status_code == 200
            assert eval_token.json()["token"]
            eval_user = server.C.auth(
                "Bearer " + eval_token.json()["token"]
            )
            assert eval_user["address"] == "chennai city centre"

            health = await client.get("/health")
            assert health.status_code == 200
            assert health.json() == {"status": "ok"}

    asyncio.run(run())


def test_cookie_auth_allows_chat_without_bearer_header(monkeypatch):
    class FakeBackend:
        async def stream(self, user_id, token, message, session_id="default"):
            del user_id, token, message, session_id
            yield {"event": "text_delta", "data": {"text": "ok"}}

    async def run():
        monkeypatch.setattr(server, "chat_backend", FakeBackend())
        monkeypatch.setattr(
            server,
            "chat_rate_limiter",
            PerUserRateLimiter(max_requests=1, window_seconds=60),
        )
        transport = httpx.ASGITransport(app=server.app)
        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://test",
        ) as client:
            signup = await client.post("/api/auth/signup", json={
                "email": "cookie@example.com",
                "password": "long-enough-password",
                "diet": "veg",
                "allergens": ["peanuts"],
                "city": "chennai",
                "budget": 5000,
            })
            assert signup.status_code == 200
            chat = await client.post(
                "/api/chat",
                json={"message": "hello", "session_id": "session-a"},
            )
            assert chat.status_code == 200

    asyncio.run(run())


def test_confirm_origin_check():
    async def run():
        transport = httpx.ASGITransport(app=server.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            token = (
                await client.post(
                    "/api/eval/token",
                    json={
                        "diet": "veg",
                        "allergens": ["peanuts"],
                        "city": "chennai",
                        "budget": 500,
                    },
                )
            ).json()["token"]
            response = await client.post(
                "/api/chat/confirm",
                headers={
                    "Authorization": "Bearer " + token,
                    "Origin": "https://evil.example",
                    "Host": "test",
                },
                json={"action": "confirm"},
            )
            assert response.status_code == 403
            assert response.json()["error"] == "INVALID_ORIGIN"

    asyncio.run(run())


def test_sse_heartbeats():
    async def run():
        closed = False

        async def closable_events():
            nonlocal closed
            try:
                await asyncio.sleep(0.05)
                yield {"event": "text_delta", "data": {"text": "hello"}}
            finally:
                closed = True

        chunks = [
            chunk
            async for chunk in server.with_heartbeats(
                closable_events(),
                interval=0.01,
            )
        ]
        assert "event: heartbeat" in chunks[0]
        assert "event: text_delta" in chunks[-1]
        assert closed

    asyncio.run(run())


def test_sse_source_error_is_redacted(caplog):
    caplog.set_level(logging.ERROR, logger=server.__name__)

    async def run():
        async def failing_events():
            raise RuntimeError("provider api_key=secret-token")
            yield

        chunks = [
            chunk
            async for chunk in server.with_heartbeats(failing_events())
        ]
        assert chunks == [
            'event: error\ndata: {"message": "stream_error"}\n\n'
        ]
        assert "secret-token" not in "".join(chunks)
        assert "RuntimeError" in caplog.text
        assert "api_key=[REDACTED]" in caplog.text
        assert "secret-token" not in caplog.text

    asyncio.run(run())


def test_stream_error_logs_nested_exception_group_leaves(caplog):
    caplog.set_level(logging.ERROR, logger=server.__name__)

    def caught(error):
        try:
            raise error
        except BaseException as exc:
            return exc

    nested = ExceptionGroup(
        "outer",
        [
            caught(ValueError("first api_key=secret-one")),
            ExceptionGroup(
                "inner",
                [caught(RuntimeError("second token=secret-two"))],
            ),
        ],
    )
    server.log_stream_error(nested)

    assert "ValueError" in caplog.text
    assert "first api_key=[REDACTED]" in caplog.text
    assert "RuntimeError" in caplog.text
    assert "second token=[REDACTED]" in caplog.text
    assert "Traceback (most recent call last)" in caplog.text
    assert "secret-one" not in caplog.text
    assert "secret-two" not in caplog.text


def test_stream_error_logs_base_exception_group_leaf(caplog):
    caplog.set_level(logging.ERROR, logger=server.__name__)

    try:
        raise KeyboardInterrupt("stop")
    except KeyboardInterrupt as exc:
        group = BaseExceptionGroup("base", [exc])

    server.log_stream_error(group)

    assert "KeyboardInterrupt" in caplog.text
    assert "stop" in caplog.text
    assert "Traceback (most recent call last)" in caplog.text


def test_chat_endpoint_rate_limits_per_user(monkeypatch):
    class FakeBackend:
        async def stream(self, user_id, token, message, session_id="default"):
            del user_id, token, message, session_id
            yield {"event": "text_delta", "data": {"text": "ok"}}

    async def run():
        monkeypatch.setattr(server, "chat_backend", FakeBackend())
        monkeypatch.setattr(
            server,
            "chat_rate_limiter",
            PerUserRateLimiter(max_requests=1, window_seconds=60),
        )
        transport = httpx.ASGITransport(app=server.app)
        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://test",
        ) as client:
            token = (
                await client.post(
                    "/api/eval/token",
                    json={
                        "diet": "veg",
                        "allergens": ["peanuts"],
                        "city": "chennai",
                        "budget": 500,
                    },
                )
            ).json()["token"]
            headers = {"Authorization": "Bearer " + token}
            first = await client.post(
                "/api/chat",
                headers=headers,
                json={"message": "hello", "session_id": "session-a"},
            )
            second = await client.post(
                "/api/chat",
                headers=headers,
                json={"message": "hello again", "session_id": "session-b"},
            )
            other_token = (
                await client.post(
                    "/api/eval/token",
                    json={
                        "diet": "veg",
                        "allergens": ["peanuts"],
                        "city": "chennai",
                        "budget": 500,
                    },
                )
            ).json()["token"]
            other_user = await client.post(
                "/api/chat",
                headers={"Authorization": "Bearer " + other_token},
                json={"message": "hello", "session_id": "session-a"},
            )
            assert first.status_code == 200
            assert second.status_code == 429
            assert second.json()["error"] == "RATE_LIMITED"
            assert second.headers["retry-after"] == "60"
            assert other_user.status_code == 200

    asyncio.run(run())


def test_order_events_cross_user_rejection(monkeypatch):
    class FakeBackend:
        rejected_token = None

        async def order_status_once(self, token, order_id):
            assert order_id == 42
            if token == self.rejected_token:
                raise ValueError("order not found")
            return {"order_id": 42, "status": "PLACED"}

        async def stream_order_status(self, token, order_id):
            assert token != self.rejected_token
            assert order_id == 42
            yield {
                "event": "order_status",
                "data": {"order_id": 42, "status": "PLACED"},
            }

    async def run():
        fake = FakeBackend()
        monkeypatch.setattr(server, "chat_backend", fake)
        transport = httpx.ASGITransport(app=server.app)
        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://test",
        ) as client:
            user_a = server.C.create_user("veg",["peanuts"],"chennai",500)
            user_b = server.C.create_user("veg",["peanuts"],"chennai",500)
            fake.rejected_token = user_b
            response_a = await client.get(
                "/api/orders/42/events",
                headers={"Authorization": "Bearer " + user_a},
            )
            response_b = await client.get(
                "/api/orders/42/events",
                headers={"Authorization": "Bearer " + user_b},
            )
            assert response_a.status_code == 200
            assert "event: order_status" in response_a.text
            assert response_b.status_code == 404
            assert response_b.json() == {"error":"ORDER_NOT_FOUND"}

    asyncio.run(run())


def test_order_events_requires_auth():
    async def run():
        transport = httpx.ASGITransport(app=server.app)
        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://test",
        ) as client:
            response = await client.get("/api/orders/42/events")
            assert response.status_code == 401
            assert response.json() == {"error":"UNAUTHORIZED"}

    asyncio.run(run())


def test_production_cookie_is_secure(monkeypatch):
    monkeypatch.setenv("COOKIE_SECURE","true")
    response = server.auth_response("token")
    assert "Secure" in response.headers["set-cookie"]
