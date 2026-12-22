import asyncio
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
    async def events():
        await asyncio.sleep(0.05)
        yield {"event": "text_delta", "data": {"text": "hello"}}

    async def run():
        chunks = [
            chunk
            async for chunk in server.with_heartbeats(events(), interval=0.01)
        ]
        assert "event: heartbeat" in chunks[0]
        assert "event: text_delta" in chunks[-1]

    asyncio.run(run())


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
