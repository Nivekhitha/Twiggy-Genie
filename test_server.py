import asyncio
import os

os.environ["DB_PATH"] = ":memory:"

import httpx

import server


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
