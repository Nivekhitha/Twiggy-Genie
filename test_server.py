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
