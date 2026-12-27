import asyncio
import os
from pathlib import Path

os.environ["DB_PATH"] = ":memory:"

import httpx

import server


def static_source():
    return (Path(__file__).parent/"static"/"index.html").read_text(encoding="utf-8")


def test_static_index_is_served_from_root():
    async def run():
        transport = httpx.ASGITransport(app=server.app)
        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://test",
        ) as client:
            response = await client.get("/")
            assert response.status_code == 200
            assert response.headers["content-type"].startswith("text/html")
            assert "Twiggy Genie" in response.text
            assert "/landing/assets/" in response.text

    asyncio.run(run())


def test_app_and_landing_routes():
    async def run():
        transport = httpx.ASGITransport(app=server.app)
        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://test",
        ) as client:
            app = await client.get("/app")
            assert app.status_code == 200
            assert "What are we eating?" in app.text

            app_prefill = await client.get("/app", params={"ask": "Spicy"})
            assert app_prefill.status_code == 200
            assert "What are we eating?" in app_prefill.text

            landing = await client.get("/landing/")
            assert landing.status_code == 200
            assert "/landing/assets/" in landing.text

            asset = await client.get("/landing/assets/index-BOVXFYuH.css")
            assert asset.status_code == 200
            assert asset.headers["content-type"].startswith("text/css")

    asyncio.run(run())


def test_app_prefill_and_auth_hash_logic():
    source = static_source()
    assert "new URLSearchParams(location.search).get('ask')" in source
    assert "if(ask)$('#in').value=ask" in source
    assert "hash==='login'||hash==='signup'" in source
    assert "signup=hash==='signup'" in source
    assert "$('#auth').style.display='flex'" in source


def test_static_ui_uses_textcontent_only():
    source = static_source()
    assert "textContent" in source
    assert "innerHTML" not in source
    assert "insertAdjacentHTML" not in source
    assert "document.write" not in source


def test_static_ui_strips_markdown_bold_markers():
    source = static_source()
    assert "txt.textContent+=" in source
    assert ".replace(/\\*\\*/g,'')" in source


def test_static_ui_requires_click_to_confirm():
    source = static_source()
    send_start = source.index("function send")
    send_end = source.index("$('#f').onsubmit")
    send_block = source[send_start:send_end]
    yes_start = source.index("$('#yes').onclick")
    yes_end = source.index("['Spicy,", yes_start)
    yes_block = source[yes_start:yes_end]
    assert "if(busy)return" in yes_block
    assert yes_block.index("if(busy)return") < yes_block.index(
        "$('#yes').disabled=true"
    )
    assert "/api/chat/confirm" not in send_block
    assert "place_order" not in send_block
    assert "/api/chat/confirm" in yes_block
    assert "action:'confirm'" in yes_block


def test_static_ui_has_post_signup_profile_form():
    source = static_source()
    assert 'id="profile"' in source
    assert 'id="address"' in source
    assert 'id="diet"' in source
    assert 'id="allergens"' in source
    assert 'id="budget"' in source
    assert "post('/api/auth/profile'" in source
    assert "if(signup)$('#profile').style.display='flex'" in source


def test_static_ui_keeps_confirmation_panel_and_hides_empty_total():
    source = static_source()
    send_start = source.index("function send")
    send_end = source.index("$('#f').onsubmit")
    send_block = source[send_start:send_end]
    assert "$('#gate').classList.remove('on')" not in send_block
    assert "case'preview_dropped'" in source
    assert "const inr=n=>'₹'" in source
    assert "if(!it.length)" in source
    assert "$('#tot').hidden=true" in source


def test_static_ui_handles_aligned_events():
    source = static_source()
    for event in (
        "text_delta",
        "tool_call",
        "tool_result",
        "cart_update",
        "confirmation_required",
        "order_status",
    ):
        assert f"case'{event}'" in source
    assert "d.stage>1||d.second" in source
    assert "for(const e of j.events)" in source
    assert "new EventSource" in source
    assert "openStatus(d.result.order_id)" in source
    assert "statusStream?.close()" in source
    assert "if(d.status==='DELIVERED'||d.status==='CANCELLED')" in source
    assert "8 tools connected" not in source
