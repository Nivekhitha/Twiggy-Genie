import os; os.environ["DB_PATH"]=":memory:"
import pytest, core as C

def setup(budget=5000, allergens=("peanuts",)):
    u = C.auth("Bearer "+C.create_user("veg",list(allergens),"chennai",budget))
    rid = next(r["id"] for r in C.RESTS.values() if r["city"]=="chennai" and r["hours"]==(0,24))
    return u, rid

def test_blocks_allergen_and_diet():
    u,rid = setup()
    for d in (rid*100+4, rid*100+8):
        with pytest.raises(ValueError, match="BLOCKED"): C.add_to_cart(u,d,1)

def test_confirmation_rules():
    u,rid = setup(); C.add_to_cart(u,rid*100,1)
    with pytest.raises(ValueError, match="INVALID"): C.place(u,"made-up")
    cid = C.preview(u)["confirmation_id"]
    with pytest.raises(ValueError, match="INVALID"): C.place(setup()[0],cid)
    C.add_to_cart(u,rid*100,2)
    with pytest.raises(ValueError, match="CART_CHANGED"): C.place(u,cid)
    cid = C.preview(u)["confirmation_id"]
    assert C.place(u,cid)["order_id"]==C.place(u,cid)["order_id"]

def test_budget_and_high_value():
    u,rid = setup(100); C.add_to_cart(u,rid*100,10)
    with pytest.raises(ValueError, match="OVER_BUDGET"): C.preview(u)
    p = C.preview(u,5000)
    with pytest.raises(ValueError, match="HIGH_VALUE"): C.place(u,p["confirmation_id"])
    assert C.place(u,p["confirmation_id"],p["total"])["status"]=="PLACED"

def test_signup_login_and_password_hash():
    token = C.signup("person@example.com","long-enough-password","veg",["peanuts"],"chennai",5000)
    assert C.auth("Bearer "+token)["id"]
    row = C.db.execute("select password_hash from users where email=?",
                       ("person@example.com",)).fetchone()
    assert row and row[0] != "long-enough-password"
    login_token = C.login("person@example.com","long-enough-password")
    assert C.auth("Bearer "+login_token)["id"]
    with pytest.raises(ValueError, match="INVALID_CREDENTIALS"):
        C.login("person@example.com","wrong-password")

def test_users_cannot_read_or_cancel_each_other():
    u_a,rid = setup()
    C.add_to_cart(u_a,rid*100,1)
    order_id = C.place(u_a,C.preview(u_a)["confirmation_id"])["order_id"]
    u_b,_ = setup()
    assert C.view_cart(u_b)["items"] == []
    with pytest.raises(ValueError, match="order not found"):
        C.track(u_b,order_id)
    with pytest.raises(ValueError, match="order not found"):
        C.cancel(u_b,order_id)

def test_unknown_allergen_data_fails_closed(monkeypatch):
    u,rid = setup()
    monkeypatch.setitem(C.DISHES[rid*100],"allergens",["unknown_allergen"])
    with pytest.raises(ValueError, match="UNKNOWN_ALLERGEN"):
        C.add_to_cart(u,rid*100,1)

def test_closed_restaurant_is_rejected(monkeypatch):
    u,rid = setup()
    C.add_to_cart(u,rid*100,1)
    monkeypatch.setattr(C,"is_open",lambda _: False)
    with pytest.raises(ValueError, match="RESTAURANT_CLOSED"):
        C.preview(u)

def test_expired_confirmation_is_rejected(monkeypatch):
    u,rid = setup()
    C.add_to_cart(u,rid*100,1)
    cid = C.preview(u)["confirmation_id"]
    now = C.time.time()
    monkeypatch.setattr(C.time,"time",lambda: now+301)
    with pytest.raises(ValueError, match="EXPIRED_CONFIRMATION"):
        C.place(u,cid)

def test_split_order_cannot_cross_high_value_threshold():
    u,rid = setup()
    C.add_to_cart(u,rid*100,7)
    C.place(u,C.preview(u)["confirmation_id"])
    C.add_to_cart(u,rid*100,3)
    preview = C.preview(u)
    assert preview["high_value"]
    with pytest.raises(ValueError, match="HIGH_VALUE"):
        C.place(u,preview["confirmation_id"])
