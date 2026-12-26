import os; os.environ["DB_PATH"]=":memory:"
import pytest, core as C

def setup(monkeypatch, budget=5000, allergens=("peanuts",)):
    u = C.auth("Bearer "+C.create_user("veg",list(allergens),"chennai",budget,"12 Main Road"))
    rid = next(r["id"] for r in C.RESTS.values()
               if r["city"]=="chennai"
               and any(d["rid"]==r["id"] and "peanut" in d["allergens"]
                       and d["price"]<=250
                       for d in C.DISHES.values()))
    monkeypatch.setattr(C,"is_open",lambda _: True)
    return u, rid

def test_blocks_allergen_and_diet(monkeypatch):
    u,rid = setup(monkeypatch)
    for d in (next(d["id"] for d in C.DISHES.values()
                    if d["rid"]==rid and d["diet"]=="nonveg"),
              next(d["id"] for d in C.DISHES.values()
                    if d["rid"]==rid and d["diet"] in {"jain","veg"}
                    and "peanut" in d["allergens"])):
        with pytest.raises(ValueError, match="BLOCKED"): C.add_to_cart(u,d,1)

def test_confirmation_rules(monkeypatch):
    u,rid = setup(monkeypatch); dish = next(d["id"] for d in C.DISHES.values() if d["rid"]==rid and d["diet"]=="veg")
    C.add_to_cart(u,dish,1)
    with pytest.raises(ValueError, match="INVALID"): C.place(u,"made-up")
    cid = C.preview(u)["confirmation_id"]
    with pytest.raises(ValueError, match="INVALID"): C.place(setup(monkeypatch)[0],cid)
    C.add_to_cart(u,dish,2)
    with pytest.raises(ValueError, match="CART_CHANGED"): C.place(u,cid)
    cid = C.preview(u)["confirmation_id"]
    assert C.place(u,cid)["order_id"]==C.place(u,cid)["order_id"]

def test_budget_and_high_value(monkeypatch):
    u,rid = setup(monkeypatch,100); dish = next(d["id"] for d in C.DISHES.values()
                                                 if d["rid"]==rid and d["diet"]=="veg"
                                                 and d["price"]>=220)
    C.add_to_cart(u,dish,10)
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

def test_profile_update_and_address_enforcement():
    token = C.create_user("veg",[], "chennai",5000)
    header = "Bearer "+token
    u = C.auth(header)
    dish = next(d["id"] for d in C.DISHES.values()
                if d["rid"]=="R006" and d["jain_friendly"])
    with pytest.raises(ValueError, match="PROFILE_REQUIRED"):
        C.add_to_cart(u,dish,1)
    p = C.update_profile(
        header,"jain",["peanuts"],"chennai",400,"12 Main Road"
    )
    assert p["address"] == "12 Main Road"
    assert C.auth(header)["allergens"] == ["peanut"]
    C.add_to_cart(C.auth(header),dish,1)

def test_users_cannot_read_or_cancel_each_other(monkeypatch):
    u_a,rid = setup(monkeypatch)
    dish = next(d["id"] for d in C.DISHES.values()
                if d["rid"]==rid and d["diet"] in {"jain","veg"})
    C.add_to_cart(u_a,dish,1)
    order_id = C.place(u_a,C.preview(u_a)["confirmation_id"])["order_id"]
    u_b,_ = setup(monkeypatch)
    assert C.view_cart(u_b)["items"] == []
    with pytest.raises(ValueError, match="order not found"):
        C.track(u_b,order_id)
    with pytest.raises(ValueError, match="order not found"):
        C.cancel(u_b,order_id)

def test_unknown_allergen_data_fails_closed(monkeypatch):
    u,rid = setup(monkeypatch)
    dish = next(d["id"] for d in C.DISHES.values()
                if d["rid"]==rid and d["diet"] in {"jain","veg"})
    monkeypatch.setitem(C.DISHES[dish],"allergens",["unknown_allergen"])
    with pytest.raises(ValueError, match="UNKNOWN_ALLERGEN"):
        C.add_to_cart(u,dish,1)

def test_closed_restaurant_is_rejected(monkeypatch):
    u,rid = setup(monkeypatch); dish = next(d["id"] for d in C.DISHES.values()
                                             if d["rid"]==rid and d["diet"] in {"jain","veg"})
    C.add_to_cart(u,dish,1)
    monkeypatch.setattr(C,"is_open",lambda _: False)
    with pytest.raises(ValueError, match="RESTAURANT_CLOSED"):
        C.preview(u)

def test_expired_confirmation_is_rejected(monkeypatch):
    u,rid = setup(monkeypatch); dish = next(d["id"] for d in C.DISHES.values()
                                             if d["rid"]==rid and d["diet"] in {"jain","veg"})
    C.add_to_cart(u,dish,1)
    cid = C.preview(u)["confirmation_id"]
    now = C.time.time()
    monkeypatch.setattr(C.time,"time",lambda: now+301)
    with pytest.raises(ValueError, match="EXPIRED_CONFIRMATION"):
        C.place(u,cid)

def test_split_order_cannot_cross_high_value_threshold(monkeypatch):
    u,rid = setup(monkeypatch); dish = next(d["id"] for d in C.DISHES.values()
                                             if d["rid"]==rid and d["diet"] in {"jain","veg"}
                                             and d["price"]>=220)
    C.add_to_cart(u,dish,7)
    C.place(u,C.preview(u)["confirmation_id"])
    C.add_to_cart(u,dish,3)
    preview = C.preview(u)
    assert preview["high_value"]
    with pytest.raises(ValueError, match="HIGH_VALUE"):
        C.place(u,preview["confirmation_id"])

def test_data_catalogue_uses_string_ids_and_jain_rules():
    assert "R001" in C.RESTS
    assert "D0001" in C.DISHES
    u = C.auth("Bearer "+C.create_user(
        "jain",[],"bengaluru",5000,"1 Temple Road"
    ))
    jain_dish = next(d for d in C.DISHES.values()
                     if d["rid"]=="R001" and d["jain_friendly"])
    ordinary_dish = next(d for d in C.DISHES.values()
                         if d["rid"]=="R001" and not d["jain_friendly"])
    C.add_to_cart(u,jain_dish["id"],1)
    with pytest.raises(ValueError, match="BLOCKED_DIET"):
        C.add_to_cart(u,ordinary_dish["id"],1)

def test_allergen_plural_normalization_and_unknown_rejection():
    assert C.profile("veg",["peanuts","eggs"],"chennai",500)["allergens"] == [
        "egg","peanut"
    ]
    with pytest.raises(ValueError, match="invalid diet, city, allergen or budget"):
        C.profile("veg",["madeup"],"chennai",500)

def test_open_hours_support_overnight_and_is_open_flag():
    overnight = {"is_open":True,"open_hours":"18:00-02:00"}
    assert C.is_open(overnight,C.datetime(2026,1,1,23,tzinfo=C.timezone(C.timedelta(hours=5,minutes=30))))
    assert C.is_open(overnight,C.datetime(2026,1,1,1,tzinfo=C.timezone(C.timedelta(hours=5,minutes=30))))
    assert not C.is_open(overnight,C.datetime(2026,1,1,12,tzinfo=C.timezone(C.timedelta(hours=5,minutes=30))))
    assert not C.is_open({"is_open":False,"open_hours":"10:00-23:00"})

def test_eta_uses_prep_plus_travel():
    u = C.profile("veg",[],"chennai",500)
    r = C.RESTS["R006"]
    assert C.eta(u,r,15) == C.eta(u,r,10)+5

def test_menu_never_returns_description():
    u = C.auth("Bearer "+C.create_user("veg",[],"bengaluru",5000))
    menu = C.menu(u,"R001")
    assert menu
    assert all("description" not in dish for dish in menu)
