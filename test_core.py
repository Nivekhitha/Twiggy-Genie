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
