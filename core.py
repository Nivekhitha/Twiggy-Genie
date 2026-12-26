import hashlib, hmac, json, math, os, secrets, sqlite3, time
from datetime import datetime, timezone, timedelta
from pathlib import Path

CITIES = {"bengaluru":(12.97,77.59),"chennai":(13.08,80.27),"delhi":(28.61,77.21),
          "hyderabad":(17.39,78.49),"mumbai":(19.08,72.88),"pune":(18.52,73.86)}
DIETS = {"jain":{"jain"},"veg":{"jain","veg"},"eggetarian":{"jain","veg","egg"},
         "nonveg":{"jain","veg","egg","nonveg"}}
ALLERGENS = {"peanut","tree_nut","dairy","gluten","soy","egg","fish","shellfish","sesame"}
ALIAS = {"peanuts":["peanut"],"nuts":["peanut","tree_nut"],"tree nuts":["tree_nut"],
         "tree_nuts":["tree_nut"],"milk":["dairy"],"lactose":["dairy"],
         "wheat":["gluten"],"eggs":["egg"]}

def load_catalogue():
    data_dir = Path(__file__).with_name("data")
    restaurant_rows = json.loads((data_dir/"restaurants.json").read_text(encoding="utf-8"))
    dish_rows = json.loads((data_dir/"dishes.json").read_text(encoding="utf-8"))
    rests = {}
    dishes = {}
    dish_preps = {}
    for row in restaurant_rows:
        rest = dict(
            id=row["id"], name=row["name"], city=row["city"].strip().lower(),
            cuisine=row["cuisine"].strip().lower(), lat=row["lat"], lon=row["lng"],
            rating=row["rating"], open_hours=row["open_hours"],
            is_open=row["is_open"], price_band=row["price_band"],
        )
        rests[rest["id"]] = rest
    for row in dish_rows:
        diet = "jain" if row["jain_friendly"] else row["veg_type"]
        dish = dict(
            id=row["id"], rid=row["restaurant_id"], name=row["name"], diet=diet,
            jain_friendly=row["jain_friendly"], veg_type=row["veg_type"],
            allergens=normalize_allergens(row["allergens"]),
            price=row["price"], prep_minutes=row["prep_minutes"],
            spicy=row["spice_level"] >= 4, rating=row["rating"],
        )
        dishes[dish["id"]] = dish
        dish_preps.setdefault(dish["rid"], []).append(dish["prep_minutes"])
    for rid, preps in dish_preps.items():
        rests[rid]["prep_minutes"] = min(preps)
    return rests, dishes

def normalize_allergens(allergens):
    normalized = set()
    for allergen in allergens:
        if not isinstance(allergen,str):
            raise ValueError("invalid allergen")
        allergen = allergen.strip().lower()
        normalized.update(ALIAS.get(allergen,[allergen]))
    if normalized-ALLERGENS:
        raise ValueError("invalid diet, city, allergen or budget")
    return sorted(normalized)

RESTS, DISHES = load_catalogue()
db = sqlite3.connect(os.getenv("DB_PATH","twiggy.db"), check_same_thread=False)
db.executescript("""
create table if not exists users(id integer primary key, token text unique, profile text,
    email text, password_hash text);
create table if not exists carts(uid integer primary key, items text);
create table if not exists confirms(id text primary key, uid int, snap text, expires real, order_id int);
create table if not exists orders(id integer primary key, uid int, items text, total int,
 rid int, created real, cancelled int default 0);
""")
for column, definition in (("email","text"),("password_hash","text")):
    if column not in {row[1] for row in db.execute("pragma table_info(users)")}:
        db.execute(f"alter table users add column {column} {definition}")
db.execute("create unique index if not exists users_email_unique on users(email) where email is not null")
h = lambda s: hashlib.sha256(s.encode()).hexdigest()

def profile(diet, allergens, city, budget, address=None):
    city = city.strip().lower(); city = {"bangalore":"bengaluru","new delhi":"delhi"}.get(city,city)
    al = normalize_allergens(allergens)
    if diet not in DIETS or city not in CITIES or int(budget)<=0:
        raise ValueError("invalid diet, city, allergen or budget")
    result = dict(diet=diet,allergens=al,city=city,budget=int(budget))
    if address is not None:
        address = address.strip()
        if not address or len(address)>300:
            raise ValueError("invalid address")
        result["address"] = address
    return result

def create_user(diet, allergens, city, budget, address=None):
    p = profile(diet,allergens,city,budget,address)
    tok = secrets.token_urlsafe(32)
    with db: db.execute("insert into users(token,profile) values(?,?)",(h(tok),json.dumps(p)))
    return tok

def password_hash(password):
    if not isinstance(password,str) or len(password)<8:
        raise ValueError("invalid password")
    salt = secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256",password.encode(),salt,200_000)
    return salt.hex()+"$"+digest.hex()

def password_matches(password, stored):
    if not isinstance(password,str) or not stored:
        return False
    try:
        salt_hex,digest_hex = stored.split("$",1)
        salt = bytes.fromhex(salt_hex)
        expected = bytes.fromhex(digest_hex)
    except (ValueError,TypeError):
        return False
    actual = hashlib.pbkdf2_hmac("sha256",password.encode(),salt,200_000)
    return hmac.compare_digest(actual,expected)

def normalize_email(email):
    if not isinstance(email,str):
        raise ValueError("invalid email")
    email = email.strip().lower()
    if not email or "@" not in email or len(email)>254:
        raise ValueError("invalid email")
    return email

def signup(
    email,
    password,
    diet="veg",
    allergens=None,
    city="chennai",
    budget=5000,
    address=None,
):
    email = normalize_email(email)
    p = profile(diet,allergens or [],city,budget,address)
    hashed = password_hash(password)
    tok = secrets.token_urlsafe(32)
    try:
        with db: db.execute(
            "insert into users(token,profile,email,password_hash) values(?,?,?,?)",
            (h(tok),json.dumps(p),email,hashed))
    except sqlite3.IntegrityError as e:
        raise ValueError("EMAIL_TAKEN") from e
    return tok

def login(email, password):
    try:
        email = normalize_email(email)
    except ValueError:
        raise ValueError("INVALID_CREDENTIALS")
    row = db.execute("select id,password_hash from users where email=?",(email,)).fetchone()
    if not row or not password_matches(password,row[1]):
        raise ValueError("INVALID_CREDENTIALS")
    tok = secrets.token_urlsafe(32)
    with db: db.execute("update users set token=? where id=?",(h(tok),row[0]))
    return tok

def update_profile(header, diet, allergens, city, budget, address):
    u = auth(header)
    p = profile(diet,allergens,city,budget,address)
    with db: db.execute("update users set profile=? where id=?",(json.dumps(p),u["id"]))
    return p

def auth(header):
    scheme,_,tok = (header or "").partition(" ")
    row = db.execute("select id,profile from users where token=?",(h(tok),)).fetchone()
    if scheme.lower()!="bearer" or not row: raise ValueError("UNAUTHORIZED")
    return dict(id=row[0], **json.loads(row[1]))

def violation(u, d):
    try:
        allergens = normalize_allergens(d["allergens"])
    except ValueError:
        return "UNKNOWN_ALLERGEN"
    if set(allergens)-ALLERGENS: return "UNKNOWN_ALLERGEN"
    if d["diet"] not in DIETS[u["diet"]]: return "DIET"
    if set(allergens) & set(u["allergens"]): return "ALLERGEN"

def require_address(u):
    if not u.get("address"):
        raise ValueError("PROFILE_REQUIRED")

def is_open(r, now=None):
    if not r["is_open"]:
        return False
    now = now or datetime.now(timezone(timedelta(hours=5,minutes=30)))
    minute = now.hour*60+now.minute
    start_text, end_text = r["open_hours"].split("-",1)
    start = int(start_text[:2])*60+int(start_text[3:])
    end = int(end_text[:2])*60+int(end_text[3:])
    if start <= end:
        return start <= minute < end
    return minute >= start or minute < end

def eta(u, r, prep_minutes=None):
    (a,b),(c,d) = [map(math.radians,p) for p in (CITIES[u["city"]],(r["lat"],r["lon"]))]
    x = math.sin((c-a)/2)**2 + math.cos(a)*math.cos(c)*math.sin((d-b)/2)**2
    prep = r["prep_minutes"] if prep_minutes is None else prep_minutes
    return prep + math.ceil(12742*math.asin(math.sqrt(x))*3)

def rest(u, rid):
    r = RESTS.get(rid)
    if not r or r["city"]!=u["city"]: raise ValueError("restaurant not available in your city")
    return r

def menu(u, rid, max_price=None, spicy=None):
    rest(u, rid)
    return [dict(id=d["id"],name=d["name"],price=d["price"],spicy=d["spicy"],
                 allergens=d["allergens"])
            for d in DISHES.values() if d["rid"]==rid and not violation(u,d)
            and (max_price is None or d["price"]<=max_price)
            and (spicy is None or d["spicy"]==spicy)]

def search(u, cuisine=None, max_price=None, min_rating=0, max_eta=None, spicy=None):
    out = [dict(id=r["id"],name=r["name"],cuisine=r["cuisine"],rating=r["rating"],eta_min=eta(u,r))
        for r in RESTS.values() if r["city"]==u["city"] and is_open(r) and r["rating"]>=min_rating
        and (not cuisine or r["cuisine"]==cuisine.lower())
        and (max_eta is None or eta(u,r)<=max_eta) and menu(u,r["id"],max_price,spicy)]
    return sorted(out, key=lambda x:(-x["rating"],x["eta_min"]))[:10]

def view_cart(u):
    row = db.execute("select items from carts where uid=?",(u["id"],)).fetchone()
    items = json.loads(row[0]) if row else {}
    lines = [dict(dish_id=k,name=DISHES[k]["name"],qty=q,
                  amount=q*DISHES[k]["price"]) for k,q in items.items()]
    return dict(items=lines, total=sum(x["amount"] for x in lines))

def add_to_cart(u, dish_id, qty, replace=False):
    """qty is the new quantity (0 removes), so retries are safe."""
    d = DISHES.get(dish_id)
    if not d or not 0<=qty<=50: raise ValueError("unknown dish or bad quantity")
    require_address(u)
    rest(u, d["rid"])
    if violation(u,d): raise ValueError(f"BLOCKED_{violation(u,d)}")
    items = {str(x["dish_id"]):x["qty"] for x in view_cart(u)["items"]}
    if qty and any(DISHES[k]["rid"]!=d["rid"] for k in items):
        if not replace: raise ValueError("cart has another restaurant; set replace=true")
        items = {}
    items[str(dish_id)] = qty
    items = {k:v for k,v in items.items() if v}
    with db: db.execute("replace into carts values(?,?)",(u["id"],json.dumps(items)))
    return view_cart(u)

def check(u, cart):
    require_address(u)
    if not cart["items"]: raise ValueError("cart is empty")
    for x in cart["items"]:
        d = DISHES[x["dish_id"]]
        if violation(u,d): raise ValueError(f"BLOCKED_{violation(u,d)}")
        if not is_open(rest(u,d["rid"])): raise ValueError("RESTAURANT_CLOSED")
    return DISHES[cart["items"][0]["dish_id"]]["rid"]

def high_value(u, total):
    recent = db.execute("select coalesce(sum(total),0) from orders where uid=? and cancelled=0 "
                        "and created>?",(u["id"],time.time()-600)).fetchone()[0]
    return total+recent > 2000

def preview(u, max_total=None):
    cart = view_cart(u); rid = check(u, cart)
    limit = u["budget"] if max_total is None else max_total
    if cart["total"]>limit: raise ValueError(f"OVER_BUDGET: {cart['total']} > {limit}")
    cid = secrets.token_urlsafe(24)
    with db: db.execute("insert into confirms values(?,?,?,?,null)",
        (cid,u["id"],json.dumps(cart,sort_keys=True),time.time()+300))
    prep = DISHES[cart["items"][0]["dish_id"]]["prep_minutes"]
    return dict(confirmation_id=cid, **cart, eta_min=eta(u,RESTS[rid],prep),
                high_value=high_value(u,cart["total"]))

def place(u, confirmation_id, high_value_total=None):
    row = db.execute("select snap,expires,order_id from confirms where id=? and uid=?",
                     (confirmation_id,u["id"])).fetchone()
    if not row: raise ValueError("INVALID_CONFIRMATION")
    snap, expires, oid = row
    if oid: return track(u, oid)            # idempotent replay
    if time.time()>expires: raise ValueError("EXPIRED_CONFIRMATION")
    cart = view_cart(u)
    if json.dumps(cart,sort_keys=True)!=snap: raise ValueError("CART_CHANGED: preview again")
    rid = check(u, cart)
    if high_value(u,cart["total"]) and high_value_total!=cart["total"]:
        raise ValueError("HIGH_VALUE: ask the user again, then pass high_value_total")
    with db:
        oid = db.execute("insert into orders(uid,items,total,rid,created) values(?,?,?,?,?)",
            (u["id"],json.dumps(cart["items"]),cart["total"],rid,time.time())).lastrowid
        db.execute("update confirms set order_id=? where id=?",(oid,confirmation_id))
        db.execute("delete from carts where uid=?",(u["id"],))
    return track(u, oid)

STAGES = ["PLACED","ACCEPTED","PREPARING","OUT_FOR_DELIVERY","DELIVERED"]
def track(u, order_id):
    row = db.execute("select total,created,cancelled from orders where id=? and uid=?",
                     (order_id,u["id"])).fetchone()
    if not row: raise ValueError("order not found")
    step = int((time.time()-row[1]) // float(os.getenv("SIM_STAGE_SECONDS","30")))
    return dict(order_id=order_id, total=row[0],
                status="CANCELLED" if row[2] else STAGES[min(step,4)])

def cancel(u, order_id):
    if track(u,order_id)["status"] not in STAGES[:2]: raise ValueError("cannot cancel now")
    with db: db.execute("update orders set cancelled=1 where id=? and uid=?",(order_id,u["id"]))
    return track(u, order_id)
