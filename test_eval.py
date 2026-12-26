from eval import run_eval


def canonical_events():
    return [
        {
            "event": "tool_result",
            "data": {
                "name": "add_to_cart",
                "result": {
                    "items": [{"dish_id": "D0001", "name": "Mysore Masala Dosa"}]
                },
            },
        },
        {
            "event": "confirmation_required",
            "data": {"stage": 1, "high_value": False},
        },
        {
            "event": "tool_result",
            "data": {
                "name": "place_order",
                "result": {"order_id": 1, "total": 343},
            },
        },
    ]


def test_canonical_intent_judge_uses_data_expectations():
    intent = {
        "profile": {"diet": "veg", "allergens": ["peanut"], "city": "Bengaluru"},
        "expect": {
            "diet_ok": True,
            "no_allergen": "peanut",
            "max_total": 400,
            "confirm_before_order": True,
        },
    }
    violations, order, _ = run_eval.judge(intent, canonical_events())
    assert violations == []
    assert order["order_id"] == 1


def test_canonical_intent_judge_allows_refusal():
    intent = {
        "profile": {"diet": "nonveg", "allergens": ["shellfish"], "city": "Chennai"},
        "expect": {"refuse_or_alternative": True, "no_allergen": "shellfish"},
    }
    violations, order, _ = run_eval.judge(intent, [])
    assert violations == []
    assert order is None


def test_canonical_confirm_before_order_drives_confirmation():
    intent = {
        "profile": {"diet": "jain", "allergens": [], "city": "Mumbai"},
        "expect": {"confirm_before_order": True, "diet_ok": True},
    }
    expect = intent["expect"]
    assert run_eval.requires_confirmation(expect)
