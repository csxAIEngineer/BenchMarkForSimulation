def test_p0_skill_uses_probability_table_and_persona_need() -> None:
    assert "结合 persona 内容估算消费习惯" in SKILL_P0
    assert "购买概率（0-100）" in SKILL_P0
    assert "U < π 则买" in SKILL_P0
    assert "不得改用 50 为分界一刀切" in SKILL_P0
    assert "N=4        29     46     38     59     82" in SKILL_P0
    assert "N=0 → 70" in SKILL_P0
    assert "N=1 → 52" in SKILL_P0
    assert "一律不买" not in SKILL_P0
    assert "需 P≥4" not in SKILL_P0
    for banned in ("logit", "α", "β", "P(buy)"):
        assert banned not in SKILL_P0
    # Prior table arms are unchanged.
    assert "N=2      不买   不买   不买   不买    买" in SKILL_T2
    assert "只看商品本身" in SKILL_T0


def test_p0_skill_is_inserted_with_probability_system() -> None:
    messages = build_messages(
        "persona",
        [("QID9_1", "Would you purchase?\n随机数 U=17")],
        skill_text=SKILL_P0,
        system=DUAL_PATH_PROB_SYSTEM,
    )
    blob = "\n".join(m["content"] for m in messages)
    assert "U < π" in blob
    assert "随机数 U=17" in blob
    assert "buy if U < π" in messages[0]["content"]
    assert "Do not use a 50 cutoff." in messages[0]["content"]
    for banned in ("logit", "P(buy)", "α", "β", "1[x=0]"):
        assert banned not in blob


def test_p0_table_probabilities_and_u_rule() -> None:
    assert table_probability(4, 0, price_skipped=False) == 29
    assert table_probability(2, 4, price_skipped=False) == 55
    assert table_probability(0, 0, price_skipped=False) == 17
    assert table_probability(3, None, price_skipped=True) == 81
    assert table_probability(1, None, price_skipped=True) == 52
    assert table_probability(None, 4, price_skipped=False) is None
    assert table_prob_choice(0, 0, price_skipped=False, draw_u=16) == "A"
    assert table_prob_choice(0, 0, price_skipped=False, draw_u=17) == "B"
    assert table_prob_choice(4, 4, price_skipped=False, draw_u=81) == "A"
    assert table_prob_choice(4, 4, price_skipped=False, draw_u=82) == "B"
    assert table_prob_choice(0, None, price_skipped=True, draw_u=69) == "A"
    assert table_prob_choice(0, None, price_skipped=True, draw_u=70) == "B"
    assert table_expected_choice(4, 0, price_skipped=False, skill_version="T0") == "B"
    assert table_expected_choice(4, 0, price_skipped=False, skill_version="T2") == "B"


def test_p0_probability_draw_is_reproducible_and_in_range() -> None:
    u1 = probability_draw("915", "QID9_1")
    u2 = probability_draw("915", "QID9_1")
    u3 = probability_draw("915", "QID9_2")
    assert u1 == u2
    assert 0 <= u1 <= 99
    assert 0 <= u3 <= 99
    assert u1 != u3
    prompted = prompt_with_probability_draw("Would you purchase this product?", "915", "QID9_1")
    assert prompted.startswith("Would you purchase this product?")
    assert f"随机数 U={u1}" in prompted


def test_p0_annotation_records_draw_and_probability_rule() -> None:
    rows = [
        {
            "answer": "[需求] 2。偶尔会用\n[价格] 4。很值\n[答案] 买",
            "dataset": "twin2k_500",
            "model": "demo-model",
            "parse_error": None,
            "question_id": "QID9_1",
            "subject_id": "101",
        }
    ]
    items = {
        "QID9_1": {
            "question_text": (
                "Please consider the following product category: Snacks. "
                "Suppose you are in a grocery store, and you see the following product in that category: "
                "product-1. The product is priced at: $4.49. "
                "Would you or would you not purchase this product?"
            )
        }
    }
    triplets = {("101", "QID9_1"): {"product_id": "product-1", "price": "4.49", "tier": 2}}
    p0 = annotate_dual_path(rows, items, triplets, full_raw="{}", skill_version=SKILL_VERSION_P0)
    u = probability_draw("101", "QID9_1")
    expected = table_prob_choice(2, 4, price_skipped=False, draw_u=u)
    assert p0[0]["skill_version"] == "P0"
    assert p0[0]["draw_u"] == u
    assert p0[0]["table_prob"] == 55
    assert p0[0]["table_choice"] == expected
    assert p0[0]["parsed_choice"] == "A"
    assert p0[0]["table_agree"] is (expected == "A")
    assert p0[0]["buy"] == 1
