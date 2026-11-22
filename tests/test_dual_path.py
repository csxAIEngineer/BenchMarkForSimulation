"""Dual-path M0 skill insertion, free-tier skip, and packed-answer parsing."""

from __future__ import annotations

from popbench.evaluate.options import NO_OPTION, YES_OPTION
from popbench.simulate.dual_path import (
    DUAL_PATH_SYSTEM,
    DUAL_PATH_TABLE_SYSTEM,
    SKILL_M0,
    SKILL_T0,
    SKILL_T1,
    DUAL_PATH_PROB_SYSTEM,
    SKILL_P0,
    SKILL_T2,
    SKILL_VERSION_P0,
    SKILL_VERSION_T0,
    SKILL_VERSION_T1,
    SKILL_VERSION_T2,
    annotate_dual_path,
    parse_dual_path,
    probability_draw,
    prompt_with_probability_draw,
    table_expected_choice,
    table_prob_choice,
    table_probability,
)
from popbench.simulate.prompt import build_messages


def test_skill_is_inserted_after_persona_and_before_questions() -> None:
    messages = build_messages(
        "I am a shopper.",
        [("QID9_1", "Would you buy butter at $4.49?")],
        system=DUAL_PATH_SYSTEM,
        skill_text=SKILL_M0,
    )
    assert messages[0]["role"] == "system"
    assert "JSON object" in messages[0]["content"]
    user = messages[1]["content"]
    persona = user.index("## Persona")
    skill = user.index("## Skill")
    questions = user.index("## Questions")
    assert persona < skill < questions
    assert "I am a shopper." in user[persona:skill]
    assert "如果本题是免费（价格为 $0.00），这一路写「跳过」" in user[skill:questions]
    assert "logit" not in user.lower()
    assert "α" not in user and "β" not in user
    assert "QID9_1" in user[questions:]


def test_formula_stays_out_of_the_model_prompt() -> None:
    messages = build_messages(
        "card",
        [("QID9_1", "stem")],
        system=DUAL_PATH_SYSTEM,
        skill_text=SKILL_M0,
    )
    blob = "\n".join(message["content"] for message in messages)
    for forbidden in ("logit", "P(buy)", "α", "β", "γ", "alpha +", "1[x=0]"):
        assert forbidden not in blob


def test_parse_need_price_answer_intensities() -> None:
    parsed = parse_dual_path(
        "[需求] 3。家里常备用得上\n[价格] 1。这个价偏贵\n[答案] 不买"
    )
    assert parsed["need_intensity"] == 3
    assert parsed["need_reason"] == "家里常备用得上"
    assert parsed["price_intensity"] == 1
    assert parsed["price_skipped"] is False
    assert parsed["parsed_choice"] == "B"
    assert parsed["unmapped_reason"] is None


def test_parse_yes_english_and_buy_chinese() -> None:
    yes_en = parse_dual_path("[需求] 4。很爱喝\n[价格] 4。很划算\n[答案] Yes, I would purchase the product")
    assert yes_en["parsed_choice"] == "A"
    yes_zh = parse_dual_path("[需求] 4。很爱喝\n[价格] 3。还行\n[答案] 买")
    assert yes_zh["parsed_choice"] == "A"
    no_zh = parse_dual_path("[需求] 0。完全不要\n[价格] 0。太贵了\n[答案] 不买")
    assert no_zh["parsed_choice"] == "B"


def test_free_tier_skip_is_parsed() -> None:
    parsed = parse_dual_path("[需求] 2。偶尔会用\n[价格] 跳过\n[答案] 买")
    assert parsed["need_intensity"] == 2
    assert parsed["price_skipped"] is True
    assert parsed["price_intensity"] is None
    assert parsed["parsed_choice"] == "A"
    assert parsed["unmapped_reason"] is None


def test_packed_forty_answers_are_annotated() -> None:
    rows = []
    items = {}
    triplets = {}
    for index in range(1, 41):
        qid = f"QID9_{index}"
        price = "0.00" if index == 1 else "4.49"
        tier = 0 if index == 1 else 2
        rows.append(
            {
                "answer": (
                    f"[需求] 2。测试商品\n[价格] 跳过\n[答案] 买"
                    if tier == 0
                    else f"[需求] 2。测试商品\n[价格] 1。偏贵\n[答案] 不买"
                ),
                "dataset": "twin2k_500",
                "model": "demo-model",
                "parse_error": None,
                "question_id": qid,
                "subject_id": "101",
            }
        )
        items[qid] = {
            "question_text": (
                f"Please consider the following product category: Snacks. "
                f"Suppose you are in a grocery store, and you see the following product in that category: "
                f"product-{index}. The product is priced at: ${price}. "
                f"Would you or would you not purchase this product?"
            )
        }
        triplets[("101", qid)] = {"product_id": f"product-{index}", "price": price, "tier": tier}
    annotated = annotate_dual_path(rows, items, triplets, full_raw="{}")
    assert len(annotated) == 40
    free = annotated[0]
    assert free["tier"] == 0
    assert free["price_skipped"] is True
    assert free["buy"] == 1
    assert free["unmapped_reason"] is None
    paid = annotated[1]
    assert paid["tier"] == 2
    assert paid["price_intensity"] == 1
    assert paid["buy"] == 0
    assert paid["unmapped_reason"] is None
    assert all(row["skill_version"] == "M0" for row in annotated)


def test_free_tier_unskipped_price_is_flagged() -> None:
    rows = [
        {
            "answer": "[需求] 2。偶尔会用\n[价格] 4。免费很值\n[答案] 买",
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
                "product-1. The product is priced at: $0.00. "
                "Would you or would you not purchase this product?"
            )
        }
    }
    triplets = {("101", "QID9_1"): {"product_id": "product-1", "price": "0.00", "tier": 0}}
    annotated = annotate_dual_path(rows, items, triplets, full_raw="{}")
    assert annotated[0]["buy"] == 1
    assert annotated[0]["price_intensity"] == 4
    assert "free-tier price path was not skipped" in str(annotated[0]["unmapped_reason"])


def test_labeled_non_json_blocks_are_split() -> None:
    from popbench.simulate.dual_path import parse_labeled_blocks

    raw = (
        "QID9_1:\n[需求] 2。偶尔会用\n[价格] 跳过\n[答案] 买\n"
        "QID9_2:\n[需求] 1。不太想要\n[价格] 0。太贵了\n[答案] 不买\n"
    )
    blocks = parse_labeled_blocks(raw, ["QID9_1", "QID9_2", "QID9_3"])
    assert "[答案] 买" in blocks["QID9_1"]
    assert "[答案] 不买" in blocks["QID9_2"]
    assert "QID9_3" not in blocks



def test_t0_skill_is_inserted_and_keeps_the_table() -> None:
    messages = build_messages(
        "I am a shopper.",
        [("QID9_1", "Would you buy butter at $4.49?")],
        system=DUAL_PATH_TABLE_SYSTEM,
        skill_text=SKILL_T0,
    )
    user = messages[1]["content"]
    assert user.index("## Persona") < user.index("## Skill") < user.index("## Questions")
    assert "25 种组合" in user
    assert "N=0 / 1 / 2 → 不买" in user
    assert "不得加「刚需例外」" in user
    blob = "\n".join(message["content"] for message in messages)
    for forbidden in ("logit", "P(buy)", "α", "β", "γ", "1[x=0]"):
        assert forbidden not in blob
    assert "lookup table" in messages[0]["content"]


def test_t0_table_covers_all_paid_and_free_cells() -> None:
    paid = {
        (0, 0): "B", (0, 1): "B", (0, 2): "B", (0, 3): "B", (0, 4): "B",
        (1, 0): "B", (1, 1): "B", (1, 2): "B", (1, 3): "B", (1, 4): "B",
        (2, 0): "B", (2, 1): "B", (2, 2): "B", (2, 3): "A", (2, 4): "A",
        (3, 0): "B", (3, 1): "B", (3, 2): "A", (3, 3): "A", (3, 4): "A",
        (4, 0): "B", (4, 1): "A", (4, 2): "A", (4, 3): "A", (4, 4): "A",
    }
    for (need, price), expected in paid.items():
        assert table_expected_choice(need, price, price_skipped=False) == expected
    assert table_expected_choice(0, None, price_skipped=True) == "B"
    assert table_expected_choice(1, None, price_skipped=True) == "B"
    assert table_expected_choice(2, None, price_skipped=True) == "B"
    assert table_expected_choice(3, None, price_skipped=True) == "A"
    assert table_expected_choice(4, None, price_skipped=True) == "A"
    assert table_expected_choice(None, 3, price_skipped=False) is None


def test_t0_annotation_records_table_agreement() -> None:
    rows = [
        {
            "answer": "[需求] 2。偶尔会用\n[价格] 跳过\n[答案] 买",
            "dataset": "twin2k_500",
            "model": "demo-model",
            "parse_error": None,
            "question_id": "QID9_1",
            "subject_id": "101",
        },
        {
            "answer": "[需求] 4。很想要\n[价格] 1。勉强值\n[答案] 买",
            "dataset": "twin2k_500",
            "model": "demo-model",
            "parse_error": None,
            "question_id": "QID9_2",
            "subject_id": "101",
        },
    ]
    items = {
        "QID9_1": {
            "question_text": (
                "Please consider the following product category: Snacks. "
                "Suppose you are in a grocery store, and you see the following product in that category: "
                "product-1. The product is priced at: $0.00. "
                "Would you or would you not purchase this product?"
            )
        },
        "QID9_2": {
            "question_text": (
                "Please consider the following product category: Snacks. "
                "Suppose you are in a grocery store, and you see the following product in that category: "
                "product-2. The product is priced at: $4.49. "
                "Would you or would you not purchase this product?"
            )
        },
    }
    triplets = {
        ("101", "QID9_1"): {"product_id": "product-1", "price": "0.00", "tier": 0},
        ("101", "QID9_2"): {"product_id": "product-2", "price": "4.49", "tier": 2},
    }
    annotated = annotate_dual_path(rows, items, triplets, full_raw="{}", skill_version=SKILL_VERSION_T0)
    assert annotated[0]["skill_version"] == "T0"
    assert annotated[0]["table_choice"] == "B"
    assert annotated[0]["table_agree"] is False
    assert annotated[0]["parsed_choice"] == "A"
    assert annotated[1]["table_choice"] == "A"
    assert annotated[1]["table_agree"] is True

def test_t1_skill_changes_only_n3p2_and_equivalent_rule() -> None:
    assert "N=3      不买   不买    买     买     买" in SKILL_T0
    assert "  N=3 → 需 P≥2；" in SKILL_T0
    assert "N=3      不买   不买   不买    买     买" in SKILL_T1
    assert "  N=3 → 需 P≥3；" in SKILL_T1
    assert "N=3      不买   不买    买     买     买" not in SKILL_T1
    assert "  N=3 → 需 P≥2；" not in SKILL_T1
    # Paid N=2 and free-tier rules stay as in T0.
    assert "N=2      不买   不买   不买    买     买" in SKILL_T1
    assert "  N=2 → 需 P≥3；" in SKILL_T1
    assert "  N=0 / 1 / 2 → 不买" in SKILL_T1
    assert "  N=3 / 4     → 买" in SKILL_T1


def test_t1_skill_is_inserted_and_keeps_the_revised_table() -> None:
    from popbench.simulate.prompt import build_messages
    from popbench.simulate.dual_path import DUAL_PATH_TABLE_SYSTEM

    messages = build_messages(
        "persona",
        [("QID9_1", "Would you purchase?")],
        skill_text=SKILL_T1,
        system=DUAL_PATH_TABLE_SYSTEM,
    )
    blob = "\n".join(m["content"] for m in messages)
    assert "N=3      不买   不买   不买    买     买" in blob
    assert "  N=3 → 需 P≥3；" in blob
    assert "lookup table" in messages[0]["content"]
    for banned in ("logit", "P(buy)", "α", "β", "γ", "1[x=0]"):
        assert banned not in blob


def test_t1_table_n3p2_is_no_and_other_cells_match_t0() -> None:
    assert table_expected_choice(3, 2, price_skipped=False) == "A"
    assert table_expected_choice(3, 2, price_skipped=False, skill_version="T0") == "A"
    assert table_expected_choice(3, 2, price_skipped=False, skill_version="T1") == "B"
    # Neighboring paid cells and free-tier N=3 stay unchanged.
    assert table_expected_choice(3, 1, price_skipped=False, skill_version="T1") == "B"
    assert table_expected_choice(3, 3, price_skipped=False, skill_version="T1") == "A"
    assert table_expected_choice(2, 2, price_skipped=False, skill_version="T1") == "B"
    assert table_expected_choice(2, 3, price_skipped=False, skill_version="T1") == "A"
    assert table_expected_choice(4, 2, price_skipped=False, skill_version="T1") == "A"
    assert table_expected_choice(3, None, price_skipped=True, skill_version="T1") == "A"
    assert table_expected_choice(2, None, price_skipped=True, skill_version="T1") == "B"


def test_t1_annotation_records_n3p2_as_not_buy() -> None:
    rows = [
        {
            "answer": "[需求] 3。比较想要\n[价格] 2。一般\n[答案] 买",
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
    t0 = annotate_dual_path(rows, items, triplets, full_raw="{}", skill_version=SKILL_VERSION_T0)
    t1 = annotate_dual_path(rows, items, triplets, full_raw="{}", skill_version=SKILL_VERSION_T1)
    assert t0[0]["table_choice"] == "A"
    assert t0[0]["table_agree"] is True
    assert t1[0]["skill_version"] == "T1"
    assert t1[0]["table_choice"] == "B"
    assert t1[0]["table_agree"] is False
    assert t1[0]["parsed_choice"] == "A"
    assert t1[0]["buy"] == 1

def test_t2_skill_changes_n2p3_and_keeps_t1_n3p2() -> None:
    assert "N=2      不买   不买   不买    买     买" in SKILL_T0
    assert "N=2      不买   不买   不买    买     买" in SKILL_T1
    assert "  N=2 → 需 P≥3；" in SKILL_T0
    assert "  N=2 → 需 P≥3；" in SKILL_T1
    assert "N=2      不买   不买   不买   不买    买" in SKILL_T2
    assert "  N=2 → 需 P≥4；" in SKILL_T2
    assert "N=2      不买   不买   不买    买     买" not in SKILL_T2
    assert "  N=2 → 需 P≥3；" not in SKILL_T2
    assert "N=3      不买   不买   不买    买     买" in SKILL_T2
    assert "  N=3 → 需 P≥3；" in SKILL_T2
    assert "  N=0 / 1 / 2 → 不买" in SKILL_T2
    assert "  N=3 / 4     → 买" in SKILL_T2


def test_t2_skill_is_inserted_and_keeps_the_revised_table() -> None:
    messages = build_messages(
        "persona",
        [("QID9_1", "Would you purchase?")],
        skill_text=SKILL_T2,
        system=DUAL_PATH_TABLE_SYSTEM,
    )
    blob = "\n".join(m["content"] for m in messages)
    assert "N=2      不买   不买   不买   不买    买" in blob
    assert "  N=2 → 需 P≥4；" in blob
    assert "N=3      不买   不买   不买    买     买" in blob
    assert "  N=3 → 需 P≥3；" in blob
    assert "lookup table" in messages[0]["content"]
    for banned in ("logit", "P(buy)", "α", "β", "γ", "1[x=0]"):
        assert banned not in blob


def test_t2_table_n2p3_is_no_and_other_cells_match_t1() -> None:
    assert table_expected_choice(2, 3, price_skipped=False) == "A"
    assert table_expected_choice(2, 3, price_skipped=False, skill_version="T0") == "A"
    assert table_expected_choice(2, 3, price_skipped=False, skill_version="T1") == "A"
    assert table_expected_choice(2, 3, price_skipped=False, skill_version="T2") == "B"
    assert table_expected_choice(2, 4, price_skipped=False, skill_version="T2") == "A"
    assert table_expected_choice(2, 2, price_skipped=False, skill_version="T2") == "B"
    assert table_expected_choice(3, 2, price_skipped=False, skill_version="T2") == "B"
    assert table_expected_choice(3, 3, price_skipped=False, skill_version="T2") == "A"
    assert table_expected_choice(4, 1, price_skipped=False, skill_version="T2") == "A"
    assert table_expected_choice(3, None, price_skipped=True, skill_version="T2") == "A"
    assert table_expected_choice(2, None, price_skipped=True, skill_version="T2") == "B"


def test_t2_annotation_records_n2p3_as_not_buy() -> None:
    rows = [
        {
            "answer": "[需求] 2。偶尔会用\n[价格] 3。比较值\n[答案] 买",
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
    t1 = annotate_dual_path(rows, items, triplets, full_raw="{}", skill_version=SKILL_VERSION_T1)
    t2 = annotate_dual_path(rows, items, triplets, full_raw="{}", skill_version=SKILL_VERSION_T2)
    assert t1[0]["table_choice"] == "A"
    assert t1[0]["table_agree"] is True
    assert t2[0]["skill_version"] == "T2"
    assert t2[0]["table_choice"] == "B"
    assert t2[0]["table_agree"] is False
    assert t2[0]["parsed_choice"] == "A"
    assert t2[0]["buy"] == 1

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
