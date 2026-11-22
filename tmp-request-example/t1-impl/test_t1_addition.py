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
