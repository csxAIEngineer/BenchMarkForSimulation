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
