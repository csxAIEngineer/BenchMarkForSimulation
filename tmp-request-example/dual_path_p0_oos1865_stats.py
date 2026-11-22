#!/usr/bin/env python3
"""Official Twin2K dual-path P0-oos1865 and combined P0-oos1965 statistics.

Out-of-sample test of the frozen P0 π table (fit on the locked 93 only)
on the leftover 1865 held-out people, then combined with the already
finished official P0-oos100 into a complete 1965-person OOS result.

Reuses the official M0/T0/P0-oos100 estimators and official option-matched
six-metric functions. Does not rewrite simulation outputs, caches,
responses, official sample.json, official triplets, or prior report dirs.
Does not start any new simulation or refill the π table.
"""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd

WORKTREE = Path("/Users/shaneson/Github/BenchMarkForSimulation-dual-path")
sys.path.insert(0, str(WORKTREE / "src"))
sys.path.insert(0, str(WORKTREE / "tmp-request-example"))

from popbench.evaluate.options import NO_OPTION, YES_OPTION, match_option  # noqa: E402
from popbench.evaluate.person import score_pricing_persons  # noqa: E402
from popbench.evaluate.score import mean_tvd_by_item, score_dataset  # noqa: E402

from dual_path_m0_stats import (  # noqa: E402
    HUMAN,
    attach_triplets,
    get_pid,
    is_free,
    load_jsonl,
    ols_need_on_x,
)
from dual_path_p0_stats import (  # noqa: E402
    attach_human_tier,
    expected_pi_rate,
    file_sha256,
    load_human_for,
    mapped,
    need_counts,
    now_shanghai,
    pct,
    with_table_buy,
)
from dual_path_t0_stats import (  # noqa: E402
    agree_counts,
    arm_core,
    item_agreement,
    write_csv,
)

CST = ZoneInfo("Asia/Shanghai")
MODEL = "deepseek-flash"

FRONT_PATH = WORKTREE / "outputs/simulate/deepseek-flash__dual-path-P0-oos1865/twin2k_500/responses.jsonl"
FRONT_MANIFEST = WORKTREE / "outputs/simulate/deepseek-flash__dual-path-P0-oos1865/twin2k_500/manifest.json"
TAIL_PATH = WORKTREE / "outputs/simulate/deepseek-flash__dual-path-P0-oos1865-tail/twin2k_500/responses.jsonl"
TAIL_MANIFEST = WORKTREE / "outputs/simulate/deepseek-flash__dual-path-P0-oos1865-tail/twin2k_500/manifest.json"
OOS100_PATH = WORKTREE / "outputs/simulate/deepseek-flash__dual-path-P0-oos100/twin2k_500/responses.jsonl"
OOS100_MANIFEST = WORKTREE / "outputs/simulate/deepseek-flash__dual-path-P0-oos100/twin2k_500/manifest.json"
INSAMPLE_P0_PATH = WORKTREE / "outputs/simulate/deepseek-flash__dual-path-P0/twin2k_500/responses.jsonl"
OFFICIAL_TRIPLETS = WORKTREE / "outputs/evaluate/triplets.parquet"
OFFICIAL_SAMPLE = WORKTREE / "outputs/prepro/twin2k_500/sample.json"
OUTCOMES_PATH = WORKTREE / "data/prepro/outcomes/twin2k_500/outcomes.jsonl"

SAMPLE_1865 = WORKTREE / "tmp-request-example/p0-oos1865/sample_p0_oos1865.json"
TRIPLETS_1865 = WORKTREE / "tmp-request-example/p0-oos1865/triplets_p0_oos1865.parquet"
PROV_1865 = WORKTREE / "tmp-request-example/p0-oos1865/provenance.json"
SAMPLE_100 = WORKTREE / "tmp-request-example/p0-oos100/sample_p0_oos100.json"
TRIPLETS_100 = WORKTREE / "tmp-request-example/p0-oos100/triplets_p0_oos100.parquet"
PROV_100 = WORKTREE / "tmp-request-example/p0-oos100/provenance.json"
WAVE3_CSV = WORKTREE / "tmp-request-example/p0-oos1865-wave3/wave1_3_response.csv"
OOS100_SIX = WORKTREE / "tmp-request-example/dual-path-P0-oos100-reports/dual_path_p0_oos100_six_metrics.json"
OOS100_RESULTS = WORKTREE / "tmp-request-example/dual-path-P0-oos100-reports/dual_path_p0_oos100_results.json"

OUT_1865 = Path("/tmp/dual-path-P0-oos1865-reports")
COPY_1865 = WORKTREE / "tmp-request-example/dual-path-P0-oos1865-reports"
OUT_1965 = Path("/tmp/dual-path-P0-oos1965-reports")
COPY_1965 = WORKTREE / "tmp-request-example/dual-path-P0-oos1965-reports"
COMBINED_DIR = Path("/tmp/p0-oos1965")
COMBINED_COPY = WORKTREE / "tmp-request-example/p0-oos1965"

SCRIPT_PATH = WORKTREE / "tmp-request-example/dual_path_p0_oos1865_stats.py"

EXPECTED = {
    "oos100_responses": "4a3d273e2f9720af09423cf83b8c2a0215a738df8e22476267bd7aeceafb1709",
    "sample_1865": "27d1c32421082f23c69e7e1ee3facbaad6d3240bc081e1091ab264a863c9ec08",
    "sample_93": "abc05542a2672196a1f1a3e1d563404d08a92c96e87a7ca568a8bbb12689dbfd",
    "official_triplets": "a175daab268d7c442e55e97725aa794f1dd85e470325ea16f16e9aba559c0061",
    "insample_p0": "c66804173eb8e06094196c43cc13282f105cb7fd3be01a9776670eedb29b1a15",
    "triplets_100_file": "266048a1f02cbe5e6a2cf6a4dd698471ff1fd36119f38bd8367f8d35f636fd16",
    "triplets_1865_file": "18c3cc5b07e74befe9b0be4c0462749c4d77d95307f2680ae2901f2507310a0a",
    "triplets_1865_content": "9d69db24f0fa85ca3266a75d4fc459a42c537c7578d7fe2adc815dbe0a360c6b",
    "wave3_csv": "dce038b89db61e8e2cadbd3c1daa2624e12521970994cbf3d9faf6cd248725e7",
}

EXPECTED_FRONT10_1865 = ["1", "2", "3", "4", "5", "6", "7", "8", "9", "10"]
EXPECTED_LAST10_1865 = ["2046", "2047", "2048", "2049", "2050", "2051", "2053", "2056", "2057", "2058"]
EXPECTED_FRONT10_100 = ["1365", "238", "53", "1582", "582", "516", "472", "297", "1571", "217"]

# Previously delivered official P0-oos100 six metrics (wave4) and purchase-rate core.
# Used only as a self-check that this script reproduces the official protocol.
PUBLISHED_OOS100_SIX = {
    "matched_mean_tvd": 0.054000000000000006,
    "matched_mean_top1_acc": 0.925,
    "individual_accuracy_micro": 0.6125,
    "individual_accuracy_macro": 0.6125,
    "cross_person_pearson": 0.0808659367336052,
    "cross_person_spearman": 0.06925101503664893,
    "glass_delta": -0.22116616691395058,
    "sd_ratio": 0.47899834735589264,
    "n_complete_subjects": 100,
    "n_incomplete_subjects": 0,
    "n_scorable_pairs": 4000,
    "n_correct_pairs": 2450,
    "n_unmapped_model": 0,
}

PROTECTED_BEFORE: dict[str, dict[str, Any]] = {}


def snapshot(path: Path) -> dict[str, Any]:
    stat = path.stat()
    mtime = datetime.fromtimestamp(stat.st_mtime, CST)
    return {
        "path": str(path),
        "size": stat.st_size,
        "mtime_epoch": stat.st_mtime,
        "mtime_cst": mtime.strftime("%Y-%m-%d %H:%M:%S CST"),
        "sha256": file_sha256(path),
    }


def file_meta(path: Path) -> dict[str, Any]:
    info = snapshot(path)
    info["sha256"] = file_sha256(path)
    return info


def load_subject_ids(path: Path) -> list[str]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return [str(x) for x in payload["subject_ids"]]


def load_triplet_lookup(path: Path, provenance_path: Path | None = None) -> tuple[dict[tuple[str, str], dict[str, Any]], dict[str, Any]]:
    file_sha = file_sha256(path)
    frame = pd.read_parquet(path)
    lookup: dict[tuple[str, str], dict[str, Any]] = {}
    for rec in frame.itertuples(index=False):
        pid = str(rec.pid)
        key = (pid, str(rec.question_id))
        lookup[key] = {
            "pid": pid,
            "subject_id": pid,
            "question_id": str(rec.question_id),
            "product_id": str(rec.product_id),
            "price": str(rec.price),
            "tier": int(rec.tier),
        }
    content_sha = None
    if provenance_path and provenance_path.is_file():
        content_sha = json.loads(provenance_path.read_text(encoding="utf-8")).get("content_sha256")
    meta = {
        "path": str(path),
        "file_sha256": file_sha,
        "content_sha256": content_sha,
        "n_rows": int(len(frame)),
        "n_subjects": int(frame["pid"].nunique()),
        "n_products": int(frame["product_id"].nunique()),
        "n_free": int(((frame["tier"] == 0) & (frame["price"] == "0.00")).sum()),
    }
    return lookup, meta


def response_inventory(rows: list[dict[str, Any]]) -> dict[str, Any]:
    sids = [get_pid(row) for row in rows]
    unique = sorted(set(sids), key=lambda x: (len(x), x))
    counts: dict[str, int] = defaultdict(int)
    qids: dict[str, set[str]] = defaultdict(set)
    n_parse = 0
    n_buy = 0
    n_unmapped_buy = 0
    for row in rows:
        sid = get_pid(row)
        counts[sid] += 1
        qids[sid].add(str(row.get("question_id")))
        if row.get("parse_error") not in (None, "", False):
            n_parse += 1
        if row.get("buy") in (0, 1):
            n_buy += 1
        else:
            n_unmapped_buy += 1
    per_person = sorted(set(counts.values()))
    q_per_person = sorted({len(v) for v in qids.values()})
    return {
        "n_rows": len(rows),
        "n_subjects": len(unique),
        "unique_subject_ids_sorted_first10": unique[:10],
        "unique_subject_ids_sorted_last10": unique[-10:],
        "n_parse_error": n_parse,
        "n_buy_mapped": n_buy,
        "n_unmapped_buy": n_unmapped_buy,
        "parse_rate": (len(rows) - n_parse) / len(rows) if rows else None,
        "questions_per_person_values": per_person,
        "unique_question_ids_per_person_values": q_per_person,
        "all_40_questions": per_person == [40] and q_per_person == [40],
    }


def map_buy_answers(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    out: list[dict[str, Any]] = []
    n_unmapped = 0
    for row in rows:
        rec = dict(row)
        buy = rec.get("buy")
        if buy == 1:
            rec["answer"] = YES_OPTION
        elif buy == 0:
            rec["answer"] = NO_OPTION
        else:
            n_unmapped += 1
        out.append(rec)
    return out, n_unmapped


def load_outcomes(subjects: set[str] | None = None) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with OUTCOMES_PATH.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            rec = json.loads(line)
            sid = str(rec.get("subject_id") or rec.get("pid") or "")
            if subjects is not None and sid not in subjects:
                continue
            rows.append(rec)
    return rows


def load_wave3_outcomes(path: Path, subjects: set[str] | None = None) -> list[dict[str, Any]]:
    outcomes: list[dict[str, Any]] = []
    n_uncoded = 0
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for rec in reader:
            sid = str(rec["pid"])
            if subjects is not None and sid not in subjects:
                continue
            items = []
            for i in range(1, 41):
                qid = f"QID9_{i}"
                val = str(rec.get(qid) or "").strip()
                if val == "1":
                    answer = YES_OPTION
                elif val == "2":
                    answer = NO_OPTION
                else:
                    n_uncoded += 1
                    continue
                items.append({"question_id": qid, "answer": answer})
            outcomes.append({"subject_id": sid, "items": items, "source": "wave3"})
    if n_uncoded:
        # Keep the count on the function attribute for provenance.
        load_wave3_outcomes.n_uncoded = n_uncoded  # type: ignore[attr-defined]
    else:
        load_wave3_outcomes.n_uncoded = 0  # type: ignore[attr-defined]
    return outcomes


def load_human_from_outcomes(outcome_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for rec in outcome_rows:
        sid = str(rec.get("subject_id") or "")
        for item in rec.get("items") or []:
            answer = str(item.get("answer") or "")
            if answer == YES_OPTION:
                buy = 1
            elif answer == NO_OPTION:
                buy = 0
            else:
                continue
            rows.append(
                {
                    "subject_id": sid,
                    "pid": sid,
                    "question_id": str(item.get("question_id")),
                    "buy": buy,
                    "answer": answer,
                }
            )
    return rows


def matched_option_metrics(responses: list[dict[str, Any]], outcomes: list[dict[str, Any]]) -> dict[str, Any]:
    """Official option-matched TVD / Top-1, same pairing as arm_a_report._matched."""
    human: dict[tuple[str, str], str] = {}
    for row in outcomes:
        for item in row.get("items") or []:
            human[(str(row["subject_id"]), str(item["question_id"]))] = str(item.get("answer") or "").strip()
    options = [NO_OPTION, YES_OPTION]
    paired: dict[str, list[tuple[str, str]]] = defaultdict(list)
    n_missing_human = 0
    n_parse_skip = 0
    for row in responses:
        if row.get("parse_error"):
            n_parse_skip += 1
            continue
        key = (str(row["subject_id"]), str(row["question_id"]))
        if key not in human:
            n_missing_human += 1
            continue
        held = human[key]
        predicted = str(row.get("answer") or "").strip()
        paired[key[1]].append((match_option(held, options) or held, match_option(predicted, options) or predicted))
    result = mean_tvd_by_item(paired)
    result["n_missing_human"] = n_missing_human
    result["n_parse_error_skipped"] = n_parse_skip
    result["n_paired"] = sum(len(v) for v in paired.values())
    return result


def flatten_six(
    *,
    arm: str,
    sample: str,
    n_subjects: int,
    n_questions: int,
    human_wave: str,
    person: dict[str, Any],
    matched: dict[str, Any],
    raw_categorical: dict[str, Any] | None,
    mapped_from_buy: bool,
) -> dict[str, Any]:
    cov = person["coverage"]
    return {
        "arm": arm,
        "sample": sample,
        "in_sample": False,
        "human_wave": human_wave,
        "n_subjects": n_subjects,
        "n_questions": n_questions,
        "mapped_from_buy": mapped_from_buy,
        "matched_mean_tvd": matched["mean_tvd"],
        "matched_mean_top1_acc": matched["mean_top1_acc"],
        "n_items_tvd": matched["n_items_tvd"],
        "n_items_top1": matched["n_items_top1"],
        "raw_mean_tvd": None if raw_categorical is None else raw_categorical.get("mean_tvd"),
        "raw_mean_top1_acc": None if raw_categorical is None else raw_categorical.get("mean_top1_acc"),
        "individual_accuracy_micro": person["individual_accuracy_micro"]["value"],
        "individual_accuracy_macro": person["individual_accuracy_macro"]["value"],
        "cross_person_pearson": person["cross_person_pearson"]["value"],
        "cross_person_spearman": person["cross_person_spearman"]["value"],
        "glass_delta": person["glass_delta"]["value"],
        "sd_ratio": person["sd_ratio"]["value"],
        "n_complete_subjects": cov["n_complete_subjects"],
        "n_incomplete_subjects": cov["n_incomplete_subjects"],
        "n_scorable_pairs": cov["n_scorable_pairs"],
        "n_correct_pairs": cov["n_correct_pairs"],
        "n_unmapped_model": cov["n_unmapped_model"],
        "n_unmapped_human": cov["n_unmapped_human"],
        "n_parse_error_pairs": cov["n_parse_error_pairs"],
        "n_questions_in_support": cov["n_questions_in_support"],
        "n_missing_model": cov["n_missing_model"],
        "n_missing_human": cov["n_missing_human"],
        "n_duplicate_conflicts": cov["n_duplicate_conflicts"],
        "n_subjects_with_responses": cov["n_subjects_with_responses"],
    }


def official_six_metrics(
    rows: list[dict[str, Any]],
    outcomes: list[dict[str, Any]],
    *,
    arm: str,
    sample: str,
    human_wave: str,
) -> dict[str, Any]:
    mapped_rows, n_unmapped_before = map_buy_answers(rows)
    person = score_pricing_persons(mapped_rows, outcomes)
    if person is None:
        raise SystemExit(f"score_pricing_persons returned None for {arm} {human_wave}")
    matched = matched_option_metrics(mapped_rows, outcomes)
    raw_after = score_dataset("twin2k_500", mapped_rows, outcomes)
    flat = flatten_six(
        arm=arm,
        sample=sample,
        n_subjects=len({get_pid(r) for r in rows}),
        n_questions=len(rows),
        human_wave=human_wave,
        person=person,
        matched=matched,
        raw_categorical=raw_after.get("categorical") if isinstance(raw_after.get("categorical"), dict) else None,
        mapped_from_buy=True,
    )
    flat["n_unmapped_buy_before_mapping"] = n_unmapped_before
    flat["score_dataset_n_scored"] = raw_after.get("n_scored")
    flat["score_dataset_n_parse_errors"] = raw_after.get("n_parse_errors")
    return {"flat": flat, "person": person, "matched": matched}


def none_table_free_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for row in rows:
        try:
            free = is_free(row)
        except Exception:
            free = False
        if not free:
            continue
        if row.get("table_agree") not in (True, False) or row.get("table_choice") is None or row.get("table_prob") is None:
            out.append(
                {
                    "subject_id": get_pid(row),
                    "question_id": row.get("question_id"),
                    "tier": row.get("tier"),
                    "price": row.get("price"),
                    "buy": row.get("buy"),
                    "table_agree": row.get("table_agree"),
                    "table_choice": row.get("table_choice"),
                    "table_prob": row.get("table_prob"),
                    "price_skipped": row.get("price_skipped"),
                    "need_intensity": row.get("need_intensity"),
                    "price_intensity": row.get("price_intensity"),
                    "product_id": row.get("product_id"),
                }
            )
    return out


def disagreement_rows(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int, int]:
    disagree = []
    n_model_buy_table_no = 0
    n_model_no_table_buy = 0
    for row in rows:
        if row.get("table_agree") is False:
            model_buy = row.get("buy")
            table_choice = row.get("table_choice")
            if model_buy == 1 and table_choice == "B":
                n_model_buy_table_no += 1
            elif model_buy == 0 and table_choice == "A":
                n_model_no_table_buy += 1
            disagree.append(
                {
                    "subject_id": get_pid(row),
                    "question_id": row["question_id"],
                    "buy": row.get("buy"),
                    "parsed_choice": row.get("parsed_choice"),
                    "table_choice": row.get("table_choice"),
                    "table_prob": row.get("table_prob"),
                    "draw_u": row.get("draw_u"),
                    "need_intensity": row.get("need_intensity"),
                    "price_intensity": row.get("price_intensity"),
                    "price_skipped": row.get("price_skipped"),
                    "tier": row.get("tier"),
                    "price": row.get("price"),
                    "product_id": row.get("product_id"),
                }
            )
    return disagree, n_model_buy_table_no, n_model_no_table_buy


def compute_purchase_block(rows: list[dict[str, Any]], *, label: str, wave4_outcomes: list[dict[str, Any]], wave3_outcomes: list[dict[str, Any]] | None) -> dict[str, Any]:
    inv = response_inventory(rows)
    ok = mapped(rows)
    core = arm_core(ok)
    core["n_rows"] = len(rows)
    core["n_mapped"] = len(ok)
    core["n_unmapped"] = len(rows) - len(ok)
    core["parse_rate"] = len(ok) / len(rows) if rows else None

    table_ok = with_table_buy(rows)
    table_core = arm_core(table_ok)
    agree = agree_counts(rows)

    human_raw = load_human_from_outcomes(wave4_outcomes)
    human_rows = attach_human_tier(human_raw, rows)
    if len(human_rows) != len(rows):
        raise SystemExit(f"{label}: wave4 human join incomplete: {len(human_rows)} / {len(rows)}")
    human_core = arm_core(human_rows)
    human_join = {
        k: v
        for k, v in item_agreement(ok, human_rows).items()
        if k not in {"both_keys", "left_index", "right_index"}
    }

    wave3_human_core = None
    wave3_human_join = None
    if wave3_outcomes is not None:
        w3_raw = load_human_from_outcomes(wave3_outcomes)
        w3_rows = attach_human_tier(w3_raw, rows)
        wave3_human_core = arm_core(w3_rows) if w3_rows else None
        if ok and w3_rows:
            wave3_human_join = {
                k: v
                for k, v in item_agreement(ok, w3_rows).items()
                if k not in {"both_keys", "left_index", "right_index"}
            }

    need_fit = ols_need_on_x(ok, "tier") or {}
    need_tier = {
        "beta": need_fit.get("slope"),
        "se_beta": need_fit.get("cluster_robust_se"),
        "ols_se": need_fit.get("ols_se"),
        "intercept": need_fit.get("intercept"),
        "n": need_fit.get("n"),
        "n_people": need_fit.get("n_people"),
    }

    free_ok = [row for row in ok if is_free(row)]
    paid_ok = [row for row in ok if not is_free(row)]
    # expected_pi_rate drops rows with table_prob None
    mean_pi = {
        "all": expected_pi_rate(ok)["mean_pi"],
        "free": expected_pi_rate(free_ok)["mean_pi"],
        "paid": expected_pi_rate(paid_ok)["mean_pi"],
        "all_n": expected_pi_rate(ok)["n"],
        "free_n": expected_pi_rate(free_ok)["n"],
        "paid_n": expected_pi_rate(paid_ok)["n"],
    }

    disagree, n_buy_no, n_no_buy = disagreement_rows(rows)
    free_none = none_table_free_rows(rows)
    free_none_subjects = sorted({row["subject_id"] for row in free_none})

    six_wave4 = official_six_metrics(
        rows,
        wave4_outcomes,
        arm=label,
        sample=label,
        human_wave="wave4/outcomes.jsonl",
    )
    six_wave3 = None
    if wave3_outcomes is not None:
        six_wave3 = official_six_metrics(
            rows,
            wave3_outcomes,
            arm=label,
            sample=label,
            human_wave="wave3/wave1_3_response.csv",
        )

    return {
        "label": label,
        "inventory": inv,
        "oos_core": core,
        "oos_table_core": table_core,
        "oos_agree": agree,
        "human_core_wave4": human_core,
        "human_join_wave4": human_join,
        "human_core_wave3": wave3_human_core,
        "human_join_wave3": wave3_human_join,
        "mean_pi": mean_pi,
        "need_dist": need_counts(rows),
        "need_tier": need_tier,
        "disagree": disagree,
        "disagree_model_buy_table_no": n_buy_no,
        "disagree_model_no_table_buy": n_no_buy,
        "n_disagreements": len(disagree),
        "free_tier_none_table": free_none,
        "n_free_tier_none_table": len(free_none),
        "free_tier_none_table_subjects": free_none_subjects,
        "six_wave4": six_wave4,
        "six_wave3": six_wave3,
        "human_reference_fixed": HUMAN,
    }


def assert_close(name: str, got: Any, expected: Any, *, rel: float = 0, abs_tol: float = 0) -> None:
    if got == expected:
        return
    if isinstance(got, (int, float)) and isinstance(expected, (int, float)) and (rel or abs_tol):
        g = float(got)
        e = float(expected)
        if abs(g - e) <= max(abs_tol, rel * abs(e)):
            return
    raise SystemExit(f"self-check failed for {name}: got={got!r} expected={expected!r}")


def self_check_oos100(block: dict[str, Any]) -> dict[str, Any]:
    published = json.loads(OOS100_RESULTS.read_text(encoding="utf-8"))
    core = block["oos_core"]
    pub_core = published["oos_core"]
    for key in (
        "raw_p0",
        "raw_p0_buy",
        "raw_p0_n",
        "raw_p100",
        "raw_p100_buy",
        "raw_p100_n",
        "raw_p200",
        "raw_p200_buy",
        "raw_p200_n",
        "alpha",
        "se_alpha",
        "beta",
        "se_beta",
        "fitted_p0",
        "fitted_p100",
        "fitted_p200",
        "beta_over_human_abs",
        "n_mapped",
        "n_unmapped",
    ):
        assert_close(f"oos100.oos_core.{key}", core[key], pub_core[key])
    for key, value in published["oos_agree"].items():
        assert_close(f"oos100.agree.{key}", block["oos_agree"][key], value)
    for key in ("raw_p0", "raw_p0_buy", "raw_p0_n", "raw_p100", "raw_p100_buy", "raw_p100_n", "raw_p200", "raw_p200_buy", "raw_p200_n"):
        assert_close(f"oos100.human.{key}", block["human_core_wave4"][key], published["human_sample_core"][key])
    assert_close("oos100.join.n_agree", block["human_join_wave4"]["n_agree"], published["human_join_oos"]["n_agree"])
    assert_close("oos100.need.mean", block["need_dist"]["mean"], published["need_dist"]["mean"])
    assert_close("oos100.need_tier.beta", block["need_tier"]["beta"], published["need_tier"]["beta"])
    flat = block["six_wave4"]["flat"]
    for key, value in PUBLISHED_OOS100_SIX.items():
        assert_close(f"oos100.six.{key}", flat[key], value)
    return {"ok": True, "checked": "official P0-oos100 purchase-rate core + wave4 six metrics reproduced exactly"}


def fmt_rate_block(core: dict[str, Any]) -> str:
    return (
        f"p(0)={core['raw_p0']!r} ({core['raw_p0_buy']}/{core['raw_p0_n']}), "
        f"p(100)={core['raw_p100']!r} ({core['raw_p100_buy']}/{core['raw_p100_n']}), "
        f"p(200)={core['raw_p200']!r} ({core['raw_p200_buy']}/{core['raw_p200_n']})"
    )


def fmt_six_block(flat: dict[str, Any]) -> str:
    return (
        f"matched_mean_tvd={flat['matched_mean_tvd']!r}\n"
        f"matched_mean_top1_acc={flat['matched_mean_top1_acc']!r}\n"
        f"individual_accuracy_micro={flat['individual_accuracy_micro']!r} "
        f"({flat['n_correct_pairs']}/{flat['n_scorable_pairs']})\n"
        f"individual_accuracy_macro={flat['individual_accuracy_macro']!r}\n"
        f"cross_person_pearson={flat['cross_person_pearson']!r}\n"
        f"cross_person_spearman={flat['cross_person_spearman']!r}\n"
        f"glass_delta={flat['glass_delta']!r}\n"
        f"sd_ratio={flat['sd_ratio']!r}\n"
        f"n_complete={flat['n_complete_subjects']}, n_incomplete={flat['n_incomplete_subjects']}, "
        f"n_scorable={flat['n_scorable_pairs']}, n_correct={flat['n_correct_pairs']}, "
        f"n_unmapped_model={flat['n_unmapped_model']}"
    )


def interpret(flat: dict[str, Any], label: str) -> str:
    pearson = flat["cross_person_pearson"]
    sd_ratio = flat["sd_ratio"]
    glass = flat["glass_delta"]
    acc = flat["individual_accuracy_micro"]
    return (
        f"对照用户解读框架（非官方口径，仅一句）：{label} 的准确率约 {acc:.3f}，"
        f"Pearson={pearson:.3f} 偏低，SD ratio={sd_ratio:.3f} 小于 1，Glass Δ={glass:.3f}；"
        "更接近「平均购买率像样、但分不太清谁是谁，且人群离散被压缩」，"
        "而不是「人群排序和幅度都像」。"
    )


def write_summary(
    *,
    label: str,
    n_subjects: int,
    payload: dict[str, Any],
    file_info: dict[str, Any],
    checks: dict[str, Any],
) -> str:
    core = payload["oos_core"]
    table = payload["oos_table_core"]
    agree = payload["oos_agree"]
    human = payload["human_core_wave4"]
    human_join = payload["human_join_wave4"]
    six4 = payload["six_wave4"]["flat"]
    six3 = payload["six_wave3"]["flat"] if payload["six_wave3"] else None
    nd = payload["need_dist"]
    gate = payload["need_tier"]
    lines = []
    lines.append(f"# Twin2K 双路 P0 正式统计（deepseek-flash，概率表臂，样本外 {n_subjects} 人）")
    lines.append("")
    lines.append(
        f"统计时间：{payload['generated_at']}。"
        "没有重跑模拟，没有调用模型 API，也没有改任何 cache、官方 responses、官方 sample.json 或官方 triplets。"
        "1865 人官方结果只用 front `responses.jsonl`；尾巴文件只做完整性核对。"
        f"1965 人由官方 P0-oos100 与官方 P0-oos1865 front 在新目录合并，没有写入原输出目录。"
    )
    lines.append("")
    lines.append("## 口径")
    lines.append("")
    lines.append(
        "这是对冻结 π 表的样本外测试：表内概率仍只用锁定的 93 人真人答案、按 deepseek-flash M0 的 (N, P) 归格估计，"
        "这批样本外的人没有参与填表，也没有用来重估 π。"
        "官方购买率一律用模型写出的 `[答案]` 解析后的 `buy`，即使与表不一致也计入；完整性包含 table_agree 为 false 或 table_prob 为 None 的行。"
        "官方六项指标先把解析后的 buy 映射到 YES_OPTION / NO_OPTION，再交给官方 option-matched 函数；"
        "TVD 是 40 个 question_id 槽位上 total variation distance 的均值（两选项时等于各题购买率绝对差的均值），不是总体 |p_model-p_human|。"
        "官方默认真人波次是 outcomes.jsonl = wave4；wave3 另行标注。"
        "官方真人参考点仍用固定值 p(0)=0.731、p(100)=0.381、p(200)=0.122、α≈1.00、β=−0.01486，不在这批人上重估。"
    )
    lines.append("")
    lines.append("## 文件与完整性")
    lines.append("")
    lines.append(json.dumps(file_info, ensure_ascii=False, indent=2))
    lines.append("")
    lines.append(json.dumps(checks, ensure_ascii=False, indent=2))
    lines.append("")
    lines.append("## 解析与守表")
    lines.append("")
    lines.append(
        f"deepseek-flash 的 {label} 在 {n_subjects} 人 × 40 题上得到 {core['n_mapped']}/{core['n_rows']} 已映射"
        f"（解析率 {pct(core['parse_rate'], 4)}），未映射 {core['n_unmapped']} 行，parse_error {payload['inventory']['n_parse_error']} 行。"
        f"与 U < π 规则一致 {agree['n_true']}/{agree['n']}（rate_all={agree['rate_all']!r}；"
        f"table_agree 为 None {agree['n_none']} 行），"
        f"不一致 {agree['n_false']} 行。"
        + (
            f"不一致方向：模型买、规则应为不买 {payload['disagree_model_buy_table_no']} 行；"
            f"模型不买、规则应为买 {payload['disagree_model_no_table_buy']} 行。"
            if agree["n_false"]
            else ""
        )
        + (
            f"免费档且 table_agree/table_choice/table_prob 为 None 的行有 {payload['n_free_tier_none_table']} 行，"
            f"涉及 subject_id={payload['free_tier_none_table_subjects']}。"
            if payload["n_free_tier_none_table"]
            else "没有免费档 table 字段为 None 的行。"
        )
    )
    lines.append("")
    lines.append(f"## 官方原始购买率与斜率（{label}，模型 buy）")
    lines.append("")
    lines.append(
        f"官方原始购买率（已映射、用模型 `buy`，全精度）：{fmt_rate_block(core)}。"
        f"显示用三位百分数：p(0)={pct(core['raw_p0'])}，p(100)={pct(core['raw_p100'])}，p(200)={pct(core['raw_p200'])}。"
        f"拟合 α={core['alpha']!r}（se {core['se_alpha']!r}），β={core['beta']!r}（se {core['se_beta']!r}），"
        f"拟合购买率 {core['fitted_p0']!r} / {core['fitted_p100']!r} / {core['fitted_p200']!r}。"
        f"|β| / |β_human| = {core['beta_over_human_abs']!r}，其中官方 β_human={HUMAN['beta']!r}。"
    )
    lines.append("")
    lines.append(
        f"这 {n_subjects} 人 wave4/outcomes 真人原始购买率（全精度）：{fmt_rate_block(human)}。"
        f"与模型 `[答案]` 逐题一致 {human_join['n_agree']}/{human_join['n']}（{human_join['agreement_rate']!r}）。"
        "这是样本外对照。"
    )
    if payload["human_core_wave3"] is not None:
        lines.append("")
        lines.append(
            f"同一批人 wave3 真人原始购买率（非默认口径，仅对照，全精度）：{fmt_rate_block(payload['human_core_wave3'])}。"
            + (
                f"与模型逐题一致 {payload['human_join_wave3']['n_agree']}/{payload['human_join_wave3']['n']}（{payload['human_join_wave3']['agreement_rate']!r}）。"
                if payload["human_join_wave3"]
                else ""
            )
        )
    lines.append("")
    lines.append(
        f"若改用完全守表的 `table_choice` 作为购买（不是官方口径）：{fmt_rate_block(table)}。"
        f"已映射各题 π 的均值（期望购买率）为 {payload['mean_pi']['all']!r}（n={payload['mean_pi']['all_n']}）；"
        f"免费档为 {payload['mean_pi']['free']!r}（n={payload['mean_pi']['free_n']}），"
        f"付费档为 {payload['mean_pi']['paid']!r}（n={payload['mean_pi']['paid_n']}）。"
    )
    lines.append("")
    lines.append("## 官方六项 option-matched 指标（默认 wave4 / outcomes.jsonl）")
    lines.append("")
    lines.append(fmt_six_block(six4))
    lines.append("")
    lines.append(interpret(six4, label + " / wave4"))
    if six3 is not None:
        lines.append("")
        lines.append("## 同样六项指标（wave3 / wave1_3_response.csv，非默认口径）")
        lines.append("")
        lines.append(fmt_six_block(six3))
    lines.append("")
    slope_txt = (
        f"需求对档位（tier）的斜率是 {gate['beta']!r}（cluster-robust se {gate['se_beta']!r}）。"
        if gate.get("beta") is not None and gate.get("se_beta") is not None
        else "需求对档位（tier）的斜率未能估计。"
    )
    lines.append("## 需求分档与价格泄漏")
    lines.append("")
    lines.append(
        f"{label} 的 N 分布（0–4）为 {nd['n0']}/{nd['n1']}/{nd['n2']}/{nd['n3']}/{nd['n4']}，"
        f"均值 {nd['mean']!r}，众数是 {nd['mode']}。{slope_txt}"
    )
    lines.append("")
    return "\n".join(lines) + "\n"


def ensure_empty_dir(path: Path) -> None:
    if path.exists() and any(path.iterdir()):
        raise SystemExit(f"{path} already has files; refusing to overwrite")
    path.mkdir(parents=True, exist_ok=True)


def write_reports(
    *,
    out_dir: Path,
    worktree_copy: Path,
    prefix: str,
    label: str,
    n_subjects: int,
    payload: dict[str, Any],
    file_info: dict[str, Any],
    checks: dict[str, Any],
    provenance: dict[str, Any],
) -> str:
    ensure_empty_dir(out_dir)
    ensure_empty_dir(worktree_copy)
    summary = write_summary(label=label, n_subjects=n_subjects, payload=payload, file_info=file_info, checks=checks)
    core = payload["oos_core"]
    table = payload["oos_table_core"]
    agree = payload["oos_agree"]
    params_row = {
        "model": MODEL,
        "arm": label,
        "in_sample": False,
        "n_subjects": n_subjects,
        **{f"oos_{k}": v for k, v in core.items()},
        **{f"table_{k}": v for k, v in table.items()},
        "table_agree_n_true": agree["n_true"],
        "table_agree_n_false": agree["n_false"],
        "table_agree_n_none": agree["n_none"],
        "table_agree_rate": agree["rate_all"],
        "human_wave4_raw_p0": payload["human_core_wave4"]["raw_p0"],
        "human_wave4_raw_p100": payload["human_core_wave4"]["raw_p100"],
        "human_wave4_raw_p200": payload["human_core_wave4"]["raw_p200"],
        "human_wave4_item_agreement": payload["human_join_wave4"]["agreement_rate"],
        "human_wave4_item_n": payload["human_join_wave4"]["n"],
        "mean_pi_all": payload["mean_pi"]["all"],
        "mean_pi_free": payload["mean_pi"]["free"],
        "mean_pi_paid": payload["mean_pi"]["paid"],
        "need_tier_beta": payload["need_tier"].get("beta"),
        "need_tier_se_beta": payload["need_tier"].get("se_beta"),
        **{f"six_wave4_{k}": v for k, v in payload["six_wave4"]["flat"].items() if not isinstance(v, (dict, list))},
    }
    if payload["human_core_wave3"] is not None:
        params_row["human_wave3_raw_p0"] = payload["human_core_wave3"]["raw_p0"]
        params_row["human_wave3_raw_p100"] = payload["human_core_wave3"]["raw_p100"]
        params_row["human_wave3_raw_p200"] = payload["human_core_wave3"]["raw_p200"]
    write_csv(out_dir / f"{prefix}_params.csv", [params_row])
    write_csv(out_dir / f"{prefix}_table_disagreements.csv", payload["disagree"])
    if payload["free_tier_none_table"]:
        write_csv(out_dir / f"{prefix}_free_tier_none_table.csv", payload["free_tier_none_table"])
    six_payload = {
        "model": MODEL,
        "official_human_wave": "wave4/outcomes.jsonl",
        "wave3_source": str(WAVE3_CSV),
        "definitions": {
            "matched_mean_tvd": "lower_better. Mean total variation distance across question_id slots after mapping replies onto the two held-out options. For two options this is the mean absolute per-question buy-rate gap, not the pooled overall |p_model-p_human|.",
            "matched_mean_top1_acc": "higher_better. Mean, across question_id slots, of whether the group's modal option matches the human modal option. Ties match on any shared mode.",
            "individual_accuracy_micro": "higher_better. Fraction of (subject, question) pairs whose coded reply matches that person's held-out answer.",
            "individual_accuracy_macro": "higher_better. Unweighted mean of per-person accuracies.",
            "cross_person_pearson": "higher_better. Pearson correlation of person purchase rates on the shared 40 pricing questions. Lead with this correlation.",
            "cross_person_spearman": "higher_better. Spearman correlation of those same person purchase rates.",
            "glass_delta": "closer_to_zero. (mean model rates - mean human rates) / sample sd of human rates, ddof=1. Positive means the model over-purchases.",
            "sd_ratio": "closer_to_one. sample sd of model person rates / sample sd of human person rates, ddof=1. Below 1 means compressed between-person spread.",
            "mapping": "Official parsed [答案] (buy) is mapped onto YES_OPTION / NO_OPTION before scoring. Naive score_dataset on the raw three-line [需求]/[价格]/[答案] block leaves almost everything unmapped.",
            "complete_subject_policy": "Correlation, Glass, and SD ratio use only subjects with a coded 0/1 on every support question. Incomplete subjects stay in individual accuracy.",
        },
        "rows": [payload["six_wave4"]["flat"]] + ([payload["six_wave3"]["flat"]] if payload["six_wave3"] else []),
    }
    (out_dir / f"{prefix}_six_metrics.json").write_text(
        json.dumps(six_payload, indent=2, default=str, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    results = {
        "model": MODEL,
        "arm": label,
        "in_sample": False,
        "n_subjects": n_subjects,
        "human_reference_fixed": HUMAN,
        "official_human_wave": "wave4/outcomes.jsonl",
        "oos_core": core,
        "oos_table_core": table,
        "oos_agree": agree,
        "human_sample_core_wave4": payload["human_core_wave4"],
        "human_join_wave4": payload["human_join_wave4"],
        "human_sample_core_wave3": payload["human_core_wave3"],
        "human_join_wave3": payload["human_join_wave3"],
        "mean_pi": payload["mean_pi"],
        "need_dist": payload["need_dist"],
        "need_tier": payload["need_tier"],
        "inventory": payload["inventory"],
        "disagree_model_buy_table_no": payload["disagree_model_buy_table_no"],
        "disagree_model_no_table_buy": payload["disagree_model_no_table_buy"],
        "n_disagreements": payload["n_disagreements"],
        "n_free_tier_none_table": payload["n_free_tier_none_table"],
        "free_tier_none_table_subjects": payload["free_tier_none_table_subjects"],
        "six_metrics_wave4": payload["six_wave4"]["flat"],
        "six_metrics_wave3": payload["six_wave3"]["flat"] if payload["six_wave3"] else None,
        "file_info": file_info,
        "checks": checks,
        "generated_at": payload["generated_at"],
    }
    (out_dir / f"{prefix}_results.json").write_text(
        json.dumps(results, indent=2, default=str, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (out_dir / f"{prefix}_summary.md").write_text(summary, encoding="utf-8")
    (out_dir / f"{prefix}_provenance.json").write_text(
        json.dumps(provenance, indent=2, default=str, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    for path in out_dir.iterdir():
        if path.is_file():
            (worktree_copy / path.name).write_bytes(path.read_bytes())
    return summary


def load_and_attach(path: Path, lookup: dict[tuple[str, str], dict[str, Any]], expected_n: int, label: str) -> list[dict[str, Any]]:
    rows = load_jsonl(path)
    if len(rows) != expected_n:
        raise SystemExit(f"{label}: unexpected row count {len(rows)} != {expected_n}")
    rows, mismatches = attach_triplets(rows, lookup, already_priced=True)
    if len(rows) != expected_n:
        raise SystemExit(f"{label}: attach_triplets dropped rows: {len(rows)}")
    if mismatches:
        raise SystemExit(f"{label}: responses disagree with triplets on {mismatches} rows")
    return rows


def write_combined_jsonl(path: Path, rows_100: list[dict[str, Any]], rows_1865: list[dict[str, Any]]) -> dict[str, Any]:
    # Reload original official records (not the attached copies) to avoid any in-memory extras.
    original_100 = load_jsonl(OOS100_PATH)
    original_1865 = load_jsonl(FRONT_PATH)
    if len(original_100) != 4000 or len(original_1865) != 74600:
        raise SystemExit("combined write: unexpected official row counts")
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise SystemExit(f"{path} already exists; refusing to overwrite")
    with path.open("w", encoding="utf-8") as handle:
        for row in original_100:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        for row in original_1865:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    meta = file_meta(path)
    # sanity: unique subjects
    sids = [get_pid(r) for r in original_100 + original_1865]
    meta["n_rows"] = len(sids)
    meta["n_subjects"] = len(set(sids))
    if meta["n_rows"] != 78600 or meta["n_subjects"] != 1965:
        raise SystemExit(f"combined file unexpected shape: {meta}")
    return meta


def main() -> None:
    generated = now_shanghai()
    protected_paths = {
        "insample_p0_responses": INSAMPLE_P0_PATH,
        "official_triplets": OFFICIAL_TRIPLETS,
        "official_sample": OFFICIAL_SAMPLE,
        "oos100_responses": OOS100_PATH,
        "oos100_manifest": OOS100_MANIFEST,
        "front_responses": FRONT_PATH,
        "front_manifest": FRONT_MANIFEST,
        "tail_responses": TAIL_PATH,
        "sample_1865": SAMPLE_1865,
        "sample_100": SAMPLE_100,
        "triplets_1865": TRIPLETS_1865,
        "triplets_100": TRIPLETS_100,
        "outcomes": OUTCOMES_PATH,
        "oos100_results": OOS100_RESULTS,
        "oos100_six": OOS100_SIX,
    }
    for key, path in protected_paths.items():
        if not path.is_file():
            raise SystemExit(f"required file missing: {key} {path}")
        PROTECTED_BEFORE[key] = snapshot(path)

    def require(key: str, expected: str) -> None:
        got = PROTECTED_BEFORE[key]["sha256"]
        if got != expected:
            raise SystemExit(f"protected hash changed or unexpected for {key}: {got} != {expected}")

    require("oos100_responses", EXPECTED["oos100_responses"])
    require("sample_1865", EXPECTED["sample_1865"])
    require("official_sample", EXPECTED["sample_93"])
    require("official_triplets", EXPECTED["official_triplets"])
    require("insample_p0_responses", EXPECTED["insample_p0"])
    require("triplets_100", EXPECTED["triplets_100_file"])
    require("triplets_1865", EXPECTED["triplets_1865_file"])

    if file_sha256(WAVE3_CSV) != EXPECTED["wave3_csv"]:
        raise SystemExit(f"wave3 csv sha256 unexpected: {file_sha256(WAVE3_CSV)}")
    prov_1865 = json.loads(PROV_1865.read_text(encoding="utf-8"))
    if prov_1865.get("content_sha256") != EXPECTED["triplets_1865_content"]:
        raise SystemExit("oos1865 triplets content sha256 in provenance does not match expected")

    ids_1865 = load_subject_ids(SAMPLE_1865)
    ids_100 = load_subject_ids(SAMPLE_100)
    ids_93 = load_subject_ids(OFFICIAL_SAMPLE)
    if len(ids_1865) != 1865 or len(set(ids_1865)) != 1865:
        raise SystemExit("oos1865 sample is not 1865 unique ids")
    if len(ids_100) != 100 or len(set(ids_100)) != 100:
        raise SystemExit("oos100 sample is not 100 unique ids")
    if len(ids_93) != 93 or len(set(ids_93)) != 93:
        raise SystemExit("locked sample is not 93 unique ids")
    if ids_1865[:10] != EXPECTED_FRONT10_1865 or ids_1865[-10:] != EXPECTED_LAST10_1865:
        raise SystemExit(f"oos1865 sample first/last 10 mismatch: {ids_1865[:10]} {ids_1865[-10:]}")
    if ids_100[:10] != EXPECTED_FRONT10_100:
        raise SystemExit(f"oos100 sample first 10 mismatch: {ids_100[:10]}")

    overlap_1865_100 = sorted(set(ids_1865) & set(ids_100))
    overlap_1865_93 = sorted(set(ids_1865) & set(ids_93))
    overlap_100_93 = sorted(set(ids_100) & set(ids_93))
    ids_1965 = ids_100 + ids_1865
    if overlap_1865_100 or overlap_1865_93 or overlap_100_93:
        raise SystemExit(
            f"subject overlap detected: 1865∩100={overlap_1865_100[:10]} "
            f"1865∩93={overlap_1865_93[:10]} 100∩93={overlap_100_93[:10]}"
        )
    if len(set(ids_1965)) != 1965:
        raise SystemExit(f"1865+100 unique count is {len(set(ids_1965))}, not 1965")

    front_manifest = json.loads(FRONT_MANIFEST.read_text(encoding="utf-8"))
    if front_manifest.get("n_subjects") != 1865 or front_manifest.get("n_questions") != 74600:
        raise SystemExit(f"front manifest unexpected: {front_manifest}")
    if front_manifest.get("model") != MODEL or front_manifest.get("skill_version") != "P0":
        raise SystemExit(f"front manifest model/skill unexpected: {front_manifest}")

    trip_1865, trip_1865_meta = load_triplet_lookup(TRIPLETS_1865, PROV_1865)
    trip_100, trip_100_meta = load_triplet_lookup(TRIPLETS_100, PROV_100)
    if trip_1865_meta["n_rows"] != 74600 or trip_1865_meta["n_subjects"] != 1865:
        raise SystemExit(f"unexpected 1865 triplets shape: {trip_1865_meta}")
    if trip_100_meta["n_rows"] != 4000 or trip_100_meta["n_subjects"] != 100:
        raise SystemExit(f"unexpected oos100 triplets shape: {trip_100_meta}")

    rows_1865 = load_and_attach(FRONT_PATH, trip_1865, 74600, "P0-oos1865-front")
    if {get_pid(r) for r in rows_1865} != set(ids_1865):
        raise SystemExit("1865 front response subject ids do not match leftover sample exactly")
    inv_1865 = response_inventory(rows_1865)
    if not inv_1865["all_40_questions"] or inv_1865["n_parse_error"] != 0 or inv_1865["n_subjects"] != 1865:
        raise SystemExit(f"1865 front inventory unexpected: {inv_1865}")

    # Tail is a reversed-order complete backup; sanity only.
    tail_rows = load_jsonl(TAIL_PATH)
    tail_inv = response_inventory(tail_rows)
    tail_ids = {get_pid(r) for r in tail_rows}
    tail_ok = (
        len(tail_rows) == 74600
        and tail_inv["n_subjects"] == 1865
        and tail_inv["n_parse_error"] == 0
        and tail_ids == set(ids_1865)
        and tail_inv["all_40_questions"]
    )
    if not tail_ok:
        raise SystemExit(f"tail backup sanity failed; refusing to proceed. inv={tail_inv} id_match={tail_ids==set(ids_1865)}")

    rows_100 = load_and_attach(OOS100_PATH, trip_100, 4000, "P0-oos100")
    if {get_pid(r) for r in rows_100} != set(ids_100):
        raise SystemExit("oos100 response subject ids do not match sample")

    rows_1965 = rows_100 + rows_1865
    if len(rows_1965) != 78600 or len({get_pid(r) for r in rows_1965}) != 1965:
        raise SystemExit("combined 1965 shape unexpected")
    if {get_pid(r) for r in rows_1965} != set(ids_1965):
        raise SystemExit("combined 1965 ids do not equal 100+1865 sample union")

    subjects_1865 = set(ids_1865)
    subjects_100 = set(ids_100)
    subjects_1965 = set(ids_1965)
    wave4_all = load_outcomes(subjects_1965)
    if {str(r["subject_id"]) for r in wave4_all} != subjects_1965:
        missing = subjects_1965 - {str(r["subject_id"]) for r in wave4_all}
        extra = {str(r["subject_id"]) for r in wave4_all} - subjects_1965
        raise SystemExit(f"wave4 outcomes coverage mismatch missing={len(missing)} extra={len(extra)}")
    wave4_1865 = [r for r in wave4_all if str(r["subject_id"]) in subjects_1865]
    wave4_100 = [r for r in wave4_all if str(r["subject_id"]) in subjects_100]

    wave3_all = load_wave3_outcomes(WAVE3_CSV, subjects_1965)
    wave3_ids = {str(r["subject_id"]) for r in wave3_all}
    if wave3_ids != subjects_1965:
        raise SystemExit(f"wave3 coverage mismatch: missing={len(subjects_1965-wave3_ids)} extra={len(wave3_ids-subjects_1965)}")
    if load_wave3_outcomes.n_uncoded != 0:  # type: ignore[attr-defined]
        raise SystemExit(f"wave3 has uncoded values: {load_wave3_outcomes.n_uncoded}")  # type: ignore[attr-defined]
    wave3_1865 = [r for r in wave3_all if str(r["subject_id"]) in subjects_1865]
    wave3_100 = [r for r in wave3_all if str(r["subject_id"]) in subjects_100]

    # Self-check official protocol on the already-published oos100 sample.
    block_100 = compute_purchase_block(rows_100, label="P0-oos100", wave4_outcomes=wave4_100, wave3_outcomes=wave3_100)
    self_check = self_check_oos100(block_100)

    block_1865 = compute_purchase_block(rows_1865, label="P0-oos1865", wave4_outcomes=wave4_1865, wave3_outcomes=wave3_1865)
    block_1965 = compute_purchase_block(rows_1965, label="P0-oos1965", wave4_outcomes=wave4_all, wave3_outcomes=wave3_all)

    # Combined official records in a new directory only.
    ensure_empty_dir(COMBINED_DIR)
    ensure_empty_dir(COMBINED_COPY)
    combined_meta = write_combined_jsonl(COMBINED_DIR / "responses.jsonl", rows_100, rows_1865)
    (COMBINED_COPY / "responses.jsonl").write_bytes((COMBINED_DIR / "responses.jsonl").read_bytes())
    combined_manifest = {
        "arm": "dual-path-table-P0-oos1965",
        "dataset": "twin2k_500",
        "model": MODEL,
        "n_questions": 78600,
        "n_subjects": 1965,
        "skill_version": "P0",
        "sources": [str(OOS100_PATH), str(FRONT_PATH)],
        "note": "Concatenation of official P0-oos100 and official P0-oos1865 front responses. Written to a new directory only.",
    }
    (COMBINED_DIR / "manifest.json").write_text(json.dumps(combined_manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (COMBINED_COPY / "manifest.json").write_bytes((COMBINED_DIR / "manifest.json").read_bytes())
    combined_manifest_meta = file_meta(COMBINED_DIR / "manifest.json")

    generated_s = generated.strftime("%Y-%m-%d %H:%M:%S %Z")
    for block in (block_1865, block_1965, block_100):
        block["generated_at"] = generated_s

    file_info_1865 = {
        "front_responses": file_meta(FRONT_PATH),
        "front_manifest": file_meta(FRONT_MANIFEST),
        "tail_responses_sanity_only": file_meta(TAIL_PATH),
        "sample_1865": file_meta(SAMPLE_1865),
        "triplets_1865": file_meta(TRIPLETS_1865),
        "outcomes_wave4": file_meta(OUTCOMES_PATH),
        "wave3_csv": file_meta(WAVE3_CSV),
    }
    checks_1865 = {
        "subjects_match_leftover_sample": True,
        "overlap_with_oos100": overlap_1865_100,
        "overlap_with_locked93": overlap_1865_93,
        "inventory": inv_1865,
        "tail_sanity_ok": tail_ok,
        "tail_inventory": tail_inv,
        "front_manifest": front_manifest,
        "oos100_protocol_self_check": self_check,
    }
    file_info_1965 = {
        "combined_responses": combined_meta,
        "combined_manifest": combined_manifest_meta,
        "oos100_responses": file_meta(OOS100_PATH),
        "oos100_manifest": file_meta(OOS100_MANIFEST),
        "front_1865_responses": file_meta(FRONT_PATH),
        "front_1865_manifest": file_meta(FRONT_MANIFEST),
        "outcomes_wave4": file_meta(OUTCOMES_PATH),
        "wave3_csv": file_meta(WAVE3_CSV),
    }
    checks_1965 = {
        "n_unique_subjects": 1965,
        "n_rows": 78600,
        "overlap_1865_100": overlap_1865_100,
        "overlap_1865_93": overlap_1865_93,
        "overlap_100_93": overlap_100_93,
        "inventory": response_inventory(rows_1965),
        "oos100_protocol_self_check": self_check,
    }

    provenance_common = {
        "generated_at": generated_s,
        "model": MODEL,
        "skill_version": "P0",
        "official_human_wave": "wave4/outcomes.jsonl",
        "human_reference_fixed": HUMAN,
        "did_not_overwrite": [
            str(FRONT_PATH),
            str(FRONT_MANIFEST),
            str(TAIL_PATH),
            str(OOS100_PATH),
            str(INSAMPLE_P0_PATH),
            str(OFFICIAL_TRIPLETS),
            str(OFFICIAL_SAMPLE),
            str(SAMPLE_1865),
            str(SAMPLE_100),
            str(TRIPLETS_1865),
            str(TRIPLETS_100),
            "/tmp/dual-path-P0-reports",
            "/tmp/dual-path-P0-oos100-reports",
            "/tmp/dual-path-reports",
            "/tmp/dual-path-T0-reports",
            str(WORKTREE / "tmp-request-example/dual-path-P0-reports"),
            str(WORKTREE / "tmp-request-example/dual-path-P0-oos100-reports"),
        ],
        "estimators": (
            "purchase rates: official arm_core/logit_block/raw_rate from dual_path_m0_stats + dual_path_t0_stats; "
            "six metrics: buy mapped to YES_OPTION/NO_OPTION, then popbench.evaluate.person.score_pricing_persons "
            "and arm_a_report._matched-style mean_tvd_by_item / match_option"
        ),
        "oos_note": (
            "π estimated on the locked 93 only; 1865 and 1965 people were not used to refill the table "
            "or to re-estimate official human refs 0.731/0.381/0.122"
        ),
        "script_path": str(SCRIPT_PATH),
        "script_sha256": file_sha256(SCRIPT_PATH) if SCRIPT_PATH.is_file() else None,
        "protected_sha256_before": {k: v["sha256"] for k, v in PROTECTED_BEFORE.items()},
        "oos100_self_check": self_check,
    }

    summary_1865 = write_reports(
        out_dir=OUT_1865,
        worktree_copy=COPY_1865,
        prefix="dual_path_p0_oos1865",
        label="P0-oos1865",
        n_subjects=1865,
        payload=block_1865,
        file_info=file_info_1865,
        checks=checks_1865,
        provenance={**provenance_common, "output_dir": str(OUT_1865), "worktree_copy": str(COPY_1865), "triplets_meta": trip_1865_meta},
    )
    summary_1965 = write_reports(
        out_dir=OUT_1965,
        worktree_copy=COPY_1965,
        prefix="dual_path_p0_oos1965",
        label="P0-oos1965",
        n_subjects=1965,
        payload=block_1965,
        file_info=file_info_1965,
        checks=checks_1965,
        provenance={**provenance_common, "output_dir": str(OUT_1965), "worktree_copy": str(COPY_1965), "combined": combined_meta},
    )

    after = {key: snapshot(Path(info["path"])) for key, info in PROTECTED_BEFORE.items()}
    for key, before in PROTECTED_BEFORE.items():
        later = after[key]
        if later["sha256"] != before["sha256"] or later["mtime_epoch"] != before["mtime_epoch"] or later["size"] != before["size"]:
            raise SystemExit(f"protected file changed during stats: {key}")

    print(summary_1865)
    print("========== 1965 ==========")
    print(summary_1965)
    print("P0_OOS1865_1965_STATS_OK")
    print("OUT_1865", OUT_1865)
    print("OUT_1965", OUT_1965)
    print("COMBINED", COMBINED_DIR)


if __name__ == "__main__":
    main()
