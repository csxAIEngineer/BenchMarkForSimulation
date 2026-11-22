#!/usr/bin/env python3
"""Official Twin2K dual-path P0 in-sample 93 statistics for gemini-3.8-flash.

Imports official functions from dual_path_p0_oos1865_stats.py (sha256
04747ed3fef52f8b4686a28c3871fdae153d1a599b27ce21af8d61483110d579).
Does not overwrite protected files, existing report directories, or
existing stats scripts. Does not start the 1965 OOS run or any other model.
No git commit.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

WORKTREE = Path("/Users/shaneson/Github/BenchMarkForSimulation-dual-path")
sys.path.insert(0, str(WORKTREE / "tmp-request-example"))

import dual_path_p0_oos1865_stats as official  # noqa: E402
from dual_path_m0_stats import HUMAN  # noqa: E402
from dual_path_p0_stats import file_sha256, now_shanghai, pct  # noqa: E402
from dual_path_t0_stats import write_csv  # noqa: E402

SCRIPT_PATH = Path(__file__).resolve()
OFFICIAL_STATS_SCRIPT = WORKTREE / "tmp-request-example/dual_path_p0_oos1865_stats.py"
OFFICIAL_STATS_SHA = "04747ed3fef52f8b4686a28c3871fdae153d1a599b27ce21af8d61483110d579"

GEMINI_FRONT = WORKTREE / "outputs/simulate/gemini-3.8-flash__dual-path-P0/twin2k_500/responses.jsonl"
GEMINI_TAIL = WORKTREE / "outputs/simulate/gemini-3.8-flash__dual-path-P0-tail/twin2k_500/responses.jsonl"
DEEPSEEK_P0 = WORKTREE / "outputs/simulate/deepseek-flash__dual-path-P0/twin2k_500/responses.jsonl"
DEEPSEEK_OOS100 = WORKTREE / "outputs/simulate/deepseek-flash__dual-path-P0-oos100/twin2k_500/responses.jsonl"
DEEPSEEK_OOS1865_FRONT = WORKTREE / "outputs/simulate/deepseek-flash__dual-path-P0-oos1865/twin2k_500/responses.jsonl"
DEEPSEEK_OOS1865_TAIL = WORKTREE / "outputs/simulate/deepseek-flash__dual-path-P0-oos1865-tail/twin2k_500/responses.jsonl"
OFFICIAL_SAMPLE = WORKTREE / "outputs/prepro/twin2k_500/sample.json"
OFFICIAL_TRIPLETS = WORKTREE / "outputs/evaluate/triplets.parquet"
TRIPLETS_PROVENANCE = WORKTREE / "outputs/evaluate/triplets_sha256.json"
LEFTOVER_SAMPLE = WORKTREE / "tmp-request-example/p0-oos1865/sample_p0_oos1865.json"
LEFTOVER_TRIPLETS = WORKTREE / "tmp-request-example/p0-oos1865/triplets_p0_oos1865.parquet"
COMBINED_1965_WORKTREE = WORKTREE / "tmp-request-example/p0-oos1965/responses.jsonl"
COMBINED_1965_TMP = Path("/tmp/p0-oos1965/responses.jsonl")
WAVE3_CSV = official.WAVE3_CSV
OUTCOMES_PATH = official.OUTCOMES_PATH
DEEPSEEK_P0_RESULTS = WORKTREE / "tmp-request-example/dual-path-P0-reports/dual_path_p0_results.json"
OOS100_SIX = WORKTREE / "tmp-request-example/dual-path-P0-oos100-reports/dual_path_p0_oos100_six_metrics.json"
OOS100_RESULTS = WORKTREE / "tmp-request-example/dual-path-P0-oos100-reports/dual_path_p0_oos100_results.json"
SAMPLE_100 = official.SAMPLE_100
TRIPLETS_100 = official.TRIPLETS_100
PROV_100 = official.PROV_100

OUT_WORKTREE = WORKTREE / "tmp-request-example/dual-path-P0-gemini-3.8-flash-reports"
OUT_TMP = Path("/tmp/dual-path-P0-gemini-3.8-flash-reports")
PREFIX = "dual_path_p0_gemini38_insample"

EXPECTED_PROTECTED = {
    "official_sample": (OFFICIAL_SAMPLE, "abc05542a2672196a1f1a3e1d563404d08a92c96e87a7ca568a8bbb12689dbfd"),
    "official_triplets": (OFFICIAL_TRIPLETS, "a175daab268d7c442e55e97725aa794f1dd85e470325ea16f16e9aba559c0061"),
    "deepseek_P0_responses": (DEEPSEEK_P0, "c66804173eb8e06094196c43cc13282f105cb7fd3be01a9776670eedb29b1a15"),
    "deepseek_oos100_responses": (DEEPSEEK_OOS100, "4a3d273e2f9720af09423cf83b8c2a0215a738df8e22476267bd7aeceafb1709"),
    "deepseek_oos1865_front": (DEEPSEEK_OOS1865_FRONT, "8724c64837e25bf3994e59a1ed57b1f867d9aafea4357cf623090299f86a438f"),
    "deepseek_oos1865_tail": (DEEPSEEK_OOS1865_TAIL, "d6488e70e5c2de7e1f9a8ac4bee3e2c7f501289af9f33134a50ef7879536d0a5"),
    "leftover_sample_1865": (LEFTOVER_SAMPLE, "27d1c32421082f23c69e7e1ee3facbaad6d3240bc081e1091ab264a863c9ec08"),
    "leftover_triplets_1865": (LEFTOVER_TRIPLETS, "18c3cc5b07e74befe9b0be4c0462749c4d77d95307f2680ae2901f2507310a0a"),
    "combined_1965_worktree": (COMBINED_1965_WORKTREE, "dc03cef633d1889a317f69edfba5416a0341066a9525902a29609a879426c86c"),
    "combined_1965_tmp": (COMBINED_1965_TMP, "dc03cef633d1889a317f69edfba5416a0341066a9525902a29609a879426c86c"),
}

# Official locked-93 P0 six metrics previously delivered in the oos100 six-metrics report.
PUBLISHED_DEEPSEEK_P0_SIX = {
    "matched_mean_tvd": 0.060215053763440864,
    "matched_mean_top1_acc": 0.975,
    "individual_accuracy_micro": 0.624731182795699,
    "individual_accuracy_macro": 0.624731182795699,
    "cross_person_pearson": 0.20098589463437777,
    "cross_person_spearman": 0.20063581991702892,
    "glass_delta": 0.1247245106494457,
    "sd_ratio": 0.5879226965599957,
    "n_complete_subjects": 93,
    "n_incomplete_subjects": 0,
    "n_scorable_pairs": 3720,
    "n_correct_pairs": 2324,
    "n_unmapped_model": 0,
    "n_parse_error_pairs": 0,
    "n_items_tvd": 40,
    "n_items_top1": 40,
    "mapped_from_buy": True,
}

PUBLISHED_ROUNDED = {
    "individual_accuracy_micro": (0.6247, 4),
    "cross_person_pearson": (0.201, 3),
    "matched_mean_tvd": (0.0602, 4),
    "matched_mean_top1_acc": (0.975, 3),
    "glass_delta": (0.125, 3),
    "sd_ratio": (0.588, 3),
}

SIX_COMPARE_KEYS = list(PUBLISHED_DEEPSEEK_P0_SIX.keys())


def nearly_equal(got: Any, expected: Any, *, rel: float = 0, abs_tol: float = 0) -> bool:
    if type(got) is not type(expected) and not (
        isinstance(got, (int, float)) and isinstance(expected, (int, float))
    ):
        return got == expected
    if isinstance(got, bool) or isinstance(expected, bool):
        return got == expected
    if isinstance(got, (int, float)) and isinstance(expected, (int, float)):
        if math.isnan(got) and math.isnan(expected):
            return True
        return math.isclose(float(got), float(expected), rel_tol=rel, abs_tol=abs_tol or 0)
    return got == expected


def snapshot_protected() -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for label, (path, expected) in EXPECTED_PROTECTED.items():
        info = official.snapshot(path)
        info["expected_sha256"] = expected
        info["sha_match_expected"] = info["sha256"] == expected
        out[label] = info
    # Gemini front/tail are protected against rewrite; hashes are recorded, not pre-constrained here.
    out["gemini_front_responses"] = official.snapshot(GEMINI_FRONT)
    out["gemini_tail_responses"] = official.snapshot(GEMINI_TAIL)
    return out


def assert_protected_expected(snap: dict[str, dict[str, Any]], when: str) -> list[str]:
    errors: list[str] = []
    for label in EXPECTED_PROTECTED:
        info = snap[label]
        if not info["sha_match_expected"]:
            errors.append(
                f"{when} {label}: sha256 {info['sha256']} != expected {info['expected_sha256']}"
            )
    return errors


def compare_snapshots(before: dict[str, dict[str, Any]], after: dict[str, dict[str, Any]]) -> list[str]:
    errors: list[str] = []
    for label in before:
        b, a = before[label], after[label]
        for key in ("sha256", "size", "mtime_epoch"):
            if b[key] != a[key]:
                errors.append(
                    f"protected file changed ({label}.{key}): before={b[key]!r} after={a[key]!r} path={b['path']}"
                )
    return errors


def load_published_p0_six() -> dict[str, Any]:
    payload = json.loads(OOS100_SIX.read_text(encoding="utf-8"))
    for row in payload["rows"]:
        if row.get("arm") == "P0" and row.get("sample") == "locked93":
            return row
    raise SystemExit(f"P0 locked93 row missing from {OOS100_SIX}")


def self_check_deepseek_six(flat: dict[str, Any], published_row: dict[str, Any]) -> dict[str, Any]:
    mismatches: list[str] = []
    exact_checked: dict[str, Any] = {}
    for key, expected in PUBLISHED_DEEPSEEK_P0_SIX.items():
        got = flat[key]
        file_val = published_row.get(key, expected)
        if not nearly_equal(file_val, expected):
            mismatches.append(f"published file {key}={file_val!r} != embedded constant {expected!r}")
        if not nearly_equal(got, expected):
            mismatches.append(f"six.{key}: got={got!r} expected={expected!r}")
        exact_checked[key] = {"got": got, "expected": expected, "ok": nearly_equal(got, expected)}
    rounded_checked: dict[str, Any] = {}
    for key, (target, ndigits) in PUBLISHED_ROUNDED.items():
        got = flat[key]
        rounded = round(float(got), ndigits)
        ok = rounded == target
        if not ok:
            mismatches.append(f"rounded {key}: round({got!r}, {ndigits})={rounded!r} != {target!r}")
        rounded_checked[key] = {"got": got, "rounded": rounded, "expected": target, "ok": ok}
    return {
        "ok": not mismatches,
        "mismatches": mismatches,
        "exact": exact_checked,
        "rounded": rounded_checked,
        "published_source": str(OOS100_SIX),
    }


def self_check_deepseek_purchase(block: dict[str, Any], published_results: dict[str, Any]) -> dict[str, Any]:
    mismatches: list[str] = []
    checked: list[str] = []

    def check(name: str, got: Any, expected: Any) -> None:
        checked.append(name)
        if not nearly_equal(got, expected):
            mismatches.append(f"{name}: got={got!r} expected={expected!r}")

    core = block["oos_core"]
    pub = published_results["p0_core"]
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
        "beta",
        "beta_over_human_abs",
        "fitted_p0",
        "fitted_p100",
        "fitted_p200",
        "n_rows",
        "n_mapped",
        "n_unmapped",
        "parse_rate",
    ):
        check(f"p0_core.{key}", core[key], pub[key])

    agree = block["oos_agree"]
    pagree = published_results["p0_agree"]
    for key in ("n", "n_true", "n_false", "n_none"):
        check(f"p0_agree.{key}", agree[key], pagree[key])

    human = block["human_core_wave4"]
    phuman = published_results["human_sample_core"]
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
    ):
        check(f"human_core.{key}", human[key], phuman[key])

    join = block["human_join_wave4"]
    pjoin = published_results["human_join_in_sample"]
    check("human_join.n_agree", join["n_agree"], pjoin["n_agree"])
    check("human_join.n", join["n"], pjoin["n"])
    check("human_join.agreement_rate", join["agreement_rate"], pjoin["agreement_rate"])

    nd = block["need_dist"]
    pnd = published_results["need_dist"]
    for key in ("n0", "n1", "n2", "n3", "n4", "mean", "mode", "n"):
        check(f"need_dist.{key}", nd[key], pnd[key])

    mpi = block["mean_pi"]
    pmpi = published_results["mean_pi"]
    for key in ("all", "free", "paid", "all_n", "free_n", "paid_n"):
        check(f"mean_pi.{key}", mpi[key], pmpi[key])

    return {"ok": not mismatches, "mismatches": mismatches, "n_checked": len(checked)}


def write_summary(
    *,
    model: str,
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
    lines = [
        f"# Twin2K 双路 P0 正式统计（{model}，概率表臂，样本内 {n_subjects} 人）",
        "",
        f"统计时间：{payload['generated_at']}。"
        "没有重跑模拟，没有调用模型 API，也没有改任何 cache、官方 responses、官方 sample.json 或官方 triplets。"
        "官方结果只用 front `responses.jsonl`；尾巴文件只记录哈希，不作官方口径。"
        "没有启动 1965 人样本外，也没有启动其他模型、GLM 或 T2。没有 git commit。",
        "",
        "## 口径",
        "",
        "官方购买率一律用模型写出的 `[答案]` 解析后的 `buy`，即使与表不一致也计入；"
        "完整性包含 table_agree 为 false 或 table_prob 为 None 的行。"
        "官方六项指标先把解析后的 buy 映射到 YES_OPTION / NO_OPTION，再交给官方 option-matched 函数；"
        "TVD 是 40 个 question_id 槽位上 total variation distance 的均值（两选项时等于各题购买率绝对差的均值），"
        "不是总体 |p_model-p_human|。"
        "官方默认真人波次是 outcomes.jsonl = wave4；wave3 另行标注，不是默认表。"
        "官方真人参考点仍用固定值 p(0)=0.731、p(100)=0.381、p(200)=0.122、α≈1.00、β=−0.01486，不在这 93 人上重估，也不用这些参考点填 π 表。"
        "因为填表用的就是这锁定的 93 人，下面所有与这 93 人真人答案的对照都是样本内，不能当成样本外验证。",
        "",
        "## 文件与完整性",
        "",
        json.dumps(file_info, ensure_ascii=False, indent=2),
        "",
        json.dumps(checks, ensure_ascii=False, indent=2),
        "",
        "## 解析与守表",
        "",
    ]
    lines.append(
        f"{model} 的 {label} 在 {n_subjects} 人 × 40 题上得到 {core['n_mapped']}/{core['n_rows']} 已映射"
        f"（解析率 {pct(core['parse_rate'], 4)}），未映射 {core['n_unmapped']} 行，"
        f"parse_error {payload['inventory']['n_parse_error']} 行。"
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
    lines.extend(
        [
            "",
            f"## 官方原始购买率与斜率（{label}，模型 buy）",
            "",
            f"官方原始购买率（已映射、用模型 `buy`，全精度）：{official.fmt_rate_block(core)}。"
            f"显示用三位百分数：p(0)={pct(core['raw_p0'])}，p(100)={pct(core['raw_p100'])}，p(200)={pct(core['raw_p200'])}。"
            f"拟合 α={core['alpha']!r}（se {core['se_alpha']!r}），β={core['beta']!r}（se {core['se_beta']!r}），"
            f"拟合购买率 {core['fitted_p0']!r} / {core['fitted_p100']!r} / {core['fitted_p200']!r}。"
            f"|β| / |β_human| = {core['beta_over_human_abs']!r}，其中官方 β_human={HUMAN['beta']!r}。",
            "",
            f"这 {n_subjects} 人 wave4/outcomes 真人原始购买率（全精度）：{official.fmt_rate_block(human)}。"
            f"与模型 `[答案]` 逐题一致 {human_join['n_agree']}/{human_join['n']}（{human_join['agreement_rate']!r}）。"
            "这是样本内对照，不能当成样本外验证。",
        ]
    )
    if payload["human_core_wave3"] is not None:
        lines.append("")
        lines.append(
            f"同一批人 wave3 真人原始购买率（非默认口径，仅对照，全精度）：{official.fmt_rate_block(payload['human_core_wave3'])}。"
            + (
                f"与模型逐题一致 {payload['human_join_wave3']['n_agree']}/{payload['human_join_wave3']['n']}（{payload['human_join_wave3']['agreement_rate']!r}）。"
                if payload["human_join_wave3"]
                else ""
            )
        )
    lines.extend(
        [
            "",
            f"若改用完全守表的 `table_choice` 作为购买（不是官方口径）：{official.fmt_rate_block(table)}。"
            f"已映射各题 π 的均值（期望购买率）为 {payload['mean_pi']['all']!r}（n={payload['mean_pi']['all_n']}）；"
            f"免费档为 {payload['mean_pi']['free']!r}（n={payload['mean_pi']['free_n']}），"
            f"付费档为 {payload['mean_pi']['paid']!r}（n={payload['mean_pi']['paid_n']}）。",
            "",
            "## 官方六项 option-matched 指标（默认 wave4 / outcomes.jsonl）",
            "",
            official.fmt_six_block(six4),
            "",
            official.interpret(six4, label + " / wave4"),
        ]
    )
    if six3 is not None:
        lines.extend(
            [
                "",
                "## 同样六项指标（wave3 / wave1_3_response.csv，非默认口径）",
                "",
                official.fmt_six_block(six3),
                "",
                official.interpret(six3, label + " / wave3（非默认）"),
            ]
        )
    slope_txt = (
        f"需求对档位（tier）的斜率是 {gate['beta']!r}（cluster-robust se {gate['se_beta']!r}）。"
        if gate.get("beta") is not None and gate.get("se_beta") is not None
        else "需求对档位（tier）的斜率未能估计。"
    )
    lines.extend(
        [
            "",
            "## 需求分档与价格泄漏",
            "",
            f"{label} 的 N 分布（0–4）为 {nd['n0']}/{nd['n1']}/{nd['n2']}/{nd['n3']}/{nd['n4']}，"
            f"均值 {nd['mean']!r}，众数是 {nd['mode']}。{slope_txt}",
            "",
        ]
    )
    return "\n".join(lines) + "\n"


def write_reports(
    *,
    worktree_dir: Path,
    tmp_dir: Path,
    model: str,
    label: str,
    n_subjects: int,
    payload: dict[str, Any],
    file_info: dict[str, Any],
    checks: dict[str, Any],
    provenance: dict[str, Any],
) -> str:
    official.ensure_empty_dir(worktree_dir)
    official.ensure_empty_dir(tmp_dir)
    summary = write_summary(
        model=model,
        label=label,
        n_subjects=n_subjects,
        payload=payload,
        file_info=file_info,
        checks=checks,
    )
    core = payload["oos_core"]
    table = payload["oos_table_core"]
    agree = payload["oos_agree"]
    six4 = dict(payload["six_wave4"]["flat"])
    six4["in_sample"] = True
    six3 = dict(payload["six_wave3"]["flat"]) if payload["six_wave3"] else None
    if six3 is not None:
        six3["in_sample"] = True

    params_row = {
        "model": model,
        "arm": label,
        "in_sample": True,
        "n_subjects": n_subjects,
        **{f"p0_{k}": v for k, v in core.items() if not isinstance(v, (dict, list))},
        **{f"table_{k}": v for k, v in table.items() if not isinstance(v, (dict, list))},
        "table_agree_n_true": agree["n_true"],
        "table_agree_n_false": agree["n_false"],
        "table_agree_n_none": agree["n_none"],
        "table_agree_rate_all": agree["rate_all"],
        "disagree_model_buy_table_no": payload["disagree_model_buy_table_no"],
        "disagree_model_no_table_buy": payload["disagree_model_no_table_buy"],
        "n_free_tier_none_table": payload["n_free_tier_none_table"],
        "human_wave4_raw_p0": payload["human_core_wave4"]["raw_p0"],
        "human_wave4_raw_p100": payload["human_core_wave4"]["raw_p100"],
        "human_wave4_raw_p200": payload["human_core_wave4"]["raw_p200"],
        "human_wave4_item_agreement": payload["human_join_wave4"]["agreement_rate"],
        "human_wave4_item_n": payload["human_join_wave4"]["n"],
        "mean_pi_all": payload["mean_pi"]["all"],
        "mean_pi_free": payload["mean_pi"]["free"],
        "mean_pi_paid": payload["mean_pi"]["paid"],
        **{f"need_{k}": v for k, v in payload["need_dist"].items()},
        **{f"need_tier_{k}": v for k, v in payload["need_tier"].items()},
        **{f"six_wave4_{k}": v for k, v in six4.items() if not isinstance(v, (dict, list))},
    }
    if payload["human_core_wave3"] is not None:
        params_row["human_wave3_raw_p0"] = payload["human_core_wave3"]["raw_p0"]
        params_row["human_wave3_raw_p100"] = payload["human_core_wave3"]["raw_p100"]
        params_row["human_wave3_raw_p200"] = payload["human_core_wave3"]["raw_p200"]

    results = {
        "model": model,
        "arm": label,
        "in_sample": True,
        "n_subjects": n_subjects,
        "official_human_wave": "wave4/outcomes.jsonl",
        "human_reference_fixed": HUMAN,
        "generated_at": payload["generated_at"],
        "p0_core": core,
        "p0_table_core": table,
        "p0_agree": agree,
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
        "six_metrics_wave4": six4,
        "six_metrics_wave3": six3,
        "file_info": file_info,
        "checks": checks,
    }
    six_payload = {
        "model": model,
        "arm": label,
        "in_sample": True,
        "official_human_wave": "wave4/outcomes.jsonl",
        "definitions": {
            "matched_mean_tvd": "lower_better. Mean total variation distance across question_id slots after mapping replies onto the two held-out options.",
            "matched_mean_top1_acc": "higher_better. Mean, across question_id slots, of whether the group's modal option matches the human modal option. Ties hit if any mode is shared.",
            "individual_accuracy_micro": "higher_better. Fraction of (subject, question) pairs whose coded reply matches that person's held-out answer.",
            "individual_accuracy_macro": "higher_better. Unweighted mean of per-person accuracies.",
            "cross_person_pearson": "higher_better. Pearson correlation of person purchase rates on the shared 40 pricing questions. Lead with this correlation.",
            "cross_person_spearman": "higher_better. Spearman correlation of those same person purchase rates.",
            "glass_delta": "closer_to_zero. (mean model rates - mean human rates) / sample sd of human rates, ddof=1. Positive means the model over-purchases.",
            "sd_ratio": "closer_to_one. sample sd of model person rates / sample sd of human person rates, ddof=1. Below 1 means compressed between-person spread.",
            "mapping": "Official parsed [答案] (buy) mapped onto YES_OPTION/NO_OPTION before scoring.",
            "in_sample_note": "Locked 93 people; the π table was fit on these same people. Not out-of-sample.",
            "wave_note": "Default human wave is outcomes.jsonl = wave4. Wave3 is reported separately and is not the default table.",
        },
        "rows": [six4] + ([six3] if six3 is not None else []),
    }

    files = {
        f"{PREFIX}_summary.md": summary,
        f"{PREFIX}_results.json": json.dumps(results, ensure_ascii=False, indent=2) + "\n",
        f"{PREFIX}_six_metrics.json": json.dumps(six_payload, ensure_ascii=False, indent=2) + "\n",
        f"{PREFIX}_provenance.json": json.dumps(provenance, ensure_ascii=False, indent=2) + "\n",
    }
    for name, text in files.items():
        (worktree_dir / name).write_text(text, encoding="utf-8")
    write_csv(worktree_dir / f"{PREFIX}_params.csv", [params_row])
    if payload["disagree"]:
        write_csv(worktree_dir / f"{PREFIX}_table_disagreements.csv", payload["disagree"])
    else:
        write_csv(
            worktree_dir / f"{PREFIX}_table_disagreements.csv",
            [
                {
                    "subject_id": None,
                    "question_id": None,
                    "note": "no table_agree disagreements",
                }
            ],
        )
    if payload["free_tier_none_table"]:
        write_csv(worktree_dir / f"{PREFIX}_free_tier_none_table.csv", payload["free_tier_none_table"])

    for src in worktree_dir.iterdir():
        if src.is_file():
            (tmp_dir / src.name).write_bytes(src.read_bytes())
    return summary


def main() -> None:
    generated = now_shanghai()
    generated_s = generated.strftime("%Y-%m-%d %H:%M:%S %Z")
    if file_sha256(OFFICIAL_STATS_SCRIPT) != OFFICIAL_STATS_SHA:
        raise SystemExit(
            f"official stats script sha256 unexpected: {file_sha256(OFFICIAL_STATS_SCRIPT)}"
        )

    before = snapshot_protected()
    hash_errors = assert_protected_expected(before, "before")
    if hash_errors:
        raise SystemExit("protected-hash check failed before compute:\n" + "\n".join(hash_errors))

    gemini_front_meta = official.file_meta(GEMINI_FRONT)
    gemini_tail_meta = official.file_meta(GEMINI_TAIL)
    if gemini_front_meta["size"] != 2804112:
        raise SystemExit(f"gemini front size unexpected: {gemini_front_meta['size']}")

    subjects_93 = official.load_subject_ids(OFFICIAL_SAMPLE)
    if len(subjects_93) != 93:
        raise SystemExit(f"official sample.json has {len(subjects_93)} subjects, expected 93")
    subjects_set = set(subjects_93)

    lookup, triplet_meta = official.load_triplet_lookup(OFFICIAL_TRIPLETS, TRIPLETS_PROVENANCE)
    if triplet_meta["file_sha256"] != EXPECTED_PROTECTED["official_triplets"][1]:
        raise SystemExit(f"official triplets file sha unexpected: {triplet_meta['file_sha256']}")
    if triplet_meta["content_sha256"] != "5ab41b0772a5b26e5802a2236e0e9ae955b6cf2e4b4a72e963a36c53ca853433":
        raise SystemExit(f"official triplets content sha unexpected: {triplet_meta['content_sha256']}")

    wave4 = official.load_outcomes(subjects_set)
    wave4_ids = {str(r["subject_id"]) for r in wave4}
    if wave4_ids != subjects_set:
        raise SystemExit(
            f"wave4 coverage mismatch missing={len(subjects_set-wave4_ids)} extra={len(wave4_ids-subjects_set)}"
        )

    if file_sha256(WAVE3_CSV) != official.EXPECTED["wave3_csv"]:
        raise SystemExit(f"wave3 csv sha256 unexpected: {file_sha256(WAVE3_CSV)}")
    wave3 = official.load_wave3_outcomes(WAVE3_CSV, subjects_set)
    wave3_ids = {str(r["subject_id"]) for r in wave3}
    n_uncoded = official.load_wave3_outcomes.n_uncoded  # type: ignore[attr-defined]
    if wave3_ids != subjects_set:
        raise SystemExit(
            f"wave3 coverage mismatch missing={len(subjects_set-wave3_ids)} extra={len(wave3_ids-subjects_set)}"
        )
    if n_uncoded != 0:
        raise SystemExit(f"wave3 has uncoded values among the 93: {n_uncoded}")

    # --- required self-check: official deepseek-flash in-sample 93 ---
    deepseek_rows = official.load_and_attach(DEEPSEEK_P0, lookup, 3720, "deepseek-P0-insample93")
    deepseek_inv = official.response_inventory(deepseek_rows)
    if deepseek_inv["n_subjects"] != 93 or not deepseek_inv["all_40_questions"]:
        raise SystemExit(f"deepseek inventory unexpected: {deepseek_inv}")
    deepseek_block = official.compute_purchase_block(
        deepseek_rows,
        label="P0-insample93-deepseek-self-check",
        wave4_outcomes=wave4,
        wave3_outcomes=wave3,
    )
    published_results = json.loads(DEEPSEEK_P0_RESULTS.read_text(encoding="utf-8"))
    published_six_row = load_published_p0_six()
    purchase_check = self_check_deepseek_purchase(deepseek_block, published_results)
    six_check = self_check_deepseek_six(deepseek_block["six_wave4"]["flat"], published_six_row)

    oos100_check: dict[str, Any] | None = None
    oos100_error: str | None = None
    try:
        lookup_100, _meta100 = official.load_triplet_lookup(TRIPLETS_100, PROV_100)
        rows_100 = official.load_and_attach(DEEPSEEK_OOS100, lookup_100, 4000, "P0-oos100-self-check")
        subjects_100 = set(official.load_subject_ids(SAMPLE_100))
        wave4_100 = [r for r in official.load_outcomes(subjects_100) if str(r["subject_id"]) in subjects_100]
        wave3_100 = official.load_wave3_outcomes(WAVE3_CSV, subjects_100)
        block_100 = official.compute_purchase_block(
            rows_100,
            label="P0-oos100",
            wave4_outcomes=wave4_100,
            wave3_outcomes=wave3_100,
        )
        oos100_check = official.self_check_oos100(block_100)
    except SystemExit as exc:
        oos100_error = str(exc)

    self_check = {
        "deepseek_insample93_purchase": purchase_check,
        "deepseek_insample93_six_wave4": six_check,
        "oos100_optional": oos100_check,
        "oos100_optional_error": oos100_error,
        "deepseek_inventory": deepseek_inv,
    }
    if not purchase_check["ok"] or not six_check["ok"]:
        print(json.dumps(self_check, ensure_ascii=False, indent=2))
        raise SystemExit(
            "SELF-CHECK FAILED on official deepseek-flash in-sample 93. "
            "Stopping without writing gemini reports or changing metric definitions.\n"
            + "\n".join(purchase_check["mismatches"] + six_check["mismatches"])
        )

    # --- official gemini-3.8-flash in-sample 93, FRONT only ---
    gemini_rows = official.load_and_attach(GEMINI_FRONT, lookup, 3720, "gemini-3.8-flash-P0-insample93")
    gemini_inv = official.response_inventory(gemini_rows)
    if gemini_inv["n_subjects"] != 93 or not gemini_inv["all_40_questions"]:
        raise SystemExit(f"gemini inventory unexpected: {gemini_inv}")
    if set(official.get_pid(r) for r in gemini_rows) != subjects_set:
        raise SystemExit("gemini front subject_ids do not match official locked sample.json")
    if gemini_inv["n_parse_error"] != 0:
        # still compute, but record; official pipeline includes parse_error count
        pass

    gemini_block = official.compute_purchase_block(
        gemini_rows,
        label="P0-insample93",
        wave4_outcomes=wave4,
        wave3_outcomes=wave3,
    )
    gemini_block["generated_at"] = generated_s
    gemini_block["six_wave4"]["flat"]["in_sample"] = True
    if gemini_block["six_wave3"]:
        gemini_block["six_wave3"]["flat"]["in_sample"] = True

    file_info = {
        "gemini_front_responses": gemini_front_meta,
        "gemini_tail_responses_not_official": gemini_tail_meta,
        "official_sample": official.file_meta(OFFICIAL_SAMPLE),
        "official_triplets": triplet_meta,
        "outcomes_wave4": official.file_meta(OUTCOMES_PATH),
        "wave3_csv": official.file_meta(WAVE3_CSV),
        "official_stats_script": official.file_meta(OFFICIAL_STATS_SCRIPT),
        "this_script": official.file_meta(SCRIPT_PATH),
        "deepseek_p0_responses_selfcheck": official.file_meta(DEEPSEEK_P0),
    }
    checks = {
        "used_official_front_only": True,
        "did_not_use_tail_as_official": True,
        "n_rows": gemini_inv["n_rows"],
        "n_subjects": gemini_inv["n_subjects"],
        "all_40_questions": gemini_inv["all_40_questions"],
        "n_parse_error": gemini_inv["n_parse_error"],
        "n_unmapped_buy": gemini_inv["n_unmapped_buy"],
        "subjects_match_official_sample": True,
        "did_not_start_oos1965": True,
        "did_not_start_other_model": True,
        "did_not_overwrite_protected": True,
        "deepseek_insample93_self_check_ok": True,
        "oos100_optional_self_check_ok": bool(oos100_check and oos100_check.get("ok")) and oos100_error is None,
    }

    after_compute_before_write = snapshot_protected()
    mid_errors = compare_snapshots(before, after_compute_before_write)
    if mid_errors:
        raise SystemExit("protected files changed during compute, before write:\n" + "\n".join(mid_errors))

    provenance = {
        "generated_at": generated_s,
        "model": "gemini-3.8-flash",
        "arm": "P0-insample93",
        "in_sample": True,
        "skill_version": "P0",
        "official_human_wave": "wave4/outcomes.jsonl",
        "human_reference_fixed": HUMAN,
        "did_not_overwrite": [str(p) for p, _ in EXPECTED_PROTECTED.values()]
        + [str(GEMINI_FRONT), str(GEMINI_TAIL), str(OFFICIAL_STATS_SCRIPT)],
        "did_not_start": ["P0-oos1965", "any other model", "GLM", "T2"],
        "estimators": (
            "purchase rates: official arm_core/logit_block/raw_rate from dual_path_m0_stats + dual_path_t0_stats; "
            "six metrics: buy mapped to YES_OPTION/NO_OPTION, then popbench.evaluate.person.score_pricing_persons "
            "and arm_a_report._matched-style mean_tvd_by_item / match_option"
        ),
        "in_sample_note": "π estimated on the locked 93; this run is in-sample on those same 93 people.",
        "script_path": str(SCRIPT_PATH),
        "script_sha256": file_sha256(SCRIPT_PATH),
        "official_functions_script": str(OFFICIAL_STATS_SCRIPT),
        "official_functions_script_sha256": OFFICIAL_STATS_SHA,
        "protected_sha256_before": {k: v["sha256"] for k, v in before.items()},
        "protected_meta_before": before,
        "self_check": self_check,
        "output_dir_worktree": str(OUT_WORKTREE),
        "output_dir_tmp": str(OUT_TMP),
    }

    summary = write_reports(
        worktree_dir=OUT_WORKTREE,
        tmp_dir=OUT_TMP,
        model="gemini-3.8-flash",
        label="P0-insample93",
        n_subjects=93,
        payload=gemini_block,
        file_info=file_info,
        checks=checks,
        provenance=provenance,
    )

    after = snapshot_protected()
    after_errors = compare_snapshots(before, after)
    if after_errors:
        raise SystemExit("protected files changed after writing reports:\n" + "\n".join(after_errors))

    # append after-hash confirmation into provenance copies without touching protected files
    provenance["protected_sha256_after"] = {k: v["sha256"] for k, v in after.items()}
    provenance["protected_unchanged"] = True
    text = json.dumps(provenance, ensure_ascii=False, indent=2) + "\n"
    (OUT_WORKTREE / f"{PREFIX}_provenance.json").write_text(text, encoding="utf-8")
    (OUT_TMP / f"{PREFIX}_provenance.json").write_bytes((OUT_WORKTREE / f"{PREFIX}_provenance.json").read_bytes())

    final = snapshot_protected()
    final_errors = compare_snapshots(before, final)
    if final_errors:
        raise SystemExit("protected files changed after provenance update:\n" + "\n".join(final_errors))

    report_files = sorted(p.name for p in OUT_WORKTREE.iterdir() if p.is_file())
    result_dump = {
        "ok": True,
        "generated_at": generated_s,
        "self_check_ok": True,
        "protected_unchanged": True,
        "did_not_start_oos1965": True,
        "gemini_front": gemini_front_meta,
        "gemini_tail_not_official": gemini_tail_meta,
        "report_dirs": {"worktree": str(OUT_WORKTREE), "tmp": str(OUT_TMP), "files": report_files},
        "inventory": gemini_inv,
        "p0_core": gemini_block["oos_core"],
        "p0_table_core": gemini_block["oos_table_core"],
        "p0_agree": gemini_block["oos_agree"],
        "disagree_model_buy_table_no": gemini_block["disagree_model_buy_table_no"],
        "disagree_model_no_table_buy": gemini_block["disagree_model_no_table_buy"],
        "n_free_tier_none_table": gemini_block["n_free_tier_none_table"],
        "free_tier_none_table_subjects": gemini_block["free_tier_none_table_subjects"],
        "human_core_wave4": gemini_block["human_core_wave4"],
        "human_join_wave4": gemini_block["human_join_wave4"],
        "human_core_wave3_not_default": gemini_block["human_core_wave3"],
        "human_join_wave3_not_default": gemini_block["human_join_wave3"],
        "mean_pi": gemini_block["mean_pi"],
        "need_dist": gemini_block["need_dist"],
        "need_tier": gemini_block["need_tier"],
        "six_wave4": gemini_block["six_wave4"]["flat"],
        "six_wave3_not_default": gemini_block["six_wave3"]["flat"] if gemini_block["six_wave3"] else None,
        "self_check": self_check,
        "protected_before": before,
        "protected_after": final,
    }
    print(summary)
    print("===== MACHINE_RESULT_JSON =====")
    print(json.dumps(result_dump, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
