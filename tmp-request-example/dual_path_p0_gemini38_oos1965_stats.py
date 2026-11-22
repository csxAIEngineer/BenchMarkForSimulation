#!/usr/bin/env python3
"""Official Twin2K dual-path P0-oos1965 statistics for gemini-3.8-flash.

Imports official functions from dual_path_p0_oos1865_stats.py (sha256
04747ed3fef52f8b4686a28c3871fdae153d1a599b27ce21af8d61483110d579).
Writes only to new report directories. Does not overwrite protected files,
existing report directories, responses, caches, official sample/triplets,
or existing stats scripts. Does not start the next official model, GLM, or T2.
No git commit. No uv.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

WORKTREE = Path("/Users/shaneson/Github/BenchMarkForSimulation-dual-path")
sys.path.insert(0, str(WORKTREE / "tmp-request-example"))

import dual_path_p0_oos1865_stats as official  # noqa: E402
from dual_path_m0_stats import HUMAN, get_pid, load_jsonl  # noqa: E402
from dual_path_p0_stats import file_sha256, now_shanghai, pct  # noqa: E402
from dual_path_t0_stats import write_csv  # noqa: E402

SCRIPT_PATH = Path(__file__).resolve()
OFFICIAL_STATS_SCRIPT = WORKTREE / "tmp-request-example/dual_path_p0_oos1865_stats.py"
OFFICIAL_STATS_SHA = "04747ed3fef52f8b4686a28c3871fdae153d1a599b27ce21af8d61483110d579"

MODEL = "gemini-3.8-flash"
LABEL = "P0-oos1965"
N_SUBJECTS = 1965
N_ROWS = 78600
PREFIX = "dual_path_p0_gemini38_oos1965"

GEMINI_FRONT = WORKTREE / "outputs/simulate/gemini-3.8-flash__dual-path-P0-oos1965/twin2k_500/responses.jsonl"
GEMINI_FRONT_MANIFEST = WORKTREE / "outputs/simulate/gemini-3.8-flash__dual-path-P0-oos1965/twin2k_500/manifest.json"
GEMINI_TAIL = WORKTREE / "outputs/simulate/gemini-3.8-flash__dual-path-P0-oos1965-tail/twin2k_500/responses.jsonl"
GEMINI_TAIL_MANIFEST = WORKTREE / "outputs/simulate/gemini-3.8-flash__dual-path-P0-oos1965-tail/twin2k_500/manifest.json"
GEMINI_INSAMPLE = WORKTREE / "outputs/simulate/gemini-3.8-flash__dual-path-P0/twin2k_500/responses.jsonl"
GEMINI_INSAMPLE_TAIL = WORKTREE / "outputs/simulate/gemini-3.8-flash__dual-path-P0-tail/twin2k_500/responses.jsonl"

DEEPSEEK_P0 = WORKTREE / "outputs/simulate/deepseek-flash__dual-path-P0/twin2k_500/responses.jsonl"
DEEPSEEK_OOS100 = WORKTREE / "outputs/simulate/deepseek-flash__dual-path-P0-oos100/twin2k_500/responses.jsonl"
DEEPSEEK_OOS1865_FRONT = WORKTREE / "outputs/simulate/deepseek-flash__dual-path-P0-oos1865/twin2k_500/responses.jsonl"
DEEPSEEK_OOS1865_TAIL = WORKTREE / "outputs/simulate/deepseek-flash__dual-path-P0-oos1865-tail/twin2k_500/responses.jsonl"
DEEPSEEK_COMBINED_1965 = WORKTREE / "tmp-request-example/p0-oos1965/responses.jsonl"
DEEPSEEK_1965_SIX = WORKTREE / "tmp-request-example/dual-path-P0-oos1965-reports/dual_path_p0_oos1965_six_metrics.json"
DEEPSEEK_1965_RESULTS = WORKTREE / "tmp-request-example/dual-path-P0-oos1965-reports/dual_path_p0_oos1965_results.json"
GEMINI_INSAMPLE_SIX = WORKTREE / "tmp-request-example/dual-path-P0-gemini-3.8-flash-reports/dual_path_p0_gemini38_insample_six_metrics.json"

OFFICIAL_SAMPLE = WORKTREE / "outputs/prepro/twin2k_500/sample.json"
OFFICIAL_TRIPLETS = WORKTREE / "outputs/evaluate/triplets.parquet"
SAMPLE_1965 = WORKTREE / "tmp-request-example/p0-oos1965-prep/sample_p0_oos1965.json"
TAIL_SAMPLE_1965 = WORKTREE / "tmp-request-example/p0-oos1965-prep/sample_p0_oos1965_tail.json"
TRIPLETS_1965 = WORKTREE / "tmp-request-example/p0-oos1965-prep/triplets_p0_oos1965.parquet"
PROV_1965 = WORKTREE / "tmp-request-example/p0-oos1965-prep/provenance.json"
WAVE3_CSV = official.WAVE3_CSV
OUTCOMES_PATH = official.OUTCOMES_PATH

OUT_WORKTREE = WORKTREE / "tmp-request-example/dual-path-P0-gemini-3.8-flash-oos1965-reports"
OUT_TMP = Path("/tmp/dual-path-P0-gemini-3.8-flash-oos1965-reports")

EXPECTED_PROTECTED = {
    "official_sample": (OFFICIAL_SAMPLE, "abc05542a2672196a1f1a3e1d563404d08a92c96e87a7ca568a8bbb12689dbfd"),
    "official_triplets": (OFFICIAL_TRIPLETS, "a175daab268d7c442e55e97725aa794f1dd85e470325ea16f16e9aba559c0061"),
    "deepseek_P0_responses": (DEEPSEEK_P0, "c66804173eb8e06094196c43cc13282f105cb7fd3be01a9776670eedb29b1a15"),
    "deepseek_oos100_responses": (DEEPSEEK_OOS100, "4a3d273e2f9720af09423cf83b8c2a0215a738df8e22476267bd7aeceafb1709"),
    "deepseek_oos1865_front": (DEEPSEEK_OOS1865_FRONT, "8724c64837e25bf3994e59a1ed57b1f867d9aafea4357cf623090299f86a438f"),
    "deepseek_oos1865_tail": (DEEPSEEK_OOS1865_TAIL, "d6488e70e5c2de7e1f9a8ac4bee3e2c7f501289af9f33134a50ef7879536d0a5"),
    "deepseek_combined_1965": (DEEPSEEK_COMBINED_1965, "dc03cef633d1889a317f69edfba5416a0341066a9525902a29609a879426c86c"),
    "sample_1965": (SAMPLE_1965, "e636404b7d1abeebfde871b9e5a61dc9e9f2ccc286ee63c126e9738b95bd3715"),
    "tail_sample_1965": (TAIL_SAMPLE_1965, "36079a1272da71060443801c849217ec460a33ba5c9c2ad97212273927218242"),
    "triplets_1965": (TRIPLETS_1965, "28cd772487df94c088acf84830a4e4397a73eef2edb84a38a716ce354c2f2618"),
    "wave3_csv": (WAVE3_CSV, "dce038b89db61e8e2cadbd3c1daa2624e12521970994cbf3d9faf6cd248725e7"),
    "gemini_insample_front": (GEMINI_INSAMPLE, "ba4cd31e34f88d96a9e9232415f096eda2ec3d498888ca01c1425834c8c26e32"),
    "official_stats_script": (OFFICIAL_STATS_SCRIPT, OFFICIAL_STATS_SHA),
    "deepseek_1965_six": DEEPSEEK_1965_SIX,
    "deepseek_1965_results": DEEPSEEK_1965_RESULTS,
    "gemini_insample_six": GEMINI_INSAMPLE_SIX,
}

EXPECTED_TRIPLETS_CONTENT = "6c57a3ff1bbae3aa214941bb7cfb7788f666e4641d957040067f095ad62074d6"
EXPECTED_FRONT10 = ["1365", "238", "53", "1582", "582", "516", "472", "297", "1571", "217"]
EXPECTED_LAST10 = ["2046", "2047", "2048", "2049", "2050", "2051", "2053", "2056", "2057", "2058"]
SIX_COMPARE_KEYS = (
    "matched_mean_tvd",
    "matched_mean_top1_acc",
    "individual_accuracy_micro",
    "individual_accuracy_macro",
    "cross_person_pearson",
    "cross_person_spearman",
    "glass_delta",
    "sd_ratio",
    "n_complete_subjects",
    "n_incomplete_subjects",
    "n_scorable_pairs",
    "n_correct_pairs",
    "n_unmapped_model",
    "n_unmapped_human",
    "n_subjects",
    "n_questions",
)


def snapshot_protected() -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for key, spec in EXPECTED_PROTECTED.items():
        path = spec[0] if isinstance(spec, tuple) else spec
        if not path.is_file():
            raise SystemExit(f"required protected file missing: {key} {path}")
        out[key] = official.snapshot(path)
    out["gemini_front"] = official.snapshot(GEMINI_FRONT)
    out["gemini_front_manifest"] = official.snapshot(GEMINI_FRONT_MANIFEST)
    out["gemini_tail"] = official.snapshot(GEMINI_TAIL)
    return out


def assert_protected_expected(snaps: dict[str, dict[str, Any]], when: str) -> list[str]:
    errors: list[str] = []
    for key, spec in EXPECTED_PROTECTED.items():
        if not isinstance(spec, tuple) or len(spec) != 2:
            continue
        got = snaps[key]["sha256"]
        if got != spec[1]:
            errors.append(f"{when} {key}: {got} != {spec[1]}")
    return errors


def assert_unchanged(before: dict[str, dict[str, Any]], after: dict[str, dict[str, Any]]) -> list[str]:
    errors: list[str] = []
    for key, snap in before.items():
        if after[key]["sha256"] != snap["sha256"]:
            errors.append(f"changed after compute: {key}: {snap['sha256']} -> {after[key]['sha256']}")
    return errors


def compare_six(got: dict[str, Any], expected: dict[str, Any], label: str) -> list[str]:
    errors: list[str] = []
    for key in SIX_COMPARE_KEYS:
        if key not in expected:
            continue
        if got.get(key) != expected[key]:
            errors.append(f"{label}.{key}: got {got.get(key)!r} != published {expected[key]!r}")
    return errors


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
        f"# Twin2K 双路 P0 正式统计（{model}，概率表臂，样本外 {n_subjects} 人）",
        "",
        f"统计时间：{payload['generated_at']}。"
        "没有重跑模拟，没有调用模型 API，也没有改任何 cache、官方 responses、官方 sample.json 或官方 triplets。"
        "官方结果只用 front `responses.jsonl`；尾巴文件只做完整性核对，不作官方口径。"
        "没有启动下一个官方模型、GLM 或 T2。没有 git commit。",
        "",
        "## 口径",
        "",
        "这是对冻结 π 表的样本外测试：表内概率仍只用锁定的 93 人真人答案估计，"
        "这 1965 人没有参与填表，也没有用来重估 π。"
        "官方购买率一律用模型写出的 `[答案]` 解析后的 `buy`，即使与表不一致也计入；"
        "完整性包含 table_agree 为 false 或 table_prob 为 None 的行。"
        "官方六项指标先把解析后的 buy 映射到 YES_OPTION / NO_OPTION，再交给官方 option-matched 函数；"
        "TVD 是 40 个 question_id 槽位上 total variation distance 的均值（两选项时等于各题购买率绝对差的均值），"
        "不是总体 |p_model-p_human|。"
        "官方默认真人波次是 outcomes.jsonl = wave4；wave3 另行标注，不是默认表。"
        "官方真人参考点仍用固定值 p(0)=0.731、p(100)=0.381、p(200)=0.122、α≈1.00、β=−0.01486，不在这批人上重估。",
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
            "这是样本外对照。",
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
    six4["in_sample"] = False
    six3 = dict(payload["six_wave3"]["flat"]) if payload["six_wave3"] else None
    if six3 is not None:
        six3["in_sample"] = False

    params_row = {
        "model": model,
        "arm": label,
        "in_sample": False,
        "n_subjects": n_subjects,
        **{f"oos_{k}": v for k, v in core.items() if not isinstance(v, (dict, list))},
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
        "in_sample": False,
        "n_subjects": n_subjects,
        "official_human_wave": "wave4/outcomes.jsonl",
        "human_reference_fixed": HUMAN,
        "generated_at": payload["generated_at"],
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
        "six_metrics_wave4": six4,
        "six_metrics_wave3": six3,
        "file_info": file_info,
        "checks": checks,
    }
    six_payload = {
        "model": model,
        "arm": label,
        "in_sample": False,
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
            "mapping": "Official parsed [答案] (buy) is mapped onto YES_OPTION / NO_OPTION before scoring.",
            "complete_subject_policy": "Correlation, Glass, and SD ratio use only subjects with a coded 0/1 on every support question. Incomplete subjects stay in individual accuracy.",
            "oos_note": "π estimated on the locked 93 only; these 1965 people were not used to refill the table.",
            "wave_note": "Default human wave is outcomes.jsonl = wave4. Wave3 is reported separately and is not the default table.",
        },
        "rows": [six4] + ([six3] if six3 is not None else []),
    }

    files = {
        f"{PREFIX}_summary.md": summary,
        f"{PREFIX}_results.json": json.dumps(results, ensure_ascii=False, indent=2, default=str) + "\n",
        f"{PREFIX}_six_metrics.json": json.dumps(six_payload, ensure_ascii=False, indent=2, default=str) + "\n",
        f"{PREFIX}_provenance.json": json.dumps(provenance, ensure_ascii=False, indent=2, default=str) + "\n",
    }
    for name, text in files.items():
        (worktree_dir / name).write_text(text, encoding="utf-8")
    write_csv(worktree_dir / f"{PREFIX}_params.csv", [params_row])
    write_csv(worktree_dir / f"{PREFIX}_table_disagreements.csv", payload["disagree"] or [{"subject_id": None, "question_id": None, "note": "no table_agree disagreements"}])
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
        raise SystemExit(f"official stats script sha256 unexpected: {file_sha256(OFFICIAL_STATS_SCRIPT)}")

    before = snapshot_protected()
    hash_errors = assert_protected_expected(before, "before")
    if hash_errors:
        raise SystemExit("protected-hash check failed before compute:\n" + "\n".join(hash_errors))

    prov = json.loads(PROV_1965.read_text(encoding="utf-8"))
    if prov.get("content_sha256") != EXPECTED_TRIPLETS_CONTENT:
        raise SystemExit(f"1965 triplets content sha256 unexpected: {prov.get('content_sha256')}")
    if prov.get("file_sha256") != EXPECTED_PROTECTED["triplets_1965"][1]:
        raise SystemExit(f"1965 triplets file sha256 in provenance unexpected: {prov.get('file_sha256')}")

    ids_1965 = official.load_subject_ids(SAMPLE_1965)
    ids_93 = official.load_subject_ids(OFFICIAL_SAMPLE)
    if len(ids_1965) != 1965 or len(set(ids_1965)) != 1965:
        raise SystemExit(f"1965 sample is not 1965 unique ids: {len(ids_1965)} / {len(set(ids_1965))}")
    if len(ids_93) != 93 or len(set(ids_93)) != 93:
        raise SystemExit("locked sample is not 93 unique ids")
    if ids_1965[:10] != EXPECTED_FRONT10 or ids_1965[-10:] != EXPECTED_LAST10:
        raise SystemExit(f"1965 sample first/last 10 mismatch: {ids_1965[:10]} {ids_1965[-10:]}")
    overlap_93 = sorted(set(ids_1965) & set(ids_93))
    if overlap_93:
        raise SystemExit(f"1965 sample overlaps locked 93: {overlap_93[:10]}")

    front_manifest = json.loads(GEMINI_FRONT_MANIFEST.read_text(encoding="utf-8"))
    if front_manifest.get("n_subjects") != 1965 or front_manifest.get("n_questions") != 78600:
        raise SystemExit(f"front manifest unexpected: {front_manifest}")
    if front_manifest.get("model") != MODEL or front_manifest.get("skill_version") != "P0":
        raise SystemExit(f"front manifest model/skill unexpected: {front_manifest}")
    if front_manifest.get("arm") != "dual-path-table-P0-oos1965":
        raise SystemExit(f"front manifest arm unexpected: {front_manifest}")

    trip, trip_meta = official.load_triplet_lookup(TRIPLETS_1965, PROV_1965)
    if trip_meta["n_rows"] != 78600 or trip_meta["n_subjects"] != 1965:
        raise SystemExit(f"unexpected 1965 triplets shape: {trip_meta}")
    if trip_meta["file_sha256"] != EXPECTED_PROTECTED["triplets_1965"][1]:
        raise SystemExit(f"1965 triplets file sha after load unexpected: {trip_meta['file_sha256']}")
    if trip_meta["content_sha256"] != EXPECTED_TRIPLETS_CONTENT:
        raise SystemExit(f"1965 triplets content sha after load unexpected: {trip_meta['content_sha256']}")

    rows = official.load_and_attach(GEMINI_FRONT, trip, N_ROWS, "P0-oos1965-front")
    if {get_pid(r) for r in rows} != set(ids_1965):
        raise SystemExit("gemini front response subject ids do not match official 1965 sample exactly")
    inv = official.response_inventory(rows)
    if not inv["all_40_questions"] or inv["n_parse_error"] != 0 or inv["n_subjects"] != 1965:
        raise SystemExit(f"gemini front inventory unexpected: {inv}")

    tail_rows = load_jsonl(GEMINI_TAIL)
    tail_inv = official.response_inventory(tail_rows)
    tail_ids = {get_pid(r) for r in tail_rows}
    tail_ok = (
        len(tail_rows) == N_ROWS
        and tail_inv["n_subjects"] == 1965
        and tail_inv["n_parse_error"] == 0
        and tail_ids == set(ids_1965)
        and tail_inv["all_40_questions"]
    )
    if not tail_ok:
        raise SystemExit(f"tail backup sanity failed; refusing to proceed. inv={tail_inv} id_match={tail_ids==set(ids_1965)}")

    subjects_1965 = set(ids_1965)
    wave4 = official.load_outcomes(subjects_1965)
    if {str(r["subject_id"]) for r in wave4} != subjects_1965:
        missing = subjects_1965 - {str(r["subject_id"]) for r in wave4}
        extra = {str(r["subject_id"]) for r in wave4} - subjects_1965
        raise SystemExit(f"wave4 outcomes coverage mismatch missing={len(missing)} extra={len(extra)}")
    wave3 = official.load_wave3_outcomes(WAVE3_CSV, subjects_1965)
    wave3_ids = {str(r["subject_id"]) for r in wave3}
    if wave3_ids != subjects_1965:
        raise SystemExit(f"wave3 coverage mismatch: missing={len(subjects_1965-wave3_ids)} extra={len(wave3_ids-subjects_1965)}")
    if official.load_wave3_outcomes.n_uncoded != 0:  # type: ignore[attr-defined]
        raise SystemExit(f"wave3 has uncoded values: {official.load_wave3_outcomes.n_uncoded}")  # type: ignore[attr-defined]

    # Self-check: reproduce published deepseek-flash official 1965 wave4/wave3 exactly.
    ds_rows = official.load_and_attach(DEEPSEEK_COMBINED_1965, trip, N_ROWS, "deepseek-P0-oos1965-combined")
    if {get_pid(r) for r in ds_rows} != subjects_1965:
        raise SystemExit("deepseek combined 1965 ids do not match official 1965 sample")
    ds_block = official.compute_purchase_block(
        ds_rows, label="P0-oos1965", wave4_outcomes=wave4, wave3_outcomes=wave3
    )
    published = json.loads(DEEPSEEK_1965_SIX.read_text(encoding="utf-8"))
    pub_rows = {row["human_wave"]: row for row in published["rows"]}
    self_errors = []
    self_errors.extend(compare_six(ds_block["six_wave4"]["flat"], pub_rows["wave4/outcomes.jsonl"], "deepseek1965.wave4"))
    if ds_block["six_wave3"] is None:
        self_errors.append("deepseek1965.wave3 missing")
    else:
        self_errors.extend(compare_six(ds_block["six_wave3"]["flat"], pub_rows["wave3/wave1_3_response.csv"], "deepseek1965.wave3"))
    if self_errors:
        raise SystemExit("deepseek 1965 self-check failed:\n" + "\n".join(self_errors))

    gemini_block = official.compute_purchase_block(
        rows, label=LABEL, wave4_outcomes=wave4, wave3_outcomes=wave3
    )
    gemini_block["generated_at"] = generated_s
    gemini_block["six_wave4"]["flat"]["in_sample"] = False
    if gemini_block["six_wave3"] is not None:
        gemini_block["six_wave3"]["flat"]["in_sample"] = False

    self_check = {
        "ok": True,
        "official_functions_script_sha256": OFFICIAL_STATS_SHA,
        "deepseek_oos1965_wave4_and_wave3_reproduced_exactly": True,
        "wave3_uncoded": 0,
        "gemini_front_subjects": inv["n_subjects"],
        "gemini_front_rows": inv["n_rows"] if "n_rows" in inv else len(rows),
        "gemini_front_parse_errors": inv["n_parse_error"],
        "tail_sanity_ok": tail_ok,
    }

    file_info = {
        "front_responses": official.file_meta(GEMINI_FRONT),
        "front_manifest": official.file_meta(GEMINI_FRONT_MANIFEST),
        "tail_responses_sanity_only": official.file_meta(GEMINI_TAIL),
        "tail_manifest_sanity_only": official.file_meta(GEMINI_TAIL_MANIFEST),
        "sample_1965": official.file_meta(SAMPLE_1965),
        "triplets_1965": official.file_meta(TRIPLETS_1965),
        "outcomes_wave4": official.file_meta(OUTCOMES_PATH),
        "wave3_csv": official.file_meta(WAVE3_CSV),
    }
    checks = {
        "subjects_match_official_1965_sample": True,
        "overlap_with_locked93": overlap_93,
        "inventory": inv,
        "tail_sanity_ok": tail_ok,
        "tail_inventory": tail_inv,
        "front_manifest": front_manifest,
        "deepseek_1965_protocol_self_check": self_check,
    }
    provenance = {
        "model": MODEL,
        "arm": LABEL,
        "in_sample": False,
        "n_subjects": N_SUBJECTS,
        "n_questions": N_ROWS,
        "official_human_wave": "wave4/outcomes.jsonl",
        "generated_at": generated_s,
        "skill_version": "P0",
        "pi_table_frozen": True,
        "oos_note": "π estimated on the locked 93 only; these 1965 people were not used to refill the table.",
        "human_reference_fixed": HUMAN,
        "estimators": (
            "purchase rates: official arm_core/logit_block/raw_rate from dual_path_m0_stats + dual_path_t0_stats; "
            "six metrics: buy mapped to YES_OPTION/NO_OPTION, then official_six_metrics from dual_path_p0_oos1865_stats.py"
        ),
        "script_path": str(SCRIPT_PATH),
        "script_sha256": file_sha256(SCRIPT_PATH),
        "official_functions_script_sha256": OFFICIAL_STATS_SHA,
        "triplets_meta": trip_meta,
        "did_not_overwrite": [str(spec[0] if isinstance(spec, tuple) else spec) for spec in EXPECTED_PROTECTED.values()]
        + [
            str(GEMINI_FRONT),
            str(GEMINI_TAIL),
            str(GEMINI_INSAMPLE),
            str(OUT_WORKTREE.parent / "dual-path-P0-oos1965-reports"),
            str(OUT_WORKTREE.parent / "dual-path-P0-gemini-3.8-flash-reports"),
        ],
        "did_not_start": ["next official model", "GLM", "T2"],
        "protected_sha256_before": {k: v["sha256"] for k, v in before.items()},
        "self_check": self_check,
        "output_dir_worktree": str(OUT_WORKTREE),
        "output_dir_tmp": str(OUT_TMP),
    }

    write_reports(
        worktree_dir=OUT_WORKTREE,
        tmp_dir=OUT_TMP,
        model=MODEL,
        label=LABEL,
        n_subjects=N_SUBJECTS,
        payload=gemini_block,
        file_info=file_info,
        checks=checks,
        provenance=provenance,
    )

    after = snapshot_protected()
    after["gemini_front"] = official.snapshot(GEMINI_FRONT)
    after["gemini_front_manifest"] = official.snapshot(GEMINI_FRONT_MANIFEST)
    after["gemini_tail"] = official.snapshot(GEMINI_TAIL)
    changed = assert_unchanged(before, after)
    if changed:
        raise SystemExit("protected files changed after compute:\n" + "\n".join(changed))

    # Rewrite provenance with after hashes now that reports exist; do not touch protected files.
    provenance["protected_sha256_after"] = {k: v["sha256"] for k, v in after.items()}
    provenance["script_sha256"] = file_sha256(SCRIPT_PATH)
    text = json.dumps(provenance, indent=2, default=str, ensure_ascii=False) + "\n"
    (OUT_WORKTREE / f"{PREFIX}_provenance.json").write_text(text, encoding="utf-8")
    (OUT_TMP / f"{PREFIX}_provenance.json").write_bytes((OUT_WORKTREE / f"{PREFIX}_provenance.json").read_bytes())

    six4 = gemini_block["six_wave4"]["flat"]
    six3 = gemini_block["six_wave3"]["flat"] if gemini_block["six_wave3"] else None
    core = gemini_block["oos_core"]
    print(json.dumps({
        "ok": True,
        "self_check_ok": True,
        "generated_at": generated_s,
        "front_sha256": before["gemini_front"]["sha256"],
        "report_dirs": {"worktree": str(OUT_WORKTREE), "tmp": str(OUT_TMP)},
        "report_files": sorted(p.name for p in OUT_WORKTREE.iterdir() if p.is_file()),
        "six_wave4": {k: six4[k] for k in SIX_COMPARE_KEYS if k in six4},
        "six_wave3": {k: six3[k] for k in SIX_COMPARE_KEYS if k in six3} if six3 else None,
        "oos_core": {
            "raw_p0": core["raw_p0"],
            "raw_p0_buy": core["raw_p0_buy"],
            "raw_p0_n": core["raw_p0_n"],
            "raw_p100": core["raw_p100"],
            "raw_p100_buy": core["raw_p100_buy"],
            "raw_p100_n": core["raw_p100_n"],
            "raw_p200": core["raw_p200"],
            "raw_p200_buy": core["raw_p200_buy"],
            "raw_p200_n": core["raw_p200_n"],
            "alpha": core["alpha"],
            "beta": core["beta"],
            "beta_over_human_abs": core["beta_over_human_abs"],
            "n_mapped": core["n_mapped"],
            "n_unmapped": core["n_unmapped"],
        },
        "table_agree": gemini_block["oos_agree"],
        "need_dist": gemini_block["need_dist"],
        "human_wave4": {
            "raw_p0": gemini_block["human_core_wave4"]["raw_p0"],
            "raw_p100": gemini_block["human_core_wave4"]["raw_p100"],
            "raw_p200": gemini_block["human_core_wave4"]["raw_p200"],
        },
    }, ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    raise SystemExit(main())
