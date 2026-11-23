#!/usr/bin/env python3
"""Official Twin2K dual-path P0 in-sample 93 statistics for gemini-3.5-flash.

Imports official functions from dual_path_p0_oos1865_stats.py (sha256
04747ed3fef52f8b4686a28c3871fdae153d1a599b27ce21af8d61483110d579).
Does not overwrite protected files, existing report directories, or
existing stats scripts. Does not start the 1965 OOS run or any other model.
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
from dual_path_m0_stats import HUMAN, get_pid  # noqa: E402
from dual_path_p0_stats import file_sha256, now_shanghai, pct  # noqa: E402
from dual_path_t0_stats import write_csv  # noqa: E402

SCRIPT_PATH = Path(__file__).resolve()
OFFICIAL_STATS_SCRIPT = WORKTREE / "tmp-request-example/dual_path_p0_oos1865_stats.py"
OFFICIAL_STATS_SHA = "04747ed3fef52f8b4686a28c3871fdae153d1a599b27ce21af8d61483110d579"

MODEL = "gemini-3.5-flash"
LABEL = "P0-insample93"
N_SUBJECTS = 93
N_ROWS = 3720
PREFIX = "dual_path_p0_gemini35_insample"

GEMINI_FRONT = WORKTREE / "outputs/simulate/gemini-3.5-flash__dual-path-P0/twin2k_500/responses.jsonl"
GEMINI_FRONT_MANIFEST = WORKTREE / "outputs/simulate/gemini-3.5-flash__dual-path-P0/twin2k_500/manifest.json"
GEMINI_TAIL = WORKTREE / "outputs/simulate/gemini-3.5-flash__dual-path-P0-tail/twin2k_500/responses.jsonl"
GEMINI_TAIL_MANIFEST = WORKTREE / "outputs/simulate/gemini-3.5-flash__dual-path-P0-tail/twin2k_500/manifest.json"

GEMINI38_FRONT = WORKTREE / "outputs/simulate/gemini-3.8-flash__dual-path-P0/twin2k_500/responses.jsonl"
GEMINI38_OOS1965_FRONT = WORKTREE / "outputs/simulate/gemini-3.8-flash__dual-path-P0-oos1965/twin2k_500/responses.jsonl"

DEEPSEEK_P0 = WORKTREE / "outputs/simulate/deepseek-flash__dual-path-P0/twin2k_500/responses.jsonl"
DEEPSEEK_OOS100 = WORKTREE / "outputs/simulate/deepseek-flash__dual-path-P0-oos100/twin2k_500/responses.jsonl"
DEEPSEEK_OOS1865_FRONT = WORKTREE / "outputs/simulate/deepseek-flash__dual-path-P0-oos1865/twin2k_500/responses.jsonl"
DEEPSEEK_OOS1865_TAIL = WORKTREE / "outputs/simulate/deepseek-flash__dual-path-P0-oos1865-tail/twin2k_500/responses.jsonl"
DEEPSEEK_COMBINED_1965 = WORKTREE / "tmp-request-example/p0-oos1965/responses.jsonl"
COMBINED_1965_TMP = Path("/tmp/p0-oos1965/responses.jsonl")
DEEPSEEK_1965_SIX = WORKTREE / "tmp-request-example/dual-path-P0-oos1965-reports/dual_path_p0_oos1965_six_metrics.json"
DEEPSEEK_1965_RESULTS = WORKTREE / "tmp-request-example/dual-path-P0-oos1965-reports/dual_path_p0_oos1965_results.json"

OFFICIAL_SAMPLE = WORKTREE / "outputs/prepro/twin2k_500/sample.json"
OFFICIAL_TRIPLETS = WORKTREE / "outputs/evaluate/triplets.parquet"
TRIPLETS_PROVENANCE = WORKTREE / "outputs/evaluate/triplets_sha256.json"
LEFTOVER_SAMPLE = WORKTREE / "tmp-request-example/p0-oos1865/sample_p0_oos1865.json"
LEFTOVER_TRIPLETS = WORKTREE / "tmp-request-example/p0-oos1865/triplets_p0_oos1865.parquet"
SAMPLE_1965 = WORKTREE / "tmp-request-example/p0-oos1965-prep/sample_p0_oos1965.json"
TRIPLETS_1965 = WORKTREE / "tmp-request-example/p0-oos1965-prep/triplets_p0_oos1965.parquet"
PROV_1965 = WORKTREE / "tmp-request-example/p0-oos1965-prep/provenance.json"
WAVE3_CSV = official.WAVE3_CSV
OUTCOMES_PATH = official.OUTCOMES_PATH

OUT_WORKTREE = WORKTREE / "tmp-request-example/dual-path-P0-gemini-3.5-flash-reports"
OUT_TMP = Path("/tmp/dual-path-P0-gemini-3.5-flash-reports")

EXPECTED_FRONT_SHA = "7e3f80aef3e29b9800666be7c5a2ceea1ddf77f3c463ab8c3fc46432b2a4dad6"
EXPECTED_FRONT_SIZE = 2671019
EXPECTED_TRIPLETS_CONTENT_93 = "5ab41b0772a5b26e5802a2236e0e9ae955b6cf2e4b4a72e963a36c53ca853433"
EXPECTED_TRIPLETS_CONTENT_1965 = "6c57a3ff1bbae3aa214941bb7cfb7788f666e4641d957040067f095ad62074d6"
EXPECTED_FRONT10_1965 = ["1365", "238", "53", "1582", "582", "516", "472", "297", "1571", "217"]
EXPECTED_LAST10_1965 = ["2046", "2047", "2048", "2049", "2050", "2051", "2053", "2056", "2057", "2058"]

EXPECTED_PROTECTED = {
    "official_sample": (OFFICIAL_SAMPLE, "abc05542a2672196a1f1a3e1d563404d08a92c96e87a7ca568a8bbb12689dbfd"),
    "official_triplets": (OFFICIAL_TRIPLETS, "a175daab268d7c442e55e97725aa794f1dd85e470325ea16f16e9aba559c0061"),
    "deepseek_P0_responses": (DEEPSEEK_P0, "c66804173eb8e06094196c43cc13282f105cb7fd3be01a9776670eedb29b1a15"),
    "deepseek_oos100_responses": (DEEPSEEK_OOS100, "4a3d273e2f9720af09423cf83b8c2a0215a738df8e22476267bd7aeceafb1709"),
    "deepseek_oos1865_front": (DEEPSEEK_OOS1865_FRONT, "8724c64837e25bf3994e59a1ed57b1f867d9aafea4357cf623090299f86a438f"),
    "deepseek_oos1865_tail": (DEEPSEEK_OOS1865_TAIL, "d6488e70e5c2de7e1f9a8ac4bee3e2c7f501289af9f33134a50ef7879536d0a5"),
    "leftover_sample_1865": (LEFTOVER_SAMPLE, "27d1c32421082f23c69e7e1ee3facbaad6d3240bc081e1091ab264a863c9ec08"),
    "leftover_triplets_1865": (LEFTOVER_TRIPLETS, "18c3cc5b07e74befe9b0be4c0462749c4d77d95307f2680ae2901f2507310a0a"),
    "combined_1965_worktree": (DEEPSEEK_COMBINED_1965, "dc03cef633d1889a317f69edfba5416a0341066a9525902a29609a879426c86c"),
    "combined_1965_tmp": (COMBINED_1965_TMP, "dc03cef633d1889a317f69edfba5416a0341066a9525902a29609a879426c86c"),
    "gemini38_insample_front": (GEMINI38_FRONT, "ba4cd31e34f88d96a9e9232415f096eda2ec3d498888ca01c1425834c8c26e32"),
    "gemini38_oos1965_front": (GEMINI38_OOS1965_FRONT, "1eb7e5d9bfab9da6cff757392c1e09f21374adc15c7559ae0e4505d286c39329"),
    "official_stats_script": (OFFICIAL_STATS_SCRIPT, OFFICIAL_STATS_SHA),
    "wave3_csv": (WAVE3_CSV, "dce038b89db61e8e2cadbd3c1daa2624e12521970994cbf3d9faf6cd248725e7"),
    "sample_1965": (SAMPLE_1965, "e636404b7d1abeebfde871b9e5a61dc9e9f2ccc286ee63c126e9738b95bd3715"),
    "triplets_1965": (TRIPLETS_1965, "28cd772487df94c088acf84830a4e4397a73eef2edb84a38a716ce354c2f2618"),
}

# Task-listed published deepseek combined 1965 official six metrics (exact).
PUBLISHED_DEEPSEEK_1965_WAVE4 = {
    "matched_mean_tvd": 0.022137404580152675,
    "matched_mean_top1_acc": 1.0,
    "individual_accuracy_micro": 0.6085241730279898,
    "n_correct_pairs": 47830,
    "n_scorable_pairs": 78600,
    "cross_person_pearson": 0.1023339722380688,
    "glass_delta": -0.12247292056626885,
    "sd_ratio": 0.5138479931717846,
    "n_complete_subjects": 1965,
    "n_incomplete_subjects": 0,
}

PUBLISHED_DEEPSEEK_1965_WAVE3 = {
    "matched_mean_tvd": 0.015343511450381684,
    "matched_mean_top1_acc": 1.0,
    "individual_accuracy_micro": 0.6116539440203562,
    "n_correct_pairs": 48076,
    "n_scorable_pairs": 78600,
    "glass_delta": -0.059727786198243364,
}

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
    "n_parse_error_pairs",
    "n_items_tvd",
    "n_items_top1",
    "mapped_from_buy",
)

PROTECTED_REPORT_DIRS = [
    WORKTREE / "tmp-request-example/dual-path-P0-reports",
    WORKTREE / "tmp-request-example/dual-path-P0-oos100-reports",
    WORKTREE / "tmp-request-example/dual-path-P0-oos1865-reports",
    WORKTREE / "tmp-request-example/dual-path-P0-oos1965-reports",
    WORKTREE / "tmp-request-example/dual-path-P0-gemini-3.8-flash-reports",
    WORKTREE / "tmp-request-example/dual-path-P0-gemini-3.8-flash-oos1965-reports",
]


def snapshot_protected() -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for label, (path, expected) in EXPECTED_PROTECTED.items():
        info = official.snapshot(path)
        info["expected_sha256"] = expected
        info["sha_match_expected"] = info["sha256"] == expected
        out[label] = info
    out["gemini35_front_responses"] = official.snapshot(GEMINI_FRONT)
    out["gemini35_front_manifest"] = official.snapshot(GEMINI_FRONT_MANIFEST)
    out["gemini35_tail_responses"] = official.snapshot(GEMINI_TAIL)
    if GEMINI_TAIL_MANIFEST.is_file():
        out["gemini35_tail_manifest"] = official.snapshot(GEMINI_TAIL_MANIFEST)
    out["deepseek_1965_six"] = official.snapshot(DEEPSEEK_1965_SIX)
    out["deepseek_1965_results"] = official.snapshot(DEEPSEEK_1965_RESULTS)
    return out


def snapshot_report_dirs() -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for directory in PROTECTED_REPORT_DIRS:
        files: dict[str, Any] = {}
        for path in sorted(directory.rglob("*")):
            if path.is_file():
                files[str(path.relative_to(directory))] = official.snapshot(path)
        out[str(directory)] = files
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
        if label not in after:
            errors.append(f"protected snapshot missing after compute: {label}")
            continue
        b, a = before[label], after[label]
        for key in ("sha256", "size", "mtime_epoch"):
            if b[key] != a[key]:
                errors.append(
                    f"protected file changed ({label}.{key}): before={b[key]!r} after={a[key]!r} path={b['path']}"
                )
    return errors


def compare_report_dirs(before: dict[str, dict[str, Any]], after: dict[str, dict[str, Any]]) -> list[str]:
    errors: list[str] = []
    if before.keys() != after.keys():
        errors.append(f"protected report dirs changed: {sorted(before)} -> {sorted(after)}")
        return errors
    for directory, bfiles in before.items():
        afiles = after[directory]
        if bfiles.keys() != afiles.keys():
            errors.append(
                f"protected report dir file set changed ({directory}): "
                f"{sorted(set(bfiles) ^ set(afiles))}"
            )
            continue
        for name, b in bfiles.items():
            a = afiles[name]
            for key in ("sha256", "size", "mtime_epoch"):
                if b[key] != a[key]:
                    errors.append(
                        f"protected report changed ({directory}/{name}.{key}): "
                        f"before={b[key]!r} after={a[key]!r}"
                    )
    return errors


def compare_six(got: dict[str, Any], expected: dict[str, Any], label: str) -> list[str]:
    errors: list[str] = []
    for key in SIX_COMPARE_KEYS:
        if key not in expected:
            continue
        if got.get(key) != expected[key]:
            errors.append(f"{label}.{key}: got {got.get(key)!r} != published {expected[key]!r}")
    return errors


def compare_published_constants(got: dict[str, Any], expected: dict[str, Any], label: str) -> list[str]:
    errors: list[str] = []
    for key, value in expected.items():
        if got.get(key) != value:
            errors.append(f"{label}.{key}: got {got.get(key)!r} != constant {value!r}")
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
    before_reports = snapshot_report_dirs()
    hash_errors = assert_protected_expected(before, "before")
    if hash_errors:
        raise SystemExit("protected-hash check failed before compute:\n" + "\n".join(hash_errors))

    gemini_front_meta = official.file_meta(GEMINI_FRONT)
    gemini_tail_meta = official.file_meta(GEMINI_TAIL)
    if gemini_front_meta["size"] != EXPECTED_FRONT_SIZE:
        raise SystemExit(f"gemini-3.5 front size unexpected: {gemini_front_meta['size']}")
    if gemini_front_meta["sha256"] != EXPECTED_FRONT_SHA:
        raise SystemExit(
            f"gemini-3.5 front sha256 unexpected: {gemini_front_meta['sha256']}"
        )

    front_manifest = json.loads(GEMINI_FRONT_MANIFEST.read_text(encoding="utf-8"))
    if front_manifest.get("model") != MODEL:
        raise SystemExit(f"front manifest model unexpected: {front_manifest}")
    if front_manifest.get("skill_version") != "P0":
        raise SystemExit(f"front manifest skill_version unexpected: {front_manifest}")
    if front_manifest.get("arm") != "dual-path-table-P0":
        raise SystemExit(f"front manifest arm unexpected: {front_manifest}")
    if front_manifest.get("n_subjects") != N_SUBJECTS or front_manifest.get("n_questions") != N_ROWS:
        raise SystemExit(f"front manifest counts unexpected: {front_manifest}")

    subjects_93 = official.load_subject_ids(OFFICIAL_SAMPLE)
    if len(subjects_93) != 93 or len(set(subjects_93)) != 93:
        raise SystemExit(f"official sample.json has {len(subjects_93)} subjects, expected 93 unique")
    subjects_set = set(subjects_93)

    lookup, triplet_meta = official.load_triplet_lookup(OFFICIAL_TRIPLETS, TRIPLETS_PROVENANCE)
    if triplet_meta["file_sha256"] != EXPECTED_PROTECTED["official_triplets"][1]:
        raise SystemExit(f"official triplets file sha unexpected: {triplet_meta['file_sha256']}")
    if triplet_meta["content_sha256"] != EXPECTED_TRIPLETS_CONTENT_93:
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
    n_uncoded_93 = official.load_wave3_outcomes.n_uncoded  # type: ignore[attr-defined]
    if wave3_ids != subjects_set:
        raise SystemExit(
            f"wave3 coverage mismatch missing={len(subjects_set-wave3_ids)} extra={len(wave3_ids-subjects_set)}"
        )
    if n_uncoded_93 != 0:
        raise SystemExit(f"wave3 has uncoded values among the 93: {n_uncoded_93}")

    # --- required self-check: published deepseek-flash combined 1965 wave4 and wave3 ---
    ids_1965 = official.load_subject_ids(SAMPLE_1965)
    if len(ids_1965) != 1965 or len(set(ids_1965)) != 1965:
        raise SystemExit(f"1965 sample is not 1965 unique ids: {len(ids_1965)} / {len(set(ids_1965))}")
    if ids_1965[:10] != EXPECTED_FRONT10_1965 or ids_1965[-10:] != EXPECTED_LAST10_1965:
        raise SystemExit(f"1965 sample first/last 10 mismatch: {ids_1965[:10]} {ids_1965[-10:]}")
    overlap_93 = sorted(set(ids_1965) & subjects_set)
    if overlap_93:
        raise SystemExit(f"1965 sample overlaps locked 93: {overlap_93[:10]}")

    prov_1965 = json.loads(PROV_1965.read_text(encoding="utf-8"))
    if prov_1965.get("content_sha256") != EXPECTED_TRIPLETS_CONTENT_1965:
        raise SystemExit(f"1965 triplets content sha256 unexpected: {prov_1965.get('content_sha256')}")
    if prov_1965.get("file_sha256") != EXPECTED_PROTECTED["triplets_1965"][1]:
        raise SystemExit(f"1965 triplets file sha256 in provenance unexpected: {prov_1965.get('file_sha256')}")

    lookup_1965, trip_meta_1965 = official.load_triplet_lookup(TRIPLETS_1965, PROV_1965)
    if trip_meta_1965["n_rows"] != 78600 or trip_meta_1965["n_subjects"] != 1965:
        raise SystemExit(f"unexpected 1965 triplets shape: {trip_meta_1965}")
    if trip_meta_1965["file_sha256"] != EXPECTED_PROTECTED["triplets_1965"][1]:
        raise SystemExit(f"1965 triplets file sha after load unexpected: {trip_meta_1965['file_sha256']}")
    if trip_meta_1965["content_sha256"] != EXPECTED_TRIPLETS_CONTENT_1965:
        raise SystemExit(f"1965 triplets content sha after load unexpected: {trip_meta_1965['content_sha256']}")

    subjects_1965 = set(ids_1965)
    wave4_1965 = official.load_outcomes(subjects_1965)
    if {str(r["subject_id"]) for r in wave4_1965} != subjects_1965:
        missing = subjects_1965 - {str(r["subject_id"]) for r in wave4_1965}
        extra = {str(r["subject_id"]) for r in wave4_1965} - subjects_1965
        raise SystemExit(f"wave4 1965 outcomes coverage mismatch missing={len(missing)} extra={len(extra)}")
    wave3_1965 = official.load_wave3_outcomes(WAVE3_CSV, subjects_1965)
    wave3_1965_ids = {str(r["subject_id"]) for r in wave3_1965}
    n_uncoded_1965 = official.load_wave3_outcomes.n_uncoded  # type: ignore[attr-defined]
    if wave3_1965_ids != subjects_1965:
        raise SystemExit(
            f"wave3 1965 coverage mismatch missing={len(subjects_1965-wave3_1965_ids)} extra={len(wave3_1965_ids-subjects_1965)}"
        )
    if n_uncoded_1965 != 0:
        raise SystemExit(f"wave3 has uncoded values among the 1965: {n_uncoded_1965}")

    ds_rows = official.load_and_attach(
        DEEPSEEK_COMBINED_1965, lookup_1965, 78600, "deepseek-P0-oos1965-combined"
    )
    if {get_pid(r) for r in ds_rows} != subjects_1965:
        raise SystemExit("deepseek combined 1965 ids do not match official 1965 sample")
    ds_block = official.compute_purchase_block(
        ds_rows, label="P0-oos1965", wave4_outcomes=wave4_1965, wave3_outcomes=wave3_1965
    )
    published = json.loads(DEEPSEEK_1965_SIX.read_text(encoding="utf-8"))
    pub_rows = {row["human_wave"]: row for row in published["rows"]}
    self_errors: list[str] = []
    if "wave4/outcomes.jsonl" not in pub_rows:
        self_errors.append("published deepseek 1965 six-metrics file missing wave4 row")
    else:
        self_errors.extend(
            compare_six(ds_block["six_wave4"]["flat"], pub_rows["wave4/outcomes.jsonl"], "deepseek1965.wave4.file")
        )
        self_errors.extend(
            compare_published_constants(
                ds_block["six_wave4"]["flat"], PUBLISHED_DEEPSEEK_1965_WAVE4, "deepseek1965.wave4.constant"
            )
        )
    if ds_block["six_wave3"] is None:
        self_errors.append("deepseek1965.wave3 missing")
    elif "wave3/wave1_3_response.csv" not in pub_rows:
        self_errors.append("published deepseek 1965 six-metrics file missing wave3 row")
    else:
        self_errors.extend(
            compare_six(ds_block["six_wave3"]["flat"], pub_rows["wave3/wave1_3_response.csv"], "deepseek1965.wave3.file")
        )
        self_errors.extend(
            compare_published_constants(
                ds_block["six_wave3"]["flat"], PUBLISHED_DEEPSEEK_1965_WAVE3, "deepseek1965.wave3.constant"
            )
        )
    if self_errors:
        raise SystemExit("deepseek 1965 self-check failed:\n" + "\n".join(self_errors))

    mid_after_self = snapshot_protected()
    mid_report_after_self = snapshot_report_dirs()
    mid_self_errors = compare_snapshots(before, mid_after_self) + compare_report_dirs(before_reports, mid_report_after_self)
    if mid_self_errors:
        raise SystemExit(
            "protected files changed during deepseek 1965 self-check, before gemini scoring:\n"
            + "\n".join(mid_self_errors)
        )

    # --- official gemini-3.5-flash in-sample 93, FRONT only ---
    gemini_rows = official.load_and_attach(GEMINI_FRONT, lookup, N_ROWS, "gemini-3.5-flash-P0-insample93")
    gemini_inv = official.response_inventory(gemini_rows)
    if gemini_inv["n_subjects"] != 93 or not gemini_inv["all_40_questions"] or gemini_inv["n_rows"] != N_ROWS:
        raise SystemExit(f"gemini-3.5 inventory unexpected: {gemini_inv}")
    if {get_pid(r) for r in gemini_rows} != subjects_set:
        raise SystemExit("gemini-3.5 front subject_ids do not match official locked sample.json")
    skill_versions = {row.get("skill_version") for row in gemini_rows}
    if skill_versions != {"P0"}:
        raise SystemExit(f"gemini-3.5 skill_version unexpected: {skill_versions}")
    models = {row.get("model") for row in gemini_rows}
    if models != {MODEL}:
        raise SystemExit(f"gemini-3.5 model field unexpected: {models}")
    if gemini_inv["n_parse_error"] != 0:
        pass  # recorded in inventory and report; official pipeline still scores

    gemini_block = official.compute_purchase_block(
        gemini_rows,
        label=LABEL,
        wave4_outcomes=wave4,
        wave3_outcomes=wave3,
    )
    gemini_block["generated_at"] = generated_s
    gemini_block["six_wave4"]["flat"]["in_sample"] = True
    if gemini_block["six_wave3"]:
        gemini_block["six_wave3"]["flat"]["in_sample"] = True

    self_check = {
        "ok": True,
        "official_functions_script_sha256": OFFICIAL_STATS_SHA,
        "deepseek_oos1965_wave4_and_wave3_reproduced_exactly": True,
        "wave3_uncoded_93": n_uncoded_93,
        "wave3_uncoded_1965": n_uncoded_1965,
        "gemini_front_subjects": gemini_inv["n_subjects"],
        "gemini_front_rows": gemini_inv["n_rows"],
        "gemini_front_parse_errors": gemini_inv["n_parse_error"],
        "gemini_front_sha256": gemini_front_meta["sha256"],
        "used_official_front_only": True,
    }

    file_info = {
        "gemini_front_responses": gemini_front_meta,
        "gemini_front_manifest": official.file_meta(GEMINI_FRONT_MANIFEST),
        "gemini_tail_responses_not_official": gemini_tail_meta,
        "official_sample": official.file_meta(OFFICIAL_SAMPLE),
        "official_triplets": triplet_meta,
        "outcomes_wave4": official.file_meta(OUTCOMES_PATH),
        "wave3_csv": official.file_meta(WAVE3_CSV),
        "official_stats_script": official.file_meta(OFFICIAL_STATS_SCRIPT),
        "this_script": official.file_meta(SCRIPT_PATH),
        "deepseek_combined_1965_selfcheck": official.file_meta(DEEPSEEK_COMBINED_1965),
    }
    checks = {
        "used_official_front_only": True,
        "did_not_use_tail_as_official": True,
        "n_rows": gemini_inv["n_rows"],
        "n_subjects": gemini_inv["n_subjects"],
        "all_40_questions": gemini_inv["all_40_questions"],
        "n_parse_error": gemini_inv["n_parse_error"],
        "n_unmapped_buy": gemini_inv["n_unmapped_buy"],
        "skill_version": "P0",
        "arm": "dual-path-table-P0",
        "model": MODEL,
        "subjects_match_official_sample": True,
        "did_not_start_oos1965": True,
        "did_not_start_other_model": True,
        "did_not_overwrite_protected": True,
        "deepseek_combined_1965_self_check_ok": True,
        "front_manifest": front_manifest,
        "inventory": gemini_inv,
    }

    after_compute_before_write = snapshot_protected()
    after_reports_before_write = snapshot_report_dirs()
    mid_errors = compare_snapshots(before, after_compute_before_write) + compare_report_dirs(
        before_reports, after_reports_before_write
    )
    if mid_errors:
        raise SystemExit("protected files changed during compute, before write:\n" + "\n".join(mid_errors))

    if OUT_WORKTREE.exists() and any(OUT_WORKTREE.iterdir()):
        raise SystemExit(f"{OUT_WORKTREE} already has files; refusing to overwrite")
    if OUT_TMP.exists() and any(OUT_TMP.iterdir()):
        raise SystemExit(f"{OUT_TMP} already has files; refusing to overwrite")

    provenance = {
        "generated_at": generated_s,
        "model": MODEL,
        "arm": LABEL,
        "simulate_arm": "dual-path-table-P0",
        "in_sample": True,
        "skill_version": "P0",
        "official_human_wave": "wave4/outcomes.jsonl",
        "human_reference_fixed": HUMAN,
        "did_not_overwrite": [str(p) for p, _ in EXPECTED_PROTECTED.values()]
        + [str(GEMINI_FRONT), str(GEMINI_TAIL), str(GEMINI_FRONT_MANIFEST), str(OFFICIAL_STATS_SCRIPT)]
        + [str(d) for d in PROTECTED_REPORT_DIRS],
        "did_not_start": ["P0-oos1965", "any other model", "GLM", "T2"],
        "estimators": (
            "purchase rates: official arm_core/logit_block/raw_rate from dual_path_m0_stats + dual_path_t0_stats; "
            "six metrics: buy mapped to YES_OPTION/NO_OPTION, then official_six_metrics from dual_path_p0_oos1865_stats.py"
        ),
        "in_sample_note": "π estimated on the locked 93; this run is in-sample on those same 93 people.",
        "script_path": str(SCRIPT_PATH),
        "script_sha256": file_sha256(SCRIPT_PATH),
        "official_functions_script": str(OFFICIAL_STATS_SCRIPT),
        "official_functions_script_sha256": OFFICIAL_STATS_SHA,
        "official_front_sha256": gemini_front_meta["sha256"],
        "protected_sha256_before": {k: v["sha256"] for k, v in before.items()},
        "protected_meta_before": before,
        "self_check": self_check,
        "output_dir_worktree": str(OUT_WORKTREE),
        "output_dir_tmp": str(OUT_TMP),
    }

    summary = write_reports(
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
    after_reports = snapshot_report_dirs()
    after_errors = compare_snapshots(before, after) + compare_report_dirs(before_reports, after_reports)
    if after_errors:
        raise SystemExit("protected files changed after writing reports:\n" + "\n".join(after_errors))

    provenance["protected_sha256_after"] = {k: v["sha256"] for k, v in after.items()}
    provenance["protected_unchanged"] = True
    provenance["script_sha256"] = file_sha256(SCRIPT_PATH)
    text = json.dumps(provenance, ensure_ascii=False, indent=2) + "\n"
    (OUT_WORKTREE / f"{PREFIX}_provenance.json").write_text(text, encoding="utf-8")
    (OUT_TMP / f"{PREFIX}_provenance.json").write_bytes((OUT_WORKTREE / f"{PREFIX}_provenance.json").read_bytes())

    final = snapshot_protected()
    final_reports = snapshot_report_dirs()
    final_errors = compare_snapshots(before, final) + compare_report_dirs(before_reports, final_reports)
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
        "front_manifest": front_manifest,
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
        "protected_before": {k: v["sha256"] for k, v in before.items()},
        "protected_after": {k: v["sha256"] for k, v in final.items()},
        "script_path": str(SCRIPT_PATH),
        "script_sha256": file_sha256(SCRIPT_PATH),
    }
    print(summary)
    print("===== MACHINE_RESULT_JSON =====")
    print(json.dumps(result_dump, ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    main()
