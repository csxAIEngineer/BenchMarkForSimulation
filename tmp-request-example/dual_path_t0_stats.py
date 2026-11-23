#!/usr/bin/env python3
"""Official Twin2K dual-path T0 (lookup-table skill) statistics for deepseek-flash only.

Reuses official M0 helpers and estimators without editing the M0 script in place.
Does not rewrite simulation outputs, caches, or responses.jsonl.
Does not overwrite /tmp/dual-path-reports.
Does not call the model API or start any other arm.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import shutil
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

# Import official M0 helpers from a copy; do not edit that file.
SCRIPT_DIR = Path(__file__).resolve().parent
WORKTREE_SRC = Path("/Users/shaneson/Github/BenchMarkForSimulation-dual-path/src")
# Prefer the official worktree popbench over any other editable install in the venv.
if str(WORKTREE_SRC) not in sys.path:
    sys.path.insert(0, str(WORKTREE_SRC))
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import dual_path_m0_stats as m0
from dual_path_m0_stats import (
    BOOT_REPS,
    BOOT_SEED,
    HUMAN,
    STRATA,
    STRATA_LABELS,
    attach_triplets,
    cluster_bootstrap_slope,
    dual_mapped,
    get_pid,
    is_free,
    load_jsonl,
    load_triplets,
    logit_block,
    ols_need_on_x,
    parse_baseline_buy,
    pct,
    pearson,
    person_rates,
    raw_rate,
    sample_sd,
)

SHANGHAI = ZoneInfo("Asia/Shanghai")
MODEL = "deepseek-flash"
WORKTREE = Path("/Users/shaneson/Github/BenchMarkForSimulation-dual-path")
OUT_DIR = Path("/tmp/dual-path-T0-reports")
WORKTREE_COPY = WORKTREE / "tmp-request-example/dual-path-T0-reports"
OFFICIAL_M0_DIR = Path("/tmp/dual-path-reports")

T0_PATH = WORKTREE / "outputs/simulate/deepseek-flash__dual-path-T0/twin2k_500/responses.jsonl"
T0_MANIFEST = WORKTREE / "outputs/simulate/deepseek-flash__dual-path-T0/twin2k_500/manifest.json"
M0_PATH = WORKTREE / "outputs/simulate/deepseek-flash__dual-path/twin2k_500/responses.jsonl"
DEFAULT_PATH = Path("/Users/shaneson/download/AiAgent/raw/tree/outputs/simulate/deepseek-flash/twin2k_500/responses.jsonl")
M0_SCRIPT = SCRIPT_DIR / "dual_path_m0_stats.py"
OFFICIAL_M0_SCRIPT = Path("/tmp/dual_path_m0_stats.py")


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def now_shanghai() -> datetime:
    return datetime.now(SHANGHAI)


def iso_shanghai(ts: datetime) -> str:
    return ts.strftime("%Y-%m-%d %H:%M:%S %Z")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("")
        return
    fieldnames: list[str] = []
    seen: set[str] = set()
    for rec in rows:
        for key in rec:
            if key not in seen:
                seen.add(key)
                fieldnames.append(key)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for rec in rows:
            out: dict[str, Any] = {}
            for key, value in rec.items():
                if isinstance(value, bool):
                    out[key] = "true" if value else "false"
                elif isinstance(value, float):
                    out[key] = f"{value:.10f}"
                else:
                    out[key] = value
            writer.writerow(out)


def table_buy(row: dict[str, Any]) -> int | None:
    """T0 table_choice is encoded as A=买, B=不买 (see table_expected_choice)."""
    choice = row.get("table_choice")
    if choice == "A":
        return 1
    if choice == "B":
        return 0
    return None


def load_official_m0_params() -> dict[str, Any]:
    path = OFFICIAL_M0_DIR / "dual_path_m0_params.csv"
    with path.open() as handle:
        for rec in csv.DictReader(handle):
            if rec["model"] == MODEL:
                return rec
    raise SystemExit(f"official M0 params missing {MODEL} in {path}")


def to_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def nearly_equal(left: Any, right: Any, tol: float = 1e-10) -> bool:
    if left is None and right is None:
        return True
    lf, rf = to_float(left), to_float(right)
    if lf is not None and rf is not None:
        if math.isnan(lf) and math.isnan(rf):
            return True
        return abs(lf - rf) <= tol
    return str(left) == str(right)


def item_agreement(left_ok: list[dict[str, Any]], right_ok: list[dict[str, Any]]) -> dict[str, Any]:
    left_index = {(get_pid(row), str(row["question_id"])): row for row in left_ok}
    right_index = {(get_pid(row), str(row["question_id"])): row for row in right_ok}
    both_keys = sorted(set(left_index) & set(right_index))
    agree = 0
    right_yes_left_no = 0
    right_no_left_yes = 0
    left_sum = 0
    right_sum = 0
    for key in both_keys:
        left_buy = int(left_index[key]["buy"])
        right_buy = int(right_index[key]["buy"])
        left_sum += left_buy
        right_sum += right_buy
        if left_buy == right_buy:
            agree += 1
        elif right_buy == 1 and left_buy == 0:
            right_yes_left_no += 1
        elif right_buy == 0 and left_buy == 1:
            right_no_left_yes += 1
    n = len(both_keys)
    return {
        "n": n,
        "n_agree": agree,
        "agreement_rate": agree / n if n else None,
        "disagree_right_yes_left_no": right_yes_left_no,
        "disagree_right_no_left_yes": right_no_left_yes,
        "matched_buy_rate_left": left_sum / n if n else None,
        "matched_buy_rate_right": right_sum / n if n else None,
        "both_keys": both_keys,
        "left_index": left_index,
        "right_index": right_index,
    }


def person_contrast(left_ok: list[dict[str, Any]], right_ok: list[dict[str, Any]]) -> dict[str, Any]:
    agr = item_agreement(left_ok, right_ok)
    matched_left = [agr["left_index"][k] for k in agr["both_keys"]]
    matched_right = [agr["right_index"][k] for k in agr["both_keys"]]
    left_person = person_rates(matched_left)
    right_person = person_rates(matched_right)
    common = sorted(set(left_person) & set(right_person))
    left_all = person_rates(left_ok)
    right_all = person_rates(right_ok)
    return {
        "n_items_matched": agr["n"],
        "n_people_matched": len(common),
        "person_p_sd_left_matched": sample_sd([left_person[p] for p in common]),
        "person_p_sd_right_matched": sample_sd([right_person[p] for p in common]),
        "person_p_corr": pearson([left_person[p] for p in common], [right_person[p] for p in common]),
        "person_p_sd_left_all_mapped": sample_sd(list(left_all.values())),
        "person_p_sd_right_all_mapped": sample_sd(list(right_all.values())),
        "n_people_left_all_mapped": len(left_all),
        "n_people_right_all_mapped": len(right_all),
        "agreement": {k: v for k, v in agr.items() if k not in {"both_keys", "left_index", "right_index"}},
    }


def preview(text: Any, limit: int = 240) -> str:
    return ("" if text is None else str(text)).replace("\n", " | ")[:limit]


def se_indep(se_a: float | None, se_b: float | None) -> float | None:
    if se_a is None or se_b is None:
        return None
    return math.sqrt(se_a**2 + se_b**2)


def agree_counts(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n_true = sum(1 for row in rows if row.get("table_agree") is True)
    n_false = sum(1 for row in rows if row.get("table_agree") is False)
    n_none = sum(1 for row in rows if row.get("table_agree") not in (True, False))
    n = len(rows)
    n_defined = n_true + n_false
    return {
        "n": n,
        "n_true": n_true,
        "n_false": n_false,
        "n_none": n_none,
        "rate_defined": n_true / n_defined if n_defined else None,
        "rate_all": n_true / n if n else None,
    }


def describe_1990_json(raw_text: str) -> dict[str, Any]:
    import re

    typo_qids: list[str] = []
    typo_pos: list[int] = []
    for match in re.finditer(r'"question_id"\s*:\s*"(QID9_\d+)("?)', raw_text or ""):
        if match.group(2) != '"':
            typo_qids.append(match.group(1))
            typo_pos.append(match.start())
    err = None
    try:
        json.loads(raw_text or "")
    except json.JSONDecodeError as exc:
        err = {"msg": str(exc), "pos": exc.pos, "lineno": exc.lineno, "colno": exc.colno}
    return {
        "raw_text_len": len(raw_text or ""),
        "typo_question_ids": typo_qids,
        "typo_positions": typo_pos,
        "typo_pattern": 'missing closing quote before comma, e.g. "question_id":"QID9_23,"answer":',
        "json_error": err,
    }


def arm_core(ok_rows: list[dict[str, Any]]) -> dict[str, Any]:
    p0, p0_buy, p0_n = raw_rate(ok_rows, 0)
    p100, p100_buy, p100_n = raw_rate(ok_rows, 5)
    p200, p200_buy, p200_n = raw_rate(ok_rows, 10)
    fit = logit_block(ok_rows)
    beta = fit["beta"]
    beta_minus_human = None if beta is None else beta - HUMAN["beta"]
    return {
        "raw_p0": p0,
        "raw_p0_buy": p0_buy,
        "raw_p0_n": p0_n,
        "raw_p100": p100,
        "raw_p100_buy": p100_buy,
        "raw_p100_n": p100_n,
        "raw_p200": p200,
        "raw_p200_buy": p200_buy,
        "raw_p200_n": p200_n,
        "alpha": fit["alpha"],
        "se_alpha": fit["se_alpha"],
        "beta": beta,
        "se_beta": fit["se_beta"],
        "fitted_p0": fit["fitted_p0"],
        "fitted_p100": fit["fitted_p100"],
        "fitted_p200": fit["fitted_p200"],
        "beta_minus_human": beta_minus_human,
        "se_beta_minus_human": fit["se_beta"],
        "beta_over_human_abs": None if beta is None else abs(beta) / abs(HUMAN["beta"]),
        "logit_n": fit["n_fit"],
        "logit_boot_replicates": fit["boot_replicates"],
    }


def sanity_check_m0(m0_core: dict[str, Any], default_core: dict[str, Any], default_unmapped_n: int, m0_n_mapped: int, m0_n_rows: int) -> dict[str, Any]:
    official = load_official_m0_params()
    checks = {
        "m0_n_rows": (m0_n_rows, int(official["n_rows"])),
        "m0_n_mapped": (m0_n_mapped, int(official["n_mapped"])),
        "m0_raw_p0": (m0_core["raw_p0"], official["raw_p0"]),
        "m0_raw_p0_n": (m0_core["raw_p0_n"], int(official["raw_p0_n"])),
        "m0_raw_p100": (m0_core["raw_p100"], official["raw_p100"]),
        "m0_raw_p100_n": (m0_core["raw_p100_n"], int(official["raw_p100_n"])),
        "m0_raw_p200": (m0_core["raw_p200"], official["raw_p200"]),
        "m0_raw_p200_n": (m0_core["raw_p200_n"], int(official["raw_p200_n"])),
        "m0_alpha": (m0_core["alpha"], official["alpha"]),
        "m0_se_alpha": (m0_core["se_alpha"], official["se_alpha"]),
        "m0_beta": (m0_core["beta"], official["beta"]),
        "m0_se_beta": (m0_core["se_beta"], official["se_beta"]),
        "m0_fitted_p0": (m0_core["fitted_p0"], official["fitted_p0"]),
        "m0_fitted_p100": (m0_core["fitted_p100"], official["fitted_p100"]),
        "m0_fitted_p200": (m0_core["fitted_p200"], official["fitted_p200"]),
        "default_raw_p0": (default_core["raw_p0"], official["default_raw_p0"]),
        "default_raw_p0_n": (default_core["raw_p0_n"], int(official["default_raw_p0_n"])),
        "default_raw_p100": (default_core["raw_p100"], official["default_raw_p100"]),
        "default_raw_p100_n": (default_core["raw_p100_n"], int(official["default_raw_p100_n"])),
        "default_raw_p200": (default_core["raw_p200"], official["default_raw_p200"]),
        "default_raw_p200_n": (default_core["raw_p200_n"], int(official["default_raw_p200_n"])),
        "default_alpha": (default_core["alpha"], official["default_alpha"]),
        "default_beta": (default_core["beta"], official["default_beta"]),
        "default_se_beta": (default_core["se_beta"], official["default_se_beta"]),
        "default_unmapped_n": (default_unmapped_n, 3720 - int(official["default_n_mapped"])),
    }
    mismatches = []
    for name, (got, exp) in checks.items():
        if not nearly_equal(got, exp):
            mismatches.append({"field": name, "recomputed": got, "official": exp})
    return {
        "passed": not mismatches,
        "n_checks": len(checks),
        "mismatches": mismatches,
        "official_bundle": str(OFFICIAL_M0_DIR),
    }


def minus(a: Any, b: Any) -> float | None:
    if a is None or b is None:
        return None
    return float(a) - float(b)


def write_summary(
    *,
    started: datetime,
    ended: datetime,
    trip_meta: dict[str, Any],
    t0_join: dict[str, Any],
    m0_join: dict[str, Any],
    params: dict[str, Any],
    contrast_rows: list[dict[str, Any]],
    gate_rows: list[dict[str, Any]],
    strata_rows: list[dict[str, Any]],
    table_compliance: dict[str, Any],
    unmapped_info: dict[str, Any],
    sensitivity: dict[str, Any],
    notes: list[str],
    sanity: dict[str, Any],
) -> str:
    t0 = params
    lines: list[str] = []
    typo = "、".join(unmapped_info.get("json_typos") or [])
    disagree = table_compliance["disagreements"]
    lines.append("# Twin2K 双路 T0 正式统计（deepseek-flash，查表臂）")
    lines.append("")
    lines.append(
        f"统计时间：{iso_shanghai(started)} 至 {iso_shanghai(ended)}（Asia/Shanghai）。"
        "只对 deepseek-flash 的 T0（lookup-table skill）出官方估计，并对照同一模型的 M0（自由合并 skill）、无 skill 默认两选项基线，以及官方两选项真人参考。"
        "没有重跑模拟，没有调用模型 API，也没有改任何 cache 或 `responses.jsonl`。没有覆盖 `/tmp/dual-path-reports`（那是官方 M0 七模型包）。"
    )
    lines.append("")
    lines.append("## 结论")
    lines.append("")
    lines.append(
        f"deepseek-flash 的 T0 在锁定的 93 人 × 40 题上得到 {t0['n_mapped']}/{t0['n_rows']} 已映射（解析率 {pct(t0['parse_rate'], 4)}）。"
        f"未映射 {t0['n_unmapped']} 行全部来自 subject `{unmapped_info['subject']}`：整段批量回复是一份无法 `json.loads` 的对象"
        f"（`parse_error=model reply contains malformed JSON`），"
        f"具体是 {len(unmapped_info.get('json_typos') or [])} 个 `question_id` 键少了收尾引号"
        + (f"（{typo}）" if typo else "")
        + f"，其中 {unmapped_info['n_free']} 条是免费档（tier=0 且 price=\"0.00\"）。"
        "未改输出、未重跑；购买率、logit 和分层都建立在其余 92 人、已映射行上。"
    )
    lines.append("")
    disagree_text = "没有查表不一致行。"
    if disagree:
        d0 = disagree[0]
        disagree_text = (
            f"唯一不一致行是 subject `{d0['subject_id']}` / `{d0['question_id']}`"
            f"（{d0['product_id']}，tier={d0['tier']}，price={d0['price']}）："
            f"need_intensity={d0['need_intensity']}，price_intensity={d0['price_intensity']}，"
            f"查表应为买（A），模型 `[答案]` 为不买（`buy=0`，`parsed_choice=B`）。"
        )
    lines.append(
        f"已映射行上查表一致率 {table_compliance['mapped']['n_true']}/{table_compliance['mapped']['n']}"
        f"={pct(table_compliance['mapped']['rate_defined'], 4)}；全部 3720 行（把 40 条 `table_agree=None` 计作未一致）为 "
        f"{table_compliance['all']['n_true']}/{table_compliance['all']['n']}={pct(table_compliance['all']['rate_all'], 4)}。"
        f"`table_choice` 的编码是 A=买、B=不买，与 `table_expected_choice` 一致，不是汉字“买/不买”。"
        + disagree_text
        + "官方购买率一律使用模型从 `[答案]` 解析出的 `buy`，不以 `table_choice` 替换。"
    )
    lines.append("")
    lines.append(
        f"官方原始购买率（已映射、用模型 `buy`）：p(0)={pct(t0['raw_p0'])}（n={t0['raw_p0_n']}），"
        f"p(100)={pct(t0['raw_p100'])}（n={t0['raw_p100_n']}），"
        f"p(200)={pct(t0['raw_p200'])}（n={t0['raw_p200_n']}）。"
        f"相对同一模型 M0（{pct(t0['m0_raw_p0'])} / {pct(t0['m0_raw_p100'])} / {pct(t0['m0_raw_p200'])}）为 "
        f"{pct(minus(t0['raw_p0'], t0['m0_raw_p0']))} / {pct(minus(t0['raw_p100'], t0['m0_raw_p100']))} / {pct(minus(t0['raw_p200'], t0['m0_raw_p200']))}；"
        f"相对默认基线（{pct(t0['default_raw_p0'])} / {pct(t0['default_raw_p100'])} / {pct(t0['default_raw_p200'])}）为 "
        f"{pct(minus(t0['raw_p0'], t0['default_raw_p0']))} / {pct(minus(t0['raw_p100'], t0['default_raw_p100']))} / {pct(minus(t0['raw_p200'], t0['default_raw_p200']))}；"
        f"相对真人（0.731 / 0.381 / 0.122）为 "
        f"{pct(minus(t0['raw_p0'], HUMAN['p0']))} / {pct(minus(t0['raw_p100'], HUMAN['p100']))} / {pct(minus(t0['raw_p200'], HUMAN['p200']))}。"
    )
    lines.append("")
    lines.append(
        f"观察等价 logit：α={pct(t0['alpha'], 3)}（se {pct(t0['se_alpha'], 3)}），"
        f"β={pct(t0['beta'], 5)}（se {pct(t0['se_beta'], 5)}），"
        f"拟合 p(0)/p(100)/p(200) = {pct(t0['fitted_p0'])} / {pct(t0['fitted_p100'])} / {pct(t0['fitted_p200'])}。"
        f"β_T0−β_M0={pct(t0['beta_minus_m0'], 5)}（独立近似 se {pct(t0['se_beta_minus_m0'], 5)}），"
        f"β_T0−β_默认={pct(t0['beta_minus_default'], 5)}（se {pct(t0['se_beta_minus_default_indep'], 5)}），"
        f"β_T0−β_human={pct(t0['beta_minus_human'], 5)}（se 即 se(β_T0)={pct(t0['se_beta'], 5)}），"
        f"|β_T0|/|β_human|={pct(t0['beta_over_human_abs'], 2)}。"
    )
    lines.append("")
    lines.append(
        f"与默认在两边都已映射的 item 上一致 {t0['n_agree_t0_default']}/{t0['agreement_n_t0_default']}"
        f"={pct(t0['agreement_rate_t0_default'])}（默认买→T0不买 {t0['disagree_default_yes_t0_no']}，默认不买→T0买 {t0['disagree_default_no_t0_yes']}）。"
        f"与 M0 一致 {t0['n_agree_t0_m0']}/{t0['agreement_n_t0_m0']}"
        f"={pct(t0['agreement_rate_t0_m0'])}（M0买→T0不买 {t0['disagree_m0_yes_t0_no']}，M0不买→T0买 {t0['disagree_m0_no_t0_yes']}）。"
        f"人级 p(buy) 样本 SD：T0 vs M0 匹配集为 {pct(t0['person_p_sd_t0_vs_m0'], 3)} vs {pct(t0['person_p_sd_m0_vs_t0'], 3)}，相关 {pct(t0['person_p_corr_t0_m0'], 3)}（{t0['n_people_t0_m0_matched']} 人）；"
        f"T0 vs 默认匹配集为 {pct(t0['person_p_sd_t0_vs_default'], 3)} vs {pct(t0['person_p_sd_default_vs_t0'], 3)}，相关 {pct(t0['person_p_corr_t0_default'], 3)}（{t0['n_people_t0_default_matched']} 人）。"
        f"需求门 `need_intensity ~ tier` 斜率 {pct(t0['need_tier_slope'], 4)}（聚类 bootstrap se {pct(t0['need_tier_se_cluster_bootstrap'], 4)}，OLS se {pct(t0['need_tier_ols_se'], 4)}）。"
        f"免费档应跳过价格路径：{t0['free_price_skipped_ok']}/341 已跳过，{t0['free_not_skipped_violations']} 条未跳过（全部是 subject 1990 未映射行上 `price_skipped` 的缺省 False，不是已解析出的价格路径）；"
        f"付费档跳过违规 {t0['paid_skipped_violations']} 条。"
    )
    if table_compliance["mapped"]["n_false"]:
        lines.append("")
        lines.append(
            "非官方敏感性（仅供对照，不是正式结果）：若把已给出的 `table_choice`（A=1，B=0）换成购买指标，"
            f"原始 p(0)/p(100)/p(200) 为 {pct(sensitivity['raw_p0'])} / {pct(sensitivity['raw_p100'])} / {pct(sensitivity['raw_p200'])}，"
            f"logit β={pct(sensitivity['beta'], 5)}。与官方值只相差那 1 条查表不一致行。"
        )
    lines.append("")
    lines.append("## 口径")
    lines.append("")
    lines.append("- 数据以 `responses.jsonl` 为准，不以 cache 文件数为准。T0 cache 碰巧有 92 个 json 文件，但 `responses.jsonl` 是 93 人、3720 行，以 jsonl 为准。")
    lines.append("- 锁定 triplets：93 人 × 40 个相同商品 = 3720 行；免费档为 `int(row[\"tier\"])==0` 且 `str(row[\"price\"])==\"0.00\"`，共 341 行。从不使用 `int(row.get(\"tier\") or -1)==0`——tier 0 在布尔意义上是假值。`question_id` 是每人的题槽，商品用 `product_id` 识别。`pct = tier * 20`，因此 tier 0/5/10 对应 0%/100%/200%。")
    lines.append(
        f"- triplets 文件 sha256 = `{trip_meta['file_sha256']}`。任务要求的 content sha256 是 `{trip_meta['expected_sha256']}`。"
        f"**文件字节哈希未对上**（`sha256_match=false`）。这是已知事实，此前三份相同文件也如此。"
        f"但结构与锁定集一致：{trip_meta['n_rows']} 行、{trip_meta['n_subjects']} 人、{trip_meta['n_products']} 个商品、{trip_meta['n_free']} 条免费档。"
        f"T0 与 triplets 在 `(pid, question_id, product_id, price, tier)` 上完全接合（mismatch={t0_join['mismatches']}，missing={t0_join['missing']}）；"
        f"M0 同样完全接合（mismatch={m0_join['mismatches']}，missing={m0_join['missing']}）。"
    )
    lines.append("- 双路映射：`parse_error` 非空，或 `buy` 不在 `{0,1}`，计为未映射。`buy=1` 为买，`0` 为不买。未映射或解析率偏低时不改写、不重跑，只报告。")
    lines.append("- 默认基线没有 `buy`/`tier`：按 `(subject_id, question_id)` 接到锁定 triplets，并用 `popbench.evaluate.options.match_option(answer, [YES_OPTION, NO_OPTION])` 解析。`YES_OPTION = \"Yes, I would purchase the product\"`，`NO_OPTION = \"No, I would not purchase the product\"`。裸 `Would` 等无法唯一匹配的答案保持未映射。官方 M0 已记录 deepseek-flash 默认有 34 条裸 `Would`；本次复核确认，不改这些行。")
    lines.append("- 观察等价 logit：`logit(P(buy)) = α + β·pct`，在已映射行上用 Bernoulli IRLS 拟合；标准误来自 pid 聚类 bootstrap（重抽人，不重抽行），B=1000，seed=42。实现使用仓库内 `popbench.evaluate.need_dose_stats.bootstrap_arm`，以及官方 M0 脚本中的同一套 `logit_block` / `predict` 辅助函数。")
    lines.append("- 真人参考（官方给定，不重新估计）：p(0)=0.731，p(100)=0.381，p(200)=0.122，α≈1.00，β=−0.01486（每 1 个 pct 点，`HUMAN_BETA`）。报告 β_model − β_human 时，把真人 β 当作固定点值；没有使用已发表的真人 SE，因此该差的 SE 就是模型的 se(β)。相对默认或相对 M0 的 SE 假定两次独立的人聚类 bootstrap，为标准误平方和的平方根，与 M0 相同。")
    lines.append("- 需求门对价格档的回归：主回归是 `need_intensity ~ tier`。点估计为 OLS；官方 SE 采用与 logit 相同的 pid 聚类 bootstrap（B=1000，seed=42）。表中同时给出普通 OLS SE。并统计免费档价格路径跳过（应全部跳过）与付费档跳过（违规）。")
    lines.append("- 需求分层：按 need_intensity 切成 0–1 / 2 / 3–4。同一套 logit 与聚类 bootstrap，同时报告层内原始 p(0)/p(100)/p(200)。不只依据 |β| 是否递增下结论。")
    lines.append("- 人级购买率 SD 与跨人相关：在**两边都已映射的同一批 item**上计算每人 p(buy)，再算样本标准差（ddof=1）和 Pearson 相关。对照包括 T0 vs M0、T0 vs 默认，以及 M0 vs 默认。同时报告全映射样本上的 SD。")
    lines.append("- 官方购买率始终使用模型从 `[答案]` 解析出的 `buy`，即使该 `[答案]` 违反查表。本统计是双路，不是 Arm A，包含两选项真人参考，不加三选项真人对照列。")
    lines.append(f"- 本次重算的 deepseek-flash M0 与官方 M0 包核对：{'通过' if sanity['passed'] else '未通过'}（{sanity['n_checks']} 项）。")
    lines.append("")
    lines.append("## 1. 覆盖与解析率")
    lines.append("")
    lines.append("| 臂 | 行数 | 人数 | 已映射 | 已映射人数 | 解析率 | 未映射 |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    lines.append(
        f"| T0（查表） | {t0['n_rows']} | {t0['n_subjects']} | {t0['n_mapped']} | {t0['n_mapped_subjects']} | {pct(t0['parse_rate'], 4)} | {t0['n_unmapped']} |"
    )
    lines.append(
        f"| M0（自由合并） | {t0['m0_n_rows']} | {t0['m0_n_subjects']} | {t0['m0_n_mapped']} | {t0['m0_n_mapped_subjects']} | {pct(t0['m0_parse_rate'], 4)} | {t0['m0_n_unmapped']} |"
    )
    lines.append(
        f"| 默认（无 skill） | {t0['default_n_rows']} | {t0['default_n_subjects']} | {t0['default_n_mapped']} | {t0['default_n_mapped_subjects']} | {pct(t0['default_parse_rate'], 4)} | {t0['default_n_unmapped']} |"
    )
    lines.append("")
    free_list = "、".join(
        f"{item['question_id']}（{item['product_id']}）" for item in (unmapped_info.get("free_items") or [])
    )
    lines.append(
        f"T0 未映射 {unmapped_info['n']}/3720，全部是 subject `{unmapped_info['subject']}` 的 40 题；"
        f"`unmapped_reason` / `parse_error` 均为 `model reply contains malformed JSON`；"
        f"`buy`、`need_intensity`、`table_choice`、`table_agree` 均为空。"
        f"这 40 行里有 {unmapped_info['n_free']} 条免费档："
        + free_list
        + "。"
        f"同一段 `raw_text`（长度 {unmapped_info['raw_text_len']}）被写进该人全部 40 行。"
        f"标准库 `json.loads` 失败：{unmapped_info.get('json_error_msg')}。"
        f"原因是下列 `question_id` 键少了收尾引号：{typo or '（见 provenance）'}。"
        "例如写作 `\"question_id\":\"QID9_23,\"answer\":...`。这足以让整段打包 JSON 无效，因而 40 题全部未映射。"
        "未映射行的 `answer` 字段为空，官方口径不把 `raw_text` 里看起来像答案的片段回填为 `buy`。"
        "描述性观察（非正式、不改写）：这 4 条免费档在 `raw_text` 里都写了 `[价格] 跳过`，因此审计里的 4 条“免费未跳过”是解析失败后的缺省 `price_skipped=False`，不是模型在已解析行上走了价格路径。"
        "未改输出、未重跑。"
    )
    lines.append("")
    lines.append(
        f"默认基线未映射 {t0['default_n_unmapped']}/3720，确认全部为裸 `Would`（无法在 Yes/No 之间唯一匹配），与官方 M0 记录一致。这些行不算入 T0 解析率，但会影响与默认比较的一致性样本。"
    )
    lines.append("")
    lines.append("## 2. 查表合规（T0 only）")
    lines.append("")
    lines.append("`table_choice` 来自 `table_expected_choice(need, price, price_skipped)`，取值 A（买）或 B（不买）。`table_agree` 是 `parsed_choice == table_choice`；未映射行上两者均为空。")
    lines.append("")
    lines.append("| 范围 | 一致 | 不一致 | 空 | 合计 | 一致率（不含空） | 一致率（含空，分母为全部） |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for label, rec in (
        ("全部行", table_compliance["all"]),
        ("已映射行", table_compliance["mapped"]),
        ("已映射·免费档", table_compliance["mapped_free"]),
        ("已映射·付费档", table_compliance["mapped_paid"]),
    ):
        lines.append(
            f"| {label} | {rec['n_true']} | {rec['n_false']} | {rec['n_none']} | {rec['n']} | {pct(rec['rate_defined'], 4)} | {pct(rec['rate_all'], 4)} |"
        )
    lines.append("")
    lines.append("按 need_intensity（已映射行）：")
    lines.append("")
    lines.append("| need_intensity | 一致 | 不一致 | 合计 | 一致率 |")
    lines.append("|---:|---:|---:|---:|---:|")
    for rec in table_compliance["by_need"]:
        lines.append(
            f"| {rec['need_intensity']} | {rec['n_true']} | {rec['n_false']} | {rec['n']} | {pct(rec['rate_defined'], 4)} |"
        )
    lines.append("")
    lines.append("按价格路径（已映射行）：")
    lines.append("")
    lines.append("| 分组 | 一致 | 不一致 | 合计 | 一致率 |")
    lines.append("|---|---:|---:|---:|---:|")
    for rec in table_compliance["by_price_path"]:
        lines.append(
            f"| {rec['group']} | {rec['n_true']} | {rec['n_false']} | {rec['n']} | {pct(rec['rate_defined'], 4)} |"
        )
    lines.append("")
    if disagree:
        d0 = disagree[0]
        lines.append("唯一不一致行（不改写）：")
        lines.append("")
        lines.append(
            f"- pid/subject `{d0['subject_id']}`，{d0['question_id']}，product_id=`{d0['product_id']}`，"
            f"tier={d0['tier']}，price={d0['price']}，need_intensity={d0['need_intensity']}（{d0['need_reason']}），"
            f"price_intensity={d0['price_intensity']}（{d0['price_reason']}），price_skipped={d0['price_skipped']}。"
            f"查表 `table_choice={d0['table_choice']}`（买），模型 `[答案]` / `buy={d0['buy']}`，`parsed_choice={d0['parsed_choice']}`。"
            f"原文：`{d0['raw_text']}`。"
        )
        lines.append("")

    lines.append("## 3. 原始观察购买率（已映射行，官方用模型 `buy`）")
    lines.append("")
    lines.append("只报告三端点：p(0)、p(100)、p(200)。真人参考为 0.731 / 0.381 / 0.122。")
    lines.append("")
    lines.append("| 来源 | p(0) | n | p(100) | n | p(200) | n |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    lines.append("| 真人 | 0.731 | — | 0.381 | — | 0.122 | — |")
    lines.append(
        f"| 默认（无 skill） | {pct(t0['default_raw_p0'])} | {t0['default_raw_p0_n']} | {pct(t0['default_raw_p100'])} | {t0['default_raw_p100_n']} | {pct(t0['default_raw_p200'])} | {t0['default_raw_p200_n']} |"
    )
    lines.append(
        f"| M0 | {pct(t0['m0_raw_p0'])} | {t0['m0_raw_p0_n']} | {pct(t0['m0_raw_p100'])} | {t0['m0_raw_p100_n']} | {pct(t0['m0_raw_p200'])} | {t0['m0_raw_p200_n']} |"
    )
    lines.append(
        f"| T0 | {pct(t0['raw_p0'])} | {t0['raw_p0_n']} | {pct(t0['raw_p100'])} | {t0['raw_p100_n']} | {pct(t0['raw_p200'])} | {t0['raw_p200_n']} |"
    )
    lines.append("")
    lines.append("| 对照 | Δp(0) | Δp(100) | Δp(200) |")
    lines.append("|---|---:|---:|---:|")
    for name, a0, a100, a200, b0, b100, b200 in (
        ("T0−M0", t0["raw_p0"], t0["raw_p100"], t0["raw_p200"], t0["m0_raw_p0"], t0["m0_raw_p100"], t0["m0_raw_p200"]),
        ("T0−默认", t0["raw_p0"], t0["raw_p100"], t0["raw_p200"], t0["default_raw_p0"], t0["default_raw_p100"], t0["default_raw_p200"]),
        ("T0−真人", t0["raw_p0"], t0["raw_p100"], t0["raw_p200"], HUMAN["p0"], HUMAN["p100"], HUMAN["p200"]),
        ("M0−真人", t0["m0_raw_p0"], t0["m0_raw_p100"], t0["m0_raw_p200"], HUMAN["p0"], HUMAN["p100"], HUMAN["p200"]),
        ("默认−真人", t0["default_raw_p0"], t0["default_raw_p100"], t0["default_raw_p200"], HUMAN["p0"], HUMAN["p100"], HUMAN["p200"]),
    ):
        lines.append(f"| {name} | {pct(minus(a0, b0))} | {pct(minus(a100, b100))} | {pct(minus(a200, b200))} |")
    lines.append("")
    lines.append("## 4. 观察等价 logit")
    lines.append("")
    lines.append("| 来源 | α | se(α) | β | se(β) | 拟合 p(0) | 拟合 p(100) | 拟合 p(200) | β−β_human | se | \\|β\\|/\\|β_human\\| |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    lines.append("| 真人 | ≈1.00 | — | −0.01486 | — | 0.731* | 0.381* | 0.122* | — | — | 1.00 |")
    lines.append(
        f"| 默认 | {pct(t0['default_alpha'], 3)} | {pct(t0['default_se_alpha'], 3)} | {pct(t0['default_beta'], 5)} | {pct(t0['default_se_beta'], 5)} | {pct(t0['default_fitted_p0'])} | {pct(t0['default_fitted_p100'])} | {pct(t0['default_fitted_p200'])} | {pct(t0['default_beta_minus_human'], 5)} | {pct(t0['default_se_beta'], 5)} | {pct(t0['default_beta_over_human_abs'], 2)} |"
    )
    lines.append(
        f"| M0 | {pct(t0['m0_alpha'], 3)} | {pct(t0['m0_se_alpha'], 3)} | {pct(t0['m0_beta'], 5)} | {pct(t0['m0_se_beta'], 5)} | {pct(t0['m0_fitted_p0'])} | {pct(t0['m0_fitted_p100'])} | {pct(t0['m0_fitted_p200'])} | {pct(t0['m0_beta_minus_human'], 5)} | {pct(t0['m0_se_beta'], 5)} | {pct(t0['m0_beta_over_human_abs'], 2)} |"
    )
    lines.append(
        f"| T0 | {pct(t0['alpha'], 3)} | {pct(t0['se_alpha'], 3)} | {pct(t0['beta'], 5)} | {pct(t0['se_beta'], 5)} | {pct(t0['fitted_p0'])} | {pct(t0['fitted_p100'])} | {pct(t0['fitted_p200'])} | {pct(t0['beta_minus_human'], 5)} | {pct(t0['se_beta'], 5)} | {pct(t0['beta_over_human_abs'], 2)} |"
    )
    lines.append("")
    lines.append("\\*真人三端点是官方给出的观察参考值，不是把官方 α、β 再代入拟合的结果。β 的单位是每一个 pct 点（1%）。")
    lines.append("")
    lines.append("| 对照 | Δα | Δβ | se(Δβ) | Δ拟合 p(0) | Δ拟合 p(100) | Δ拟合 p(200) |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    lines.append(
        f"| T0−M0 | {pct(minus(t0['alpha'], t0['m0_alpha']), 3)} | {pct(t0['beta_minus_m0'], 5)} | {pct(t0['se_beta_minus_m0'], 5)} | {pct(minus(t0['fitted_p0'], t0['m0_fitted_p0']))} | {pct(minus(t0['fitted_p100'], t0['m0_fitted_p100']))} | {pct(minus(t0['fitted_p200'], t0['m0_fitted_p200']))} |"
    )
    lines.append(
        f"| T0−默认 | {pct(minus(t0['alpha'], t0['default_alpha']), 3)} | {pct(t0['beta_minus_default'], 5)} | {pct(t0['se_beta_minus_default_indep'], 5)} | {pct(minus(t0['fitted_p0'], t0['default_fitted_p0']))} | {pct(minus(t0['fitted_p100'], t0['default_fitted_p100']))} | {pct(minus(t0['fitted_p200'], t0['default_fitted_p200']))} |"
    )
    lines.append(
        f"| T0−真人 | {pct(minus(t0['alpha'], HUMAN['alpha']), 3)} | {pct(t0['beta_minus_human'], 5)} | {pct(t0['se_beta'], 5)} | {pct(minus(t0['fitted_p0'], HUMAN['p0']))} | {pct(minus(t0['fitted_p100'], HUMAN['p100']))} | {pct(minus(t0['fitted_p200'], HUMAN['p200']))} |"
    )
    lines.append(
        f"| M0−真人 | {pct(minus(t0['m0_alpha'], HUMAN['alpha']), 3)} | {pct(t0['m0_beta_minus_human'], 5)} | {pct(t0['m0_se_beta'], 5)} | {pct(minus(t0['m0_fitted_p0'], HUMAN['p0']))} | {pct(minus(t0['m0_fitted_p100'], HUMAN['p100']))} | {pct(minus(t0['m0_fitted_p200'], HUMAN['p200']))} |"
    )
    lines.append(
        f"| 默认−真人 | {pct(minus(t0['default_alpha'], HUMAN['alpha']), 3)} | {pct(t0['default_beta_minus_human'], 5)} | {pct(t0['default_se_beta'], 5)} | {pct(minus(t0['default_fitted_p0'], HUMAN['p0']))} | {pct(minus(t0['default_fitted_p100'], HUMAN['p100']))} | {pct(minus(t0['default_fitted_p200'], HUMAN['p200']))} |"
    )
    lines.append("")
    lines.append("相对真人的 se(Δβ) 就是该臂的 se(β)；相对另一模型臂的 se 是独立人聚类 bootstrap 的平方和根。")
    lines.append("")
    lines.append("## 5. Item 级一致性")
    lines.append("")
    lines.append("只在两份文件都已映射的行上比较。")
    lines.append("")
    lines.append("| 对照 | 一致率 | n | 右侧买→左侧不买 | 右侧不买→左侧买 | 匹配集左侧购买率 | 匹配集右侧购买率 |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    lines.append(
        f"| T0 vs 默认 | {pct(t0['agreement_rate_t0_default'])} | {t0['agreement_n_t0_default']} | {t0['disagree_default_yes_t0_no']} | {t0['disagree_default_no_t0_yes']} | {pct(t0['matched_buy_rate_t0_vs_default'])} | {pct(t0['matched_buy_rate_default_vs_t0'])} |"
    )
    lines.append(
        f"| T0 vs M0 | {pct(t0['agreement_rate_t0_m0'])} | {t0['agreement_n_t0_m0']} | {t0['disagree_m0_yes_t0_no']} | {t0['disagree_m0_no_t0_yes']} | {pct(t0['matched_buy_rate_t0_vs_m0'])} | {pct(t0['matched_buy_rate_m0_vs_t0'])} |"
    )
    lines.append(
        f"| M0 vs 默认 | {pct(t0['agreement_rate_m0_default'])} | {t0['agreement_n_m0_default']} | {t0['disagree_default_yes_m0_no']} | {t0['disagree_default_no_m0_yes']} | {pct(t0['matched_buy_rate_m0_vs_default'])} | {pct(t0['matched_buy_rate_default_vs_m0'])} |"
    )
    lines.append("")
    lines.append("## 6. 门分离：need_intensity 对价格档")
    lines.append("")
    lines.append("主回归：`need_intensity ~ tier`。如果需求门不看价格，斜率应接近 0。免费档应 `price_skipped=true`，付费档不应跳过价格路径。T0 的门回归只用已映射且 need 在 {0,1,2,3,4} 的行。")
    lines.append("")
    lines.append("| 臂 | 斜率（~tier） | 聚类 bootstrap SE | OLS SE | 免费档均 need | 100% 均 need | 200% 均 need | 免费未跳过 | 付费却跳过 |")
    lines.append("|---|---:|---:|---:|---|---|---|---:|---:|")
    lines.append(
        f"| T0 | {pct(t0['need_tier_slope'], 4)} | {pct(t0['need_tier_se_cluster_bootstrap'], 4)} | {pct(t0['need_tier_ols_se'], 4)} | {pct(t0['mean_need_tier0'], 3)} (n={t0['mean_need_tier0_n']}) | {pct(t0['mean_need_tier5'], 3)} (n={t0['mean_need_tier5_n']}) | {pct(t0['mean_need_tier10'], 3)} (n={t0['mean_need_tier10_n']}) | {t0['free_not_skipped_violations']} | {t0['paid_skipped_violations']} |"
    )
    lines.append("")
    lines.append(f"完整 0–10 档 mean need 见 `dual_path_t0_need_by_tier.csv`。T0 价格路径审计使用全部 3720 行（含未映射）：免费档跳过 {t0['free_price_skipped_ok']}，免费未跳过 {t0['free_not_skipped_violations']}（如上，全部是 subject 1990 未映射缺省值）；付费未跳过 {t0['paid_price_not_skipped_ok']}，付费却跳过 {t0['paid_skipped_violations']}。")
    lines.append("")
    lines.append("## 7. 需求分层：\\|β̂\\| 是否随需求变陡")
    lines.append("")
    lines.append("分层为 need_intensity 0–1 / 2 / 3–4。β 仍是 `logit(P(buy)) = α + β·pct`，pid 聚类 bootstrap SE。同时报告层内原始端点率。")
    lines.append("")
    lines.append("| 层 | n | 人数 | 原始 p(0) (n) | 原始 p(100) (n) | 原始 p(200) (n) | β (se) | 拟合 p(0)/p(100)/p(200) |")
    lines.append("|---|---:|---:|---|---|---|---|---|")
    for rec in strata_rows:
        lines.append(
            f"| {rec['stratum_label']} | {rec['n']} | {rec['n_subjects']} | {pct(rec['raw_p0'])} ({rec['raw_p0_n']}) | {pct(rec['raw_p100'])} ({rec['raw_p100_n']}) | {pct(rec['raw_p200'])} ({rec['raw_p200_n']}) | {pct(rec['beta'], 5)} ({pct(rec['se_beta'], 5)}) | {pct(rec['fitted_p0'])} / {pct(rec['fitted_p100'])} / {pct(rec['fitted_p200'])} |"
        )
    lines.append("")
    lines.append(
        f"|β| 是否低→中→高递增：{'是' if t0['abs_beta_steepens_low_mid_high'] else '否'}。"
        f"高需求 |β| 是否大于低需求：{'是' if t0['abs_beta_high_gt_low'] else '否'}。"
        "不只依据 |β| 排序下结论，应同时看各层原始端点率。"
    )
    lines.append("")
    lines.append("## 8. 宽度与跨人相关")
    lines.append("")
    lines.append("在两边都已映射的同一批 item 上，计算每人 p(buy) 的样本 SD，以及跨人 Pearson 相关。")
    lines.append("")
    lines.append("| 对照 | 匹配人数 | 左侧人级 SD | 右侧人级 SD | 跨人相关 | 左侧全映射 SD（人数） | 右侧全映射 SD（人数） |")
    lines.append("|---|---:|---:|---:|---:|---|---|")
    lines.append(
        f"| T0 vs M0 | {t0['n_people_t0_m0_matched']} | {pct(t0['person_p_sd_t0_vs_m0'], 3)} | {pct(t0['person_p_sd_m0_vs_t0'], 3)} | {pct(t0['person_p_corr_t0_m0'], 3)} | {pct(t0['person_p_sd_t0_all_mapped'], 3)} ({t0['n_people_t0_all_mapped']}) | {pct(t0['person_p_sd_m0_all_mapped'], 3)} ({t0['n_people_m0_all_mapped']}) |"
    )
    lines.append(
        f"| T0 vs 默认 | {t0['n_people_t0_default_matched']} | {pct(t0['person_p_sd_t0_vs_default'], 3)} | {pct(t0['person_p_sd_default_vs_t0'], 3)} | {pct(t0['person_p_corr_t0_default'], 3)} | {pct(t0['person_p_sd_t0_all_mapped'], 3)} ({t0['n_people_t0_all_mapped']}) | {pct(t0['person_p_sd_default_all_mapped'], 3)} ({t0['n_people_default_all_mapped']}) |"
    )
    lines.append(
        f"| M0 vs 默认 | {t0['n_people_m0_default_matched']} | {pct(t0['person_p_sd_m0_vs_default'], 3)} | {pct(t0['person_p_sd_default_vs_m0'], 3)} | {pct(t0['person_p_corr_m0_default'], 3)} | {pct(t0['person_p_sd_m0_all_mapped'], 3)} ({t0['n_people_m0_all_mapped']}) | {pct(t0['person_p_sd_default_all_mapped'], 3)} ({t0['n_people_default_all_mapped']}) |"
    )
    lines.append("")
    lines.append("## 9. 非官方敏感性：用 `table_choice` 代替 `buy`")
    lines.append("")
    lines.append("**不是正式结果。** 仅在 `table_choice` 为 A/B 的行上，把 A 当作买、B 当作不买，重新计算原始端点与 logit。官方数字始终用模型 `buy`。")
    lines.append("")
    lines.append("| 口径 | p(0) | n | p(100) | n | p(200) | n | α | β | 拟合 p(0)/p(100)/p(200) |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    lines.append(
        f"| 官方（模型 buy） | {pct(t0['raw_p0'])} | {t0['raw_p0_n']} | {pct(t0['raw_p100'])} | {t0['raw_p100_n']} | {pct(t0['raw_p200'])} | {t0['raw_p200_n']} | {pct(t0['alpha'], 3)} | {pct(t0['beta'], 5)} | {pct(t0['fitted_p0'])} / {pct(t0['fitted_p100'])} / {pct(t0['fitted_p200'])} |"
    )
    lines.append(
        f"| 非官方（table_choice） | {pct(sensitivity['raw_p0'])} | {sensitivity['raw_p0_n']} | {pct(sensitivity['raw_p100'])} | {sensitivity['raw_p100_n']} | {pct(sensitivity['raw_p200'])} | {sensitivity['raw_p200_n']} | {pct(sensitivity['alpha'], 3)} | {pct(sensitivity['beta'], 5)} | {pct(sensitivity['fitted_p0'])} / {pct(sensitivity['fitted_p100'])} / {pct(sensitivity['fitted_p200'])} |"
    )
    lines.append("")
    lines.append("## 备注与对照")
    lines.append("")
    lines.append("- 本次重算的 M0 deepseek-flash 与官方 M0 包一致：3720/3720 已映射；原始 p(0)=0.906、p(100)=0.661、p(200)=0.126；以及同一套 α、β、拟合端点和默认 34 条裸 `Would`。")
    lines.append("- 本统计不是 Arm A，没有加入三选项真人对照列。上面的两选项真人参考是必需的。")
    if notes:
        lines.append("- 附加备注：")
        for note in notes:
            lines.append(f"  - {note}")
    lines.append("")
    lines.append("## 输出文件")
    lines.append("")
    lines.append("- `dual_path_t0_params.csv`：T0 / M0 / 默认的官方指标（一行）。")
    lines.append("- `dual_path_t0_contrast.csv`：相对真人、相对 M0、相对无 skill 默认基线的差（原始/拟合三端点、α、β）。")
    lines.append("- `dual_path_t0_need_by_tier.csv`：T0 各 tier 的 mean need（完整 0–10 加端点）。")
    lines.append("- `dual_path_t0_strata.csv`：三层需求的原始率与 logit。")
    lines.append("- `dual_path_t0_unmapped_and_violations.csv`：T0 未映射、T0 查表不一致、T0 免费未跳过 / 付费跳过违规，以及默认未映射。")
    lines.append("- `dual_path_t0_results.json`：机器可读的完整数值备份。")
    lines.append("- `dual_path_t0_provenance.json`：脚本路径、时间戳（Asia/Shanghai）、哈希、bootstrap 设置、输入路径、sha256_match=false。")
    lines.append("- `dual_path_t0_deepseek-flash_rows.csv`：3720 行 T0 导出（不是对 `responses.jsonl` 的改写）。")
    lines.append("")
    return "\n".join(lines) + "\n"


def main() -> None:
    started = now_shanghai()
    if not OUT_DIR.exists():
        OUT_DIR.mkdir(parents=True, exist_ok=True)
    # Refuse to write into the official M0 bundle.
    if OUT_DIR.resolve() == OFFICIAL_M0_DIR.resolve():
        raise SystemExit("refusing to write into /tmp/dual-path-reports")

    lookup, trip_meta = load_triplets()
    print("TRIPLETS", json.dumps(trip_meta, indent=2))
    if trip_meta["n_rows"] != 3720 or trip_meta["n_subjects"] != 93 or trip_meta["n_products"] != 40 or trip_meta["n_free"] != 341:
        raise SystemExit(f"unexpected triplets structure: {trip_meta}")

    t0_raw = load_jsonl(T0_PATH)
    m0_raw = load_jsonl(M0_PATH)
    base_raw = load_jsonl(DEFAULT_PATH)
    t0_rows, t0_mismatch = attach_triplets(t0_raw, lookup, already_priced=True)
    m0_rows, m0_mismatch = attach_triplets(m0_raw, lookup, already_priced=True)
    base_joined, base_missing = attach_triplets(base_raw, lookup, already_priced=False)
    t0_join = {"n_raw": len(t0_raw), "n_joined": len(t0_rows), "missing": len(t0_raw) - len(t0_rows), "mismatches": t0_mismatch}
    m0_join = {"n_raw": len(m0_raw), "n_joined": len(m0_rows), "missing": len(m0_raw) - len(m0_rows), "mismatches": m0_mismatch}
    if t0_join["missing"] or t0_join["mismatches"] or m0_join["missing"] or m0_join["mismatches"]:
        raise SystemExit(f"join failure T0={t0_join} M0={m0_join}")
    if len(t0_rows) != 3720 or len(m0_rows) != 3720:
        raise SystemExit(f"unexpected joined sizes T0={len(t0_rows)} M0={len(m0_rows)}")
    if base_missing:
        raise SystemExit(f"default rows missing from locked triplets: {base_missing}")

    notes: list[str] = []
    t0_ok = [row for row in t0_rows if dual_mapped(row)]
    m0_ok = [row for row in m0_rows if dual_mapped(row)]
    t0_unmapped = [row for row in t0_rows if not dual_mapped(row)]
    m0_unmapped = [row for row in m0_rows if not dual_mapped(row)]

    base_ok: list[dict[str, Any]] = []
    base_unmapped: list[dict[str, Any]] = []
    for row in base_joined:
        buy = parse_baseline_buy(row)
        if buy is None:
            base_unmapped.append(row)
            continue
        item = dict(row)
        item["buy"] = buy
        base_ok.append(item)

    default_answers = Counter((row.get("answer") or "")[:80] for row in base_unmapped)
    default_people = Counter(get_pid(row) for row in base_unmapped)
    if len(base_unmapped) != 34 or default_answers != Counter({"Would": 34}):
        raise SystemExit(f"default unmapped unexpected: n={len(base_unmapped)} answers={dict(default_answers)} people={dict(default_people)}")
    notes.append("default unmapped 34/3720 from 1 people; top answers: 'Would'×34")

    print("BOOTSTRAP T0 / M0 / default logit (B=1000, seed=42)...")
    t0_core = arm_core(t0_ok)
    print("T0 logit done", {k: t0_core[k] for k in ("raw_p0", "raw_p100", "raw_p200", "alpha", "beta")})
    m0_core = arm_core(m0_ok)
    print("M0 logit done", {k: m0_core[k] for k in ("raw_p0", "raw_p100", "raw_p200", "alpha", "beta")})
    default_core = arm_core(base_ok)
    print("default logit done", {k: default_core[k] for k in ("raw_p0", "raw_p100", "raw_p200", "alpha", "beta")})

    sanity = sanity_check_m0(m0_core, default_core, len(base_unmapped), len(m0_ok), len(m0_rows))
    print("SANITY", json.dumps(sanity, default=str, indent=2))
    if not sanity["passed"]:
        fail_path = OUT_DIR / "SANITY_CHECK_FAILED.json"
        fail_path.write_text(json.dumps(sanity, indent=2, default=str))
        raise SystemExit(f"M0 recompute disagrees with official bundle; wrote {fail_path} and stopped")

    t0_vs_m0 = person_contrast(t0_ok, m0_ok)
    t0_vs_default = person_contrast(t0_ok, base_ok)
    m0_vs_default = person_contrast(m0_ok, base_ok)
    agr_t0_m0 = t0_vs_m0["agreement"]
    agr_t0_d = t0_vs_default["agreement"]
    agr_m0_d = m0_vs_default["agreement"]

    need_rows = [row for row in t0_ok if row.get("need_intensity") in (0, 1, 2, 3, 4)]
    missing_need = len(t0_ok) - len(need_rows)
    if missing_need:
        notes.append(f"{missing_need} mapped T0 rows lack need_intensity in {{0,1,2,3,4}}")
    print("BOOTSTRAP T0 need ~ tier (B=1000, seed=42)...")
    need_fit_tier = ols_need_on_x(need_rows, "tier") if need_rows else None
    need_fit_pct = ols_need_on_x(need_rows, "pct") if need_rows else None
    need_se_tier = cluster_bootstrap_slope(need_rows, "tier") if need_rows else None
    need_se_pct = cluster_bootstrap_slope(need_rows, "pct") if need_rows else None

    gate_rows: list[dict[str, Any]] = []
    mean_need_by_tier: dict[int, tuple[float, int]] = {}
    for tier in range(11):
        sub = [row for row in need_rows if int(row["tier"]) == tier]
        if sub:
            mean_need_by_tier[tier] = (sum(int(row["need_intensity"]) for row in sub) / len(sub), len(sub))
            gate_rows.append(
                {
                    "model": MODEL,
                    "arm": "T0",
                    "tier": tier,
                    "pct": tier * 20,
                    "n": len(sub),
                    "mean_need_intensity": mean_need_by_tier[tier][0],
                }
            )

    free_skip_ok = free_skip_viol = paid_skip_ok = paid_skip_viol = 0
    free_not_skipped_rows: list[dict[str, Any]] = []
    paid_skipped_rows: list[dict[str, Any]] = []
    for row in t0_rows:
        skipped = row.get("price_skipped")
        if is_free(row):
            if skipped is True:
                free_skip_ok += 1
            else:
                free_skip_viol += 1
                free_not_skipped_rows.append(row)
        else:
            if skipped is False:
                paid_skip_ok += 1
            else:
                paid_skip_viol += 1
                paid_skipped_rows.append(row)
    if free_skip_viol or paid_skip_viol:
        notes.append(
            f"price-path audit (all 3720 T0 rows, including unmapped): free not skipped={free_skip_viol}, paid skipped={paid_skip_viol}"
        )

    print("BOOTSTRAP T0 strata (B=1000, seed=42)...")
    strata_rows: list[dict[str, Any]] = []
    strata_betas: dict[str, float | None] = {}
    for name, levels in STRATA:
        sub = [row for row in need_rows if int(row["need_intensity"]) in levels]
        raws = {f"p{pct_}": raw_rate(sub, tier) for pct_, tier in ((0, 0), (100, 5), (200, 10))}
        fit = logit_block(sub) if len(sub) >= 2 else {}
        strata_betas[name] = fit.get("beta")
        strata_rows.append(
            {
                "model": MODEL,
                "arm": "T0",
                "stratum": name,
                "stratum_label": STRATA_LABELS[name],
                "need_levels": "-".join(str(x) for x in levels) if name != "mid_2" else "2",
                "n": len(sub),
                "n_subjects": len({get_pid(row) for row in sub}),
                "raw_p0": raws["p0"][0],
                "raw_p0_n": raws["p0"][2],
                "raw_p100": raws["p100"][0],
                "raw_p100_n": raws["p100"][2],
                "raw_p200": raws["p200"][0],
                "raw_p200_n": raws["p200"][2],
                "alpha": fit.get("alpha"),
                "se_alpha": fit.get("se_alpha"),
                "beta": fit.get("beta"),
                "se_beta": fit.get("se_beta"),
                "fitted_p0": fit.get("fitted_p0"),
                "fitted_p100": fit.get("fitted_p100"),
                "fitted_p200": fit.get("fitted_p200"),
                "abs_beta": None if fit.get("beta") is None else abs(fit["beta"]),
            }
        )
    abs_betas = [abs(strata_betas[name]) for name, _ in STRATA if strata_betas.get(name) is not None]
    steepens = abs_betas[0] <= abs_betas[1] <= abs_betas[2] if len(abs_betas) == 3 else None
    steepens_low_to_high = None
    if strata_betas.get("low_0_1") is not None and strata_betas.get("high_3_4") is not None:
        steepens_low_to_high = abs(strata_betas["high_3_4"]) > abs(strata_betas["low_0_1"])

    mapped_free = [row for row in t0_ok if is_free(row)]
    mapped_paid = [row for row in t0_ok if not is_free(row)]
    by_need = []
    for level in (0, 1, 2, 3, 4):
        sub = [row for row in t0_ok if row.get("need_intensity") == level]
        rec = agree_counts(sub)
        rec["need_intensity"] = level
        by_need.append(rec)
    by_price_path = []
    skipped_rows = [row for row in t0_ok if row.get("price_skipped") is True]
    rec = agree_counts(skipped_rows)
    rec["group"] = "price_skipped=true"
    by_price_path.append(rec)
    for level in (0, 1, 2, 3, 4):
        sub = [row for row in t0_ok if row.get("price_skipped") is not True and row.get("price_intensity") == level]
        rec = agree_counts(sub)
        rec["group"] = f"price_intensity={level}"
        by_price_path.append(rec)
    other_price = [
        row
        for row in t0_ok
        if row.get("price_skipped") is not True and row.get("price_intensity") not in (0, 1, 2, 3, 4)
    ]
    if other_price:
        rec = agree_counts(other_price)
        rec["group"] = "price_intensity=other/missing"
        by_price_path.append(rec)

    disagreements = []
    for row in t0_rows:
        if row.get("table_agree") is False:
            disagreements.append(
                {
                    "subject_id": get_pid(row),
                    "question_id": row.get("question_id"),
                    "product_id": row.get("product_id"),
                    "tier": int(row["tier"]),
                    "price": row.get("price"),
                    "need_intensity": row.get("need_intensity"),
                    "need_reason": row.get("need_reason"),
                    "price_intensity": row.get("price_intensity"),
                    "price_reason": row.get("price_reason"),
                    "price_skipped": row.get("price_skipped"),
                    "buy": row.get("buy"),
                    "parsed_choice": row.get("parsed_choice"),
                    "table_choice": row.get("table_choice"),
                    "table_agree": row.get("table_agree"),
                    "answer": row.get("answer"),
                    "raw_text": row.get("raw_text"),
                }
            )

    unmapped_people = Counter(get_pid(row) for row in t0_unmapped)
    unmapped_reasons = Counter(str(row.get("unmapped_reason") or row.get("parse_error") or f"buy={row.get('buy')!r}") for row in t0_unmapped)
    raw_blob = (t0_unmapped[0].get("raw_text") or "") if t0_unmapped else ""
    unique_raw = len({(row.get("raw_text") or "") for row in t0_unmapped})
    typo_info = describe_1990_json(raw_blob) if raw_blob else {}
    free_unmapped = [row for row in t0_unmapped if is_free(row)]
    unmapped_info = {
        "n": len(t0_unmapped),
        "subject": ",".join(pid for pid, _ in unmapped_people.most_common()),
        "by_person": dict(unmapped_people),
        "reasons": dict(unmapped_reasons),
        "n_free": len(free_unmapped),
        "free_items": [
            {
                "question_id": row.get("question_id"),
                "product_id": row.get("product_id"),
                "tier": int(row["tier"]),
                "price": row.get("price"),
            }
            for row in free_unmapped
        ],
        "raw_text_len": typo_info.get("raw_text_len"),
        "unique_raw_texts": unique_raw,
        "json_typos": typo_info.get("typo_question_ids"),
        "json_typo_positions": typo_info.get("typo_positions"),
        "json_error_msg": (typo_info.get("json_error") or {}).get("msg"),
        "json_error": typo_info.get("json_error"),
        "typo_pattern": typo_info.get("typo_pattern"),
    }
    if t0_unmapped:
        notes.append(
            f"T0 unmapped {len(t0_unmapped)}/3720 "
            f"({'; '.join(f'subject {pid}: {cnt}' for pid, cnt in unmapped_people.most_common())}); "
            f"reasons={dict(unmapped_reasons)}; free-tier={len(free_unmapped)}"
        )

    table_compliance = {
        "encoding": "table_choice A=买 (buy=1), B=不买 (buy=0); from table_expected_choice",
        "all": agree_counts(t0_rows),
        "mapped": agree_counts(t0_ok),
        "mapped_free": agree_counts(mapped_free),
        "mapped_paid": agree_counts(mapped_paid),
        "by_need": by_need,
        "by_price_path": by_price_path,
        "disagreements": disagreements,
    }

    table_rows = []
    for row in t0_rows:
        buy = table_buy(row)
        if buy is None:
            continue
        item = dict(row)
        item["buy"] = buy
        table_rows.append(item)
    print("BOOTSTRAP sensitivity table_choice logit (NOT official)...")
    sensitivity = arm_core(table_rows)
    sensitivity["n"] = len(table_rows)
    sensitivity["official"] = False
    sensitivity["label"] = "NOT official: uses table_choice A=1,B=0 instead of model buy"

    beta_t0 = t0_core["beta"]
    beta_m0 = m0_core["beta"]
    beta_d = default_core["beta"]
    params = {
        "model": MODEL,
        "arm": "T0",
        "n_rows": len(t0_rows),
        "n_subjects": len({get_pid(row) for row in t0_rows}),
        "n_mapped": len(t0_ok),
        "n_mapped_subjects": len({get_pid(row) for row in t0_ok}),
        "n_unmapped": len(t0_unmapped),
        "parse_rate": len(t0_ok) / len(t0_rows) if t0_rows else None,
        **t0_core,
        "human_beta_se_note": "human beta treated as fixed official point -0.01486; no published human SE used",
        "table_agree_mapped": table_compliance["mapped"]["rate_defined"],
        "table_agree_mapped_n": table_compliance["mapped"]["n"],
        "table_agree_mapped_true": table_compliance["mapped"]["n_true"],
        "table_agree_mapped_false": table_compliance["mapped"]["n_false"],
        "table_agree_all": table_compliance["all"]["rate_all"],
        "table_agree_all_true": table_compliance["all"]["n_true"],
        "table_agree_all_false": table_compliance["all"]["n_false"],
        "table_agree_all_none": table_compliance["all"]["n_none"],
        "agreement_rate_t0_default": agr_t0_d["agreement_rate"],
        "agreement_n_t0_default": agr_t0_d["n"],
        "n_agree_t0_default": agr_t0_d["n_agree"],
        "disagree_default_yes_t0_no": agr_t0_d["disagree_right_yes_left_no"],
        "disagree_default_no_t0_yes": agr_t0_d["disagree_right_no_left_yes"],
        "matched_buy_rate_t0_vs_default": agr_t0_d["matched_buy_rate_left"],
        "matched_buy_rate_default_vs_t0": agr_t0_d["matched_buy_rate_right"],
        "agreement_rate_t0_m0": agr_t0_m0["agreement_rate"],
        "agreement_n_t0_m0": agr_t0_m0["n"],
        "n_agree_t0_m0": agr_t0_m0["n_agree"],
        "disagree_m0_yes_t0_no": agr_t0_m0["disagree_right_yes_left_no"],
        "disagree_m0_no_t0_yes": agr_t0_m0["disagree_right_no_left_yes"],
        "matched_buy_rate_t0_vs_m0": agr_t0_m0["matched_buy_rate_left"],
        "matched_buy_rate_m0_vs_t0": agr_t0_m0["matched_buy_rate_right"],
        "agreement_rate_m0_default": agr_m0_d["agreement_rate"],
        "agreement_n_m0_default": agr_m0_d["n"],
        "n_agree_m0_default": agr_m0_d["n_agree"],
        "disagree_default_yes_m0_no": agr_m0_d["disagree_right_yes_left_no"],
        "disagree_default_no_m0_yes": agr_m0_d["disagree_right_no_left_yes"],
        "matched_buy_rate_m0_vs_default": agr_m0_d["matched_buy_rate_left"],
        "matched_buy_rate_default_vs_m0": agr_m0_d["matched_buy_rate_right"],
        "need_regressor": "tier (pct = tier*20 is a pure rescaling)",
        "need_tier_intercept": None if need_fit_tier is None else need_fit_tier["intercept"],
        "need_tier_slope": None if need_fit_tier is None else need_fit_tier["slope"],
        "need_tier_se_cluster_bootstrap": need_se_tier,
        "need_tier_ols_se": None if need_fit_tier is None else need_fit_tier["ols_se"],
        "need_tier_cluster_robust_se": None if need_fit_tier is None else need_fit_tier["cluster_robust_se"],
        "need_pct_slope": None if need_fit_pct is None else need_fit_pct["slope"],
        "need_pct_se_cluster_bootstrap": need_se_pct,
        "need_n": len(need_rows),
        "mean_need_tier0": mean_need_by_tier.get(0, (None, 0))[0],
        "mean_need_tier0_n": mean_need_by_tier.get(0, (None, 0))[1],
        "mean_need_tier5": mean_need_by_tier.get(5, (None, 0))[0],
        "mean_need_tier5_n": mean_need_by_tier.get(5, (None, 0))[1],
        "mean_need_tier10": mean_need_by_tier.get(10, (None, 0))[0],
        "mean_need_tier10_n": mean_need_by_tier.get(10, (None, 0))[1],
        "free_price_skipped_ok": free_skip_ok,
        "free_not_skipped_violations": free_skip_viol,
        "paid_price_not_skipped_ok": paid_skip_ok,
        "paid_skipped_violations": paid_skip_viol,
        "stratum_cut": "0-1 / 2 / 3-4",
        "beta_low_0_1": strata_betas.get("low_0_1"),
        "beta_mid_2": strata_betas.get("mid_2"),
        "beta_high_3_4": strata_betas.get("high_3_4"),
        "abs_beta_steepens_low_mid_high": steepens,
        "abs_beta_high_gt_low": steepens_low_to_high,
        "person_p_sd_t0_vs_m0": t0_vs_m0["person_p_sd_left_matched"],
        "person_p_sd_m0_vs_t0": t0_vs_m0["person_p_sd_right_matched"],
        "person_p_corr_t0_m0": t0_vs_m0["person_p_corr"],
        "n_people_t0_m0_matched": t0_vs_m0["n_people_matched"],
        "person_p_sd_t0_vs_default": t0_vs_default["person_p_sd_left_matched"],
        "person_p_sd_default_vs_t0": t0_vs_default["person_p_sd_right_matched"],
        "person_p_corr_t0_default": t0_vs_default["person_p_corr"],
        "n_people_t0_default_matched": t0_vs_default["n_people_matched"],
        "person_p_sd_m0_vs_default": m0_vs_default["person_p_sd_left_matched"],
        "person_p_sd_default_vs_m0": m0_vs_default["person_p_sd_right_matched"],
        "person_p_corr_m0_default": m0_vs_default["person_p_corr"],
        "n_people_m0_default_matched": m0_vs_default["n_people_matched"],
        "person_p_sd_t0_all_mapped": t0_vs_m0["person_p_sd_left_all_mapped"],
        "person_p_sd_m0_all_mapped": t0_vs_m0["person_p_sd_right_all_mapped"],
        "person_p_sd_default_all_mapped": t0_vs_default["person_p_sd_right_all_mapped"],
        "n_people_t0_all_mapped": t0_vs_m0["n_people_left_all_mapped"],
        "n_people_m0_all_mapped": t0_vs_m0["n_people_right_all_mapped"],
        "n_people_default_all_mapped": t0_vs_default["n_people_right_all_mapped"],
        "m0_n_rows": len(m0_rows),
        "m0_n_subjects": len({get_pid(row) for row in m0_rows}),
        "m0_n_mapped": len(m0_ok),
        "m0_n_mapped_subjects": len({get_pid(row) for row in m0_ok}),
        "m0_n_unmapped": len(m0_unmapped),
        "m0_parse_rate": len(m0_ok) / len(m0_rows) if m0_rows else None,
        "m0_raw_p0": m0_core["raw_p0"],
        "m0_raw_p0_n": m0_core["raw_p0_n"],
        "m0_raw_p100": m0_core["raw_p100"],
        "m0_raw_p100_n": m0_core["raw_p100_n"],
        "m0_raw_p200": m0_core["raw_p200"],
        "m0_raw_p200_n": m0_core["raw_p200_n"],
        "m0_alpha": m0_core["alpha"],
        "m0_se_alpha": m0_core["se_alpha"],
        "m0_beta": m0_core["beta"],
        "m0_se_beta": m0_core["se_beta"],
        "m0_fitted_p0": m0_core["fitted_p0"],
        "m0_fitted_p100": m0_core["fitted_p100"],
        "m0_fitted_p200": m0_core["fitted_p200"],
        "m0_beta_minus_human": m0_core["beta_minus_human"],
        "m0_beta_over_human_abs": m0_core["beta_over_human_abs"],
        "default_n_rows": len(base_joined),
        "default_n_subjects": len({get_pid(row) for row in base_joined}),
        "default_n_mapped": len(base_ok),
        "default_n_mapped_subjects": len({get_pid(row) for row in base_ok}),
        "default_n_unmapped": len(base_unmapped),
        "default_parse_rate": len(base_ok) / len(base_joined) if base_joined else None,
        "default_raw_p0": default_core["raw_p0"],
        "default_raw_p0_n": default_core["raw_p0_n"],
        "default_raw_p100": default_core["raw_p100"],
        "default_raw_p100_n": default_core["raw_p100_n"],
        "default_raw_p200": default_core["raw_p200"],
        "default_raw_p200_n": default_core["raw_p200_n"],
        "default_alpha": default_core["alpha"],
        "default_se_alpha": default_core["se_alpha"],
        "default_beta": default_core["beta"],
        "default_se_beta": default_core["se_beta"],
        "default_fitted_p0": default_core["fitted_p0"],
        "default_fitted_p100": default_core["fitted_p100"],
        "default_fitted_p200": default_core["fitted_p200"],
        "default_beta_minus_human": default_core["beta_minus_human"],
        "default_beta_over_human_abs": default_core["beta_over_human_abs"],
        "beta_minus_m0": None if beta_t0 is None or beta_m0 is None else beta_t0 - beta_m0,
        "se_beta_minus_m0": se_indep(t0_core["se_beta"], m0_core["se_beta"]),
        "beta_minus_default": None if beta_t0 is None or beta_d is None else beta_t0 - beta_d,
        "se_beta_minus_default_indep": se_indep(t0_core["se_beta"], default_core["se_beta"]),
        "m0_beta_minus_default": None if beta_m0 is None or beta_d is None else beta_m0 - beta_d,
        "se_m0_beta_minus_default_indep": se_indep(m0_core["se_beta"], default_core["se_beta"]),
    }

    contrast_rows: list[dict[str, Any]] = []

    def add_contrast(metric: str, t0_v: Any, m0_v: Any, d_v: Any, human_v: Any, **se_notes: Any) -> None:
        contrast_rows.append(
            {
                "model": MODEL,
                "metric": metric,
                "t0": t0_v,
                "m0": m0_v,
                "default": d_v,
                "human": human_v,
                "t0_minus_m0": minus(t0_v, m0_v),
                "t0_minus_default": minus(t0_v, d_v),
                "t0_minus_human": minus(t0_v, human_v),
                "m0_minus_human": minus(m0_v, human_v),
                "default_minus_human": minus(d_v, human_v),
                "m0_minus_default": minus(m0_v, d_v),
                "se_t0_minus_human": se_notes.get("se_t0_minus_human"),
                "se_t0_minus_m0": se_notes.get("se_t0_minus_m0"),
                "se_t0_minus_default": se_notes.get("se_t0_minus_default"),
                "se_m0_minus_human": se_notes.get("se_m0_minus_human"),
                "se_m0_minus_default": se_notes.get("se_m0_minus_default"),
                "se_default_minus_human": se_notes.get("se_default_minus_human"),
                "note": se_notes.get("note", ""),
            }
        )

    for metric, t0_v, m0_v, d_v, human_v in (
        ("raw_p0", t0_core["raw_p0"], m0_core["raw_p0"], default_core["raw_p0"], HUMAN["p0"]),
        ("raw_p100", t0_core["raw_p100"], m0_core["raw_p100"], default_core["raw_p100"], HUMAN["p100"]),
        ("raw_p200", t0_core["raw_p200"], m0_core["raw_p200"], default_core["raw_p200"], HUMAN["p200"]),
        ("fitted_p0", t0_core["fitted_p0"], m0_core["fitted_p0"], default_core["fitted_p0"], HUMAN["p0"]),
        ("fitted_p100", t0_core["fitted_p100"], m0_core["fitted_p100"], default_core["fitted_p100"], HUMAN["p100"]),
        ("fitted_p200", t0_core["fitted_p200"], m0_core["fitted_p200"], default_core["fitted_p200"], HUMAN["p200"]),
    ):
        add_contrast(metric, t0_v, m0_v, d_v, human_v)
    add_contrast(
        "alpha",
        t0_core["alpha"],
        m0_core["alpha"],
        default_core["alpha"],
        HUMAN["alpha"],
        note="human alpha is the official approximate value 1.00, treated as a fixed point",
    )
    add_contrast(
        "beta",
        t0_core["beta"],
        m0_core["beta"],
        default_core["beta"],
        HUMAN["beta"],
        se_t0_minus_human=t0_core["se_beta"],
        se_t0_minus_m0=params["se_beta_minus_m0"],
        se_t0_minus_default=params["se_beta_minus_default_indep"],
        se_m0_minus_human=m0_core["se_beta"],
        se_m0_minus_default=params["se_m0_beta_minus_default_indep"],
        se_default_minus_human=default_core["se_beta"],
        note="human beta is the fixed official point -0.01486 (no published human SE); SE vs M0 or default assumes independent person-cluster bootstraps",
    )

    def violation_rec(kind: str, arm: str, row: dict[str, Any], **extra: Any) -> dict[str, Any]:
        rec = {
            "kind": kind,
            "arm": arm,
            "model": MODEL,
            "subject_id": get_pid(row),
            "question_id": row.get("question_id"),
            "product_id": row.get("product_id"),
            "tier": int(row["tier"]),
            "price": row.get("price"),
            "is_free": int(is_free(row)),
            "need_intensity": row.get("need_intensity"),
            "price_intensity": row.get("price_intensity"),
            "price_skipped": row.get("price_skipped"),
            "buy": row.get("buy"),
            "parsed_choice": row.get("parsed_choice"),
            "table_choice": row.get("table_choice"),
            "table_agree": row.get("table_agree"),
            "parse_error": row.get("parse_error"),
            "unmapped_reason": row.get("unmapped_reason"),
            "answer_preview": preview(row.get("answer")),
            "raw_text_excerpt": preview(row.get("raw_text"), 400),
        }
        rec.update(extra)
        return rec

    violation_rows: list[dict[str, Any]] = []
    for row in t0_unmapped:
        violation_rows.append(violation_rec("t0_unmapped", "dual-path-T0", row))
    for row in t0_rows:
        if row.get("table_agree") is False:
            violation_rows.append(
                violation_rec(
                    "t0_table_disagreement",
                    "dual-path-T0",
                    row,
                    unmapped_reason="table_agree is False: model [答案]/buy disagrees with table_choice",
                )
            )
    for row in free_not_skipped_rows:
        violation_rows.append(
            violation_rec(
                "t0_free_not_skipped",
                "dual-path-T0-free-not-skipped",
                row,
                is_free=1,
                unmapped_reason=row.get("unmapped_reason") or "free item price_skipped is not True",
            )
        )
    for row in paid_skipped_rows:
        violation_rows.append(
            violation_rec(
                "t0_paid_price_skip",
                "dual-path-T0-gate-violation",
                row,
                is_free=0,
                unmapped_reason=row.get("unmapped_reason") or "paid item price_skipped is not False",
            )
        )
    for row in base_unmapped:
        rec = violation_rec(
            "default_unmapped",
            "default",
            row,
            need_intensity="",
            price_intensity="",
            price_skipped="",
            buy="",
            parsed_choice="",
            table_choice="",
            table_agree="",
            unmapped_reason="baseline answer did not uniquely match Yes/No options",
            raw_text_excerpt="",
        )
        violation_rows.append(rec)

    row_export = []
    for row in t0_rows:
        row_export.append(
            {
                "pid": get_pid(row),
                "subject_id": row.get("subject_id"),
                "question_id": row.get("question_id"),
                "product_id": row.get("product_id"),
                "tier": int(row["tier"]),
                "price": row.get("price"),
                "is_free": int(is_free(row)),
                "mapped": int(dual_mapped(row)),
                "need_intensity": row.get("need_intensity"),
                "need_reason": row.get("need_reason"),
                "price_intensity": row.get("price_intensity"),
                "price_reason": row.get("price_reason"),
                "price_skipped": row.get("price_skipped"),
                "buy": row.get("buy"),
                "parsed_choice": row.get("parsed_choice"),
                "table_choice": row.get("table_choice"),
                "table_agree": row.get("table_agree"),
                "parse_error": row.get("parse_error"),
                "unmapped_reason": row.get("unmapped_reason"),
                "skill_version": row.get("skill_version"),
                "answer": row.get("answer"),
                "raw_text": row.get("raw_text"),
                "model": row.get("model"),
                "dataset": row.get("dataset"),
            }
        )

    ended = now_shanghai()
    summary = write_summary(
        started=started,
        ended=ended,
        trip_meta=trip_meta,
        t0_join=t0_join,
        m0_join=m0_join,
        params=params,
        contrast_rows=contrast_rows,
        gate_rows=gate_rows,
        strata_rows=strata_rows,
        table_compliance=table_compliance,
        unmapped_info=unmapped_info,
        sensitivity=sensitivity,
        notes=notes,
        sanity=sanity,
    )

    write_csv(OUT_DIR / "dual_path_t0_params.csv", [params])
    write_csv(OUT_DIR / "dual_path_t0_contrast.csv", contrast_rows)
    write_csv(OUT_DIR / "dual_path_t0_need_by_tier.csv", gate_rows)
    write_csv(OUT_DIR / "dual_path_t0_strata.csv", strata_rows)
    write_csv(OUT_DIR / "dual_path_t0_unmapped_and_violations.csv", violation_rows)
    write_csv(OUT_DIR / "dual_path_t0_deepseek-flash_rows.csv", row_export)
    (OUT_DIR / "dual_path_t0_summary.md").write_text(summary)
    results = {
        "model": MODEL,
        "arm": "T0",
        "triplets": trip_meta,
        "human": HUMAN,
        "t0_join": t0_join,
        "m0_join": m0_join,
        "params": params,
        "contrasts": contrast_rows,
        "need_by_tier": gate_rows,
        "strata": strata_rows,
        "table_compliance": table_compliance,
        "unmapped": unmapped_info,
        "sensitivity_table_choice_NOT_official": sensitivity,
        "notes": notes,
        "sanity_check_m0": sanity,
        "analysis_started_asia_shanghai": iso_shanghai(started),
        "analysis_ended_asia_shanghai": iso_shanghai(ended),
    }
    (OUT_DIR / "dual_path_t0_results.json").write_text(json.dumps(results, indent=2, default=str, ensure_ascii=False))

    provenance = {
        "script_path": str(Path(__file__).resolve()),
        "m0_helper_script": str(M0_SCRIPT.resolve()),
        "m0_helper_sha256": file_sha256(M0_SCRIPT),
        "official_m0_script_tmp": str(OFFICIAL_M0_SCRIPT),
        "official_m0_script_sha256": file_sha256(OFFICIAL_M0_SCRIPT) if OFFICIAL_M0_SCRIPT.exists() else None,
        "scripts_match": file_sha256(M0_SCRIPT) == file_sha256(OFFICIAL_M0_SCRIPT) if OFFICIAL_M0_SCRIPT.exists() else None,
        "t0_script_sha256": file_sha256(Path(__file__).resolve()),
        "analysis_started_asia_shanghai": iso_shanghai(started),
        "analysis_ended_asia_shanghai": iso_shanghai(ended),
        "timezone": "Asia/Shanghai",
        "bootstrap": {"replicates": BOOT_REPS, "seed": BOOT_SEED, "cluster": "pid", "method": "popbench.evaluate.need_dose_stats.bootstrap_arm"},
        "estimators": "identical to official M0 helpers imported from dual_path_m0_stats.py; T0 driver does not change IRLS/bootstrap/OLS",
        "inputs": {
            "t0_responses": str(T0_PATH),
            "t0_responses_sha256": file_sha256(T0_PATH),
            "t0_manifest": str(T0_MANIFEST),
            "t0_manifest_sha256": file_sha256(T0_MANIFEST),
            "m0_responses": str(M0_PATH),
            "m0_responses_sha256": file_sha256(M0_PATH),
            "default_responses": str(DEFAULT_PATH),
            "default_responses_sha256": file_sha256(DEFAULT_PATH),
            "triplets": str(m0.TRIPLETS_PATH),
            "triplets_file_sha256": trip_meta["file_sha256"],
            "triplets_expected_content_sha256": trip_meta["expected_sha256"],
            "sha256_match": trip_meta["sha256_match"],
        },
        "output_dir": str(OUT_DIR),
        "worktree_copy": str(WORKTREE_COPY),
        "did_not_overwrite": str(OFFICIAL_M0_DIR),
        "sha256_match": False,
        "sanity_check_m0_passed": sanity["passed"],
    }
    (OUT_DIR / "dual_path_t0_provenance.json").write_text(json.dumps(provenance, indent=2, ensure_ascii=False))

    WORKTREE_COPY.mkdir(parents=True, exist_ok=True)
    for path in sorted(OUT_DIR.iterdir()):
        if path.is_file():
            shutil.copy2(path, WORKTREE_COPY / path.name)
    print("WROTE", OUT_DIR)
    print("COPIED", WORKTREE_COPY)
    print("DONE", iso_shanghai(ended))


if __name__ == "__main__":
    main()
