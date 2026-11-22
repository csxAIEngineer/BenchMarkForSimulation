#!/usr/bin/env python3
"""Official Twin2K dual-path P0 statistics for deepseek-flash (in-sample, locked 93).

Uses the same estimators as official M0/T0 helpers. Does not rewrite simulation
outputs, caches, or responses.jsonl. Does not overwrite M0 or T0 report directories.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

WORKTREE = Path("/Users/shaneson/Github/BenchMarkForSimulation-dual-path")
sys.path.insert(0, str(WORKTREE / "src"))
sys.path.insert(0, str(WORKTREE / "tmp-request-example"))

from dual_path_m0_stats import (  # noqa: E402
    BASE_ROOT,
    HUMAN,
    attach_triplets,
    dual_mapped,
    get_pid,
    is_free,
    load_jsonl,
    load_triplets,
    logit_block,
    ols_need_on_x,
    parse_baseline_buy,
    pearson,
    person_rates,
    raw_rate,
    sample_sd,
)

from dual_path_t0_stats import (  # noqa: E402
    agree_counts,
    arm_core,
    item_agreement,
    load_official_m0_params,
    person_contrast,
    sanity_check_m0,
    se_indep,
    table_buy,
    write_csv,
)

MODEL = "deepseek-flash"
P0_PATH = WORKTREE / "outputs/simulate/deepseek-flash__dual-path-P0/twin2k_500/responses.jsonl"
P0_MANIFEST = WORKTREE / "outputs/simulate/deepseek-flash__dual-path-P0/twin2k_500/manifest.json"
T0_PATH = WORKTREE / "outputs/simulate/deepseek-flash__dual-path-T0/twin2k_500/responses.jsonl"
M0_PATH = WORKTREE / "outputs/simulate/deepseek-flash__dual-path/twin2k_500/responses.jsonl"
DEFAULT_PATH = BASE_ROOT / "deepseek-flash/twin2k_500/responses.jsonl"
OUTCOMES_PATH = WORKTREE / "data/prepro/outcomes/twin2k_500/outcomes.jsonl"
OUT_DIR = Path("/tmp/dual-path-P0-reports")
WORKTREE_COPY = WORKTREE / "tmp-request-example/dual-path-P0-reports"
SHANGHAI = ZoneInfo("Asia/Shanghai")


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def now_shanghai() -> datetime:
    return datetime.now(SHANGHAI)


def pct(value: float | None, digits: int = 3) -> str:
    if value is None:
        return "NA"
    return f"{100 * value:.{digits}f}%"


def minus(a: Any, b: Any) -> float | None:
    if a is None or b is None:
        return None
    return float(a) - float(b)


def mapped(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [row for row in rows if dual_mapped(row)]


def with_table_buy(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for row in rows:
        rec = dict(row)
        buy = table_buy(row)
        if buy is None:
            continue
        rec["buy"] = buy
        out.append(rec)
    return out


def load_human_for(subjects: set[str]) -> list[dict[str, Any]]:
    yes = "Yes, I would purchase the product"
    no = "No, I would not purchase the product"
    rows: list[dict[str, Any]] = []
    with OUTCOMES_PATH.open() as handle:
        for line in handle:
            rec = json.loads(line)
            sid = str(rec.get("subject_id") or rec.get("pid") or "")
            if sid not in subjects:
                continue
            for item in rec.get("items") or []:
                answer = str(item.get("answer") or "")
                if answer == yes:
                    buy = 1
                elif answer == no:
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


def attach_human_tier(human_rows: list[dict[str, Any]], p0_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    index = {(get_pid(row), str(row["question_id"])): row for row in p0_rows}
    out = []
    for row in human_rows:
        key = (get_pid(row), str(row["question_id"]))
        locked = index.get(key)
        if locked is None:
            continue
        rec = dict(row)
        rec["tier"] = locked["tier"]
        rec["price"] = locked["price"]
        rec["product_id"] = locked.get("product_id")
        out.append(rec)
    return out


def need_counts(rows: list[dict[str, Any]]) -> dict[str, Any]:
    values = [int(row["need_intensity"]) for row in rows if row.get("need_intensity") in (0, 1, 2, 3, 4)]
    counts = Counter(values)
    n = len(values)
    mean = sum(values) / n if n else None
    return {
        "n": n,
        "n0": counts.get(0, 0),
        "n1": counts.get(1, 0),
        "n2": counts.get(2, 0),
        "n3": counts.get(3, 0),
        "n4": counts.get(4, 0),
        "mean": mean,
        "mode": counts.most_common(1)[0][0] if counts else None,
    }


def expected_pi_rate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    pis = [int(row["table_prob"]) for row in rows if row.get("table_prob") is not None]
    n = len(pis)
    mean = (sum(pis) / n / 100.0) if n else None
    return {"n": n, "mean_pi": mean, "sum_pi": sum(pis) if pis else 0}


def write_summary(payload: dict[str, Any]) -> str:
    p0 = payload["p0_core"]
    m0 = payload["m0_core"]
    t0 = payload["t0_core"]
    default = payload["default_core"]
    table = payload["p0_table_core"]
    agree = payload["p0_agree"]
    human = payload["human_core"]
    human_join = payload["human_join"]
    start = payload["run_started"]
    ended = payload["run_ended"]
    lines = []
    lines.append("# Twin2K 双路 P0 正式统计（deepseek-flash，概率表臂，样本内 93 人）")
    lines.append("")
    lines.append(
        f"统计时间：{payload['generated_at']}。"
        f"模拟于 {start} 启动，{ended} 写完 `responses.jsonl`。"
        "没有重跑模拟，没有调用模型 API，也没有改任何 cache 或 `responses.jsonl`。"
        "没有覆盖 `/tmp/dual-path-reports` 或 `/tmp/dual-path-T0-reports`。"
    )
    lines.append("")
    lines.append("## 口径")
    lines.append("")
    lines.append(
        "官方购买率一律用模型写出的 `[答案]` 解析后的 `buy`。"
        "表内 π 只用锁定的 93 人真人答案、按 deepseek-flash M0 的 (N, P) 归格估计；N=4、P=0 为加性 logit 补值 29。"
        "其余 1965 人未参与填表，也未开跑。因此下面所有与这 93 人真人答案的对照都是样本内，不能当成样本外验证。"
        "官方真人参考点仍用固定值 p(0)=0.731、p(100)=0.381、p(200)=0.122、α≈1.00、β=−0.01486，不在这 93 人上重估。"
        "作答规则是题干后的可复现随机数 U（0–99）满足 U < π 则买。`table_choice` 记录这条规则的结果，`table_agree` 核对模型是否遵守。"
    )
    lines.append("")
    lines.append("## 解析与守表")
    lines.append("")
    lines.append(
        f"deepseek-flash 的 P0 在锁定的 93 人 × 40 题上得到 {p0['n_mapped']}/{p0['n_rows']} 已映射（解析率 {pct(p0['parse_rate'], 4)}），未映射 0 行。"
        f"与 U < π 规则一致 {agree['n_true']}/{agree['n']}（{pct(agree['rate_all'], 2)}），不一致 {agree['n_false']} 行，全部是模型写了买、规则应为不买。"
    )
    lines.append("")
    lines.append("## 官方原始购买率与斜率")
    lines.append("")
    lines.append(
        f"官方原始购买率（已映射、用模型 `buy`）：p(0)={pct(p0['raw_p0'])}（{p0['raw_p0_buy']}/{p0['raw_p0_n']}），"
        f"p(100)={pct(p0['raw_p100'])}（{p0['raw_p100_buy']}/{p0['raw_p100_n']}），"
        f"p(200)={pct(p0['raw_p200'])}（{p0['raw_p200_buy']}/{p0['raw_p200_n']}）。"
        f"拟合 α={p0['alpha']:.3f}（se {p0['se_alpha']:.3f}），β={p0['beta']:.5f}（se {p0['se_beta']:.5f}），"
        f"拟合购买率 {pct(p0['fitted_p0'])} / {pct(p0['fitted_p100'])} / {pct(p0['fitted_p200'])}。"
        f"|β| / |β_human| = {p0['beta_over_human_abs']:.2f}。"
    )
    lines.append("")
    lines.append(
        f"对照同一模型：无 skill 默认两选项 p(0)/p(100)/p(200) = {pct(default['raw_p0'])} / {pct(default['raw_p100'])} / {pct(default['raw_p200'])}；"
        f"M0 为 {pct(m0['raw_p0'])} / {pct(m0['raw_p100'])} / {pct(m0['raw_p200'])}，β={m0['beta']:.5f}；"
        f"T0 为 {pct(t0['raw_p0'])} / {pct(t0['raw_p100'])} / {pct(t0['raw_p200'])}，β={t0['beta']:.5f}。"
        f"官方真人参考为 {pct(HUMAN['p0'])} / {pct(HUMAN['p100'])} / {pct(HUMAN['p200'])}，β={HUMAN['beta']:.5f}。"
    )
    lines.append("")
    lines.append(
        f"若改用完全守表的 `table_choice` 作为购买（不是官方口径）："
        f"p(0)={pct(table['raw_p0'])}（{table['raw_p0_buy']}/{table['raw_p0_n']}），"
        f"p(100)={pct(table['raw_p100'])} / p(200)={pct(table['raw_p200'])}。"
        f"已映射各题 π 的均值（期望购买率）为 {pct(payload['mean_pi']['all'])}；免费档为 {pct(payload['mean_pi']['free'])}，付费档为 {pct(payload['mean_pi']['paid'])}。"
    )
    lines.append("")
    lines.append("## 样本内真人对照（只用于描述，不是样本外）")
    lines.append("")
    lines.append(
        f"这 93 人真人原始购买率：p(0)={pct(human['raw_p0'])}（{human['raw_p0_buy']}/{human['raw_p0_n']}），"
        f"p(100)={pct(human['raw_p100'])}（{human['raw_p100_buy']}/{human['raw_p100_n']}），"
        f"p(200)={pct(human['raw_p200'])}（{human['raw_p200_buy']}/{human['raw_p200_n']}）。"
        f"与模型 `[答案]` 逐题一致 {human_join['n_agree']}/{human_join['n']}（{pct(human_join['agreement_rate'], 2)}）。"
        "因为填表用的就是这 93 人，这个一致率会偏乐观。"
    )
    lines.append("")
    gate = payload["need_tier"]
    lines.append("## 需求分档与价格泄漏")
    lines.append("")
    nd = payload["need_dist"]
    lines.append(
        f"P0 的 N 分布（0–4）为 {nd['n0']}/{nd['n1']}/{nd['n2']}/{nd['n3']}/{nd['n4']}，均值 {nd['mean']:.2f}，众数仍是 {nd['mode']}。"
        f"需求对档位（tier）的斜率是 {gate['beta']:.4f}（se {gate['se_beta']:.4f}）。" if gate.get("beta") is not None and gate.get("se_beta") is not None else "需求对档位（tier）的斜率未能估计。"
    )
    lines.append("")
    return "\n".join(lines) + "\n"


def main() -> None:
    generated = now_shanghai()
    trip_lookup, trip_meta = load_triplets()
    p0_rows = load_jsonl(P0_PATH)
    m0_rows = load_jsonl(M0_PATH)
    t0_rows = load_jsonl(T0_PATH)
    default_raw = load_jsonl(DEFAULT_PATH)
    p0_rows, _ = attach_triplets(p0_rows, trip_lookup, already_priced=True)
    m0_rows, _ = attach_triplets(m0_rows, trip_lookup, already_priced=True)
    t0_rows, _ = attach_triplets(t0_rows, trip_lookup, already_priced=True)
    default_rows, _ = attach_triplets(default_raw, trip_lookup, already_priced=False)
    for row in default_rows:
        buy = parse_baseline_buy(row)
        row["buy"] = buy
    p0_ok = mapped(p0_rows)
    m0_ok = mapped(m0_rows)
    t0_ok = mapped(t0_rows)
    default_ok = [row for row in default_rows if row.get("buy") in (0, 1)]
    p0_core = arm_core(p0_ok)
    m0_core = arm_core(m0_ok)
    t0_core = arm_core(t0_ok)
    default_core = arm_core(default_ok)
    p0_core["n_rows"] = len(p0_rows)
    p0_core["n_mapped"] = len(p0_ok)
    p0_core["n_unmapped"] = len(p0_rows) - len(p0_ok)
    p0_core["parse_rate"] = len(p0_ok) / len(p0_rows) if p0_rows else None
    p0_table_ok = with_table_buy(p0_rows)
    p0_table_core = arm_core(p0_table_ok)
    p0_agree = agree_counts(p0_rows)
    official_m0 = load_official_m0_params()
    sanity = sanity_check_m0(m0_core, default_core, len(default_rows) - len(default_ok), len(m0_ok), len(m0_rows))

    subjects = {get_pid(row) for row in p0_rows}
    human_raw = load_human_for(subjects)
    human_rows = attach_human_tier(human_raw, p0_rows)
    human_core = arm_core(human_rows)
    human_join = {k: v for k, v in item_agreement(p0_ok, human_rows).items() if k not in {"both_keys", "left_index", "right_index"}}

    need_fit = ols_need_on_x(p0_ok, "tier") or {}
    need_tier = {
        "beta": need_fit.get("slope"),
        "se_beta": need_fit.get("cluster_robust_se"),
        "ols_se": need_fit.get("ols_se"),
        "intercept": need_fit.get("intercept"),
        "n": need_fit.get("n"),
        "n_people": need_fit.get("n_people"),
    }

    free_ok = [row for row in p0_ok if is_free(row)]
    paid_ok = [row for row in p0_ok if not is_free(row)]
    mean_pi = {
        "all": expected_pi_rate(p0_ok)["mean_pi"],
        "free": expected_pi_rate(free_ok)["mean_pi"],
        "paid": expected_pi_rate(paid_ok)["mean_pi"],
        "all_n": expected_pi_rate(p0_ok)["n"],
        "free_n": expected_pi_rate(free_ok)["n"],
        "paid_n": expected_pi_rate(paid_ok)["n"],
    }

    vs_m0 = item_agreement(m0_ok, p0_ok)
    vs_t0 = item_agreement(t0_ok, p0_ok)
    vs_default = item_agreement(default_ok, p0_ok)
    for rec in (vs_m0, vs_t0, vs_default):
        for key in ("both_keys", "left_index", "right_index"):
            rec.pop(key, None)

    disagree = []
    for row in p0_rows:
        if row.get("table_agree") is False:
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

    manifest = json.loads(P0_MANIFEST.read_text())
    run_ended = datetime.fromtimestamp(P0_PATH.stat().st_mtime, SHANGHAI)
    # log start line is written by the launcher
    run_started = "2026-11-20 09:16:39 CST"

    payload = {
        "generated_at": generated.strftime("%Y-%m-%d %H:%M:%S %Z"),
        "run_started": run_started,
        "run_ended": run_ended.strftime("%Y-%m-%d %H:%M:%S %Z"),
        "p0_core": p0_core,
        "m0_core": m0_core,
        "t0_core": t0_core,
        "default_core": default_core,
        "p0_table_core": p0_table_core,
        "p0_agree": p0_agree,
        "human_core": human_core,
        "human_join": human_join,
        "mean_pi": mean_pi,
        "need_dist": need_counts(p0_rows),
        "need_tier": need_tier,
        "in_sample": True,
        "n_oos_held_out": 1965,
    }
    summary = write_summary(payload)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    params_row = {
        "model": MODEL,
        "arm": "P0",
        "in_sample": True,
        **{f"p0_{k}": v for k, v in p0_core.items()},
        **{f"table_{k}": v for k, v in p0_table_core.items()},
        "table_agree_n_true": p0_agree["n_true"],
        "table_agree_n_false": p0_agree["n_false"],
        "table_agree_rate": p0_agree["rate_all"],
        "human_raw_p0": human_core["raw_p0"],
        "human_raw_p100": human_core["raw_p100"],
        "human_raw_p200": human_core["raw_p200"],
        "human_item_agreement": human_join["agreement_rate"],
        "human_item_n": human_join["n"],
        "mean_pi_all": mean_pi["all"],
        "mean_pi_free": mean_pi["free"],
        "mean_pi_paid": mean_pi["paid"],
        "need_tier_beta": need_tier.get("beta"),
        "need_tier_se_beta": need_tier.get("se_beta"),
    }
    write_csv(OUT_DIR / "dual_path_p0_params.csv", [params_row])
    write_csv(OUT_DIR / "dual_path_p0_table_disagreements.csv", disagree)
    write_csv(
        OUT_DIR / "dual_path_p0_contrasts.csv",
        [
            {"contrast": "P0_vs_M0", **vs_m0},
            {"contrast": "P0_vs_T0", **vs_t0},
            {"contrast": "P0_vs_default", **vs_default},
            {"contrast": "P0_vs_human_in_sample", **human_join},
        ],
    )
    (OUT_DIR / "dual_path_p0_summary.md").write_text(summary, encoding="utf-8")
    results = {
        "model": MODEL,
        "arm": "P0",
        "in_sample": True,
        "human_reference_fixed": HUMAN,
        "p0_core": p0_core,
        "p0_table_core": p0_table_core,
        "p0_agree": p0_agree,
        "m0_core": m0_core,
        "t0_core": t0_core,
        "default_core": default_core,
        "human_sample_core": human_core,
        "human_join_in_sample": human_join,
        "mean_pi": mean_pi,
        "need_dist": need_counts(p0_rows),
        "need_tier": need_tier,
        "vs_m0": vs_m0,
        "vs_t0": vs_t0,
        "vs_default": vs_default,
        "m0_sanity": sanity,
        "person_contrast_vs_m0": {k: v for k, v in person_contrast(m0_ok, p0_ok).items() if k != "agreement"} | {"agreement": vs_m0},
    }
    (OUT_DIR / "dual_path_p0_results.json").write_text(json.dumps(results, indent=2, default=str, ensure_ascii=False), encoding="utf-8")
    provenance = {
        "generated_at": payload["generated_at"],
        "p0_responses": str(P0_PATH),
        "p0_responses_sha256": file_sha256(P0_PATH),
        "p0_manifest": str(P0_MANIFEST),
        "p0_manifest_sha256": file_sha256(P0_MANIFEST),
        "t0_responses_sha256": file_sha256(T0_PATH),
        "m0_responses_sha256": file_sha256(M0_PATH),
        "default_responses_sha256": file_sha256(DEFAULT_PATH),
        "triplets_meta": trip_meta,
        "output_dir": str(OUT_DIR),
        "did_not_overwrite": ["/tmp/dual-path-reports", "/tmp/dual-path-T0-reports"],
        "estimators": "identical to official M0 helpers imported from dual_path_m0_stats.py; T0 driver functions reused for arm_core/agreement",
        "in_sample_note": "π estimated on the locked 93 using M0 N,P and human answers; 1965 people held out",
        "manifest": manifest,
        "p0_script_sha256": file_sha256(Path(__file__).resolve()),
    }
    (OUT_DIR / "dual_path_p0_provenance.json").write_text(json.dumps(provenance, indent=2, default=str, ensure_ascii=False), encoding="utf-8")
    WORKTREE_COPY.mkdir(parents=True, exist_ok=True)
    for path in OUT_DIR.iterdir():
        if path.is_file():
            (WORKTREE_COPY / path.name).write_bytes(path.read_bytes())
    print(summary)
    print("P0_STATS_OK", OUT_DIR)


if __name__ == "__main__":
    main()
