#!/usr/bin/env python3
"""Official Twin2K dual-path P0-oos100 statistics for deepseek-flash.

Out-of-sample test of the frozen P0 π table (fit on the locked 93 only)
on a seed-42 random draw of 100 people from the held-out 1965.

Uses the same estimators as official M0/T0/P0 helpers. Does not rewrite
simulation outputs, caches, or responses.jsonl. Does not overwrite
in-sample P0, M0, or T0 report directories, official triplets, or
official sample.json.
"""
from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

WORKTREE = Path("/Users/shaneson/Github/BenchMarkForSimulation-dual-path")
sys.path.insert(0, str(WORKTREE / "src"))
sys.path.insert(0, str(WORKTREE / "tmp-request-example"))

from dual_path_m0_stats import (  # noqa: E402
    HUMAN,
    attach_triplets,
    dual_mapped,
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

MODEL = "deepseek-flash"
OOS_PATH = WORKTREE / "outputs/simulate/deepseek-flash__dual-path-P0-oos100/twin2k_500/responses.jsonl"
OOS_MANIFEST = WORKTREE / "outputs/simulate/deepseek-flash__dual-path-P0-oos100/twin2k_500/manifest.json"
OOS_TRIPLETS = WORKTREE / "tmp-request-example/p0-oos100/triplets_p0_oos100.parquet"
OOS_SAMPLE = WORKTREE / "tmp-request-example/p0-oos100/sample_p0_oos100.json"
OOS_PROVENANCE = WORKTREE / "tmp-request-example/p0-oos100/provenance.json"
INSAMPLE_P0_PATH = WORKTREE / "outputs/simulate/deepseek-flash__dual-path-P0/twin2k_500/responses.jsonl"
INSAMPLE_P0_MANIFEST = WORKTREE / "outputs/simulate/deepseek-flash__dual-path-P0/twin2k_500/manifest.json"
INSAMPLE_RESULTS = Path("/tmp/dual-path-P0-reports/dual_path_p0_results.json")
OFFICIAL_TRIPLETS = WORKTREE / "outputs/evaluate/triplets.parquet"
OFFICIAL_SAMPLE = WORKTREE / "outputs/prepro/twin2k_500/sample.json"
M0_PATH = WORKTREE / "outputs/simulate/deepseek-flash__dual-path/twin2k_500/responses.jsonl"
T0_PATH = WORKTREE / "outputs/simulate/deepseek-flash__dual-path-T0/twin2k_500/responses.jsonl"
OUT_DIR = Path("/tmp/dual-path-P0-oos100-reports")
WORKTREE_COPY = WORKTREE / "tmp-request-example/dual-path-P0-oos100-reports"

EXPECTED = {
    "oos_triplets_content_sha256": "dc27d134abcdcec2c631c5c21860d5156c1797adbed7c3a5ecf3f941274d616a",
    "oos_triplets_file_sha256": "266048a1f02cbe5e6a2cf6a4dd698471ff1fd36119f38bd8367f8d35f636fd16",
    "insample_p0_responses_sha256": "c66804173eb8e06094196c43cc13282f105cb7fd3be01a9776670eedb29b1a15",
    "insample_p0_manifest_sha256": "b49ad90505fb91418e65b7a78fccf813fc26ca22cd4182dd85b43dc5a53a2062",
    "official_sample_sha256": "abc05542a2672196a1f1a3e1d563404d08a92c96e87a7ca568a8bbb12689dbfd",
    "official_triplets_file_sha256": "a175daab268d7c442e55e97725aa794f1dd85e470325ea16f16e9aba559c0061",
}

PROTECTED_BEFORE: dict[str, dict[str, Any]] = {}


def snapshot(path: Path) -> dict[str, Any]:
    stat = path.stat()
    return {
        "path": str(path),
        "size": stat.st_size,
        "mtime": stat.st_mtime,
        "sha256": file_sha256(path),
    }


def load_oos_triplets() -> tuple[dict[tuple[str, str], dict[str, Any]], dict[str, Any]]:
    file_sha = file_sha256(OOS_TRIPLETS)
    frame = pd.read_parquet(OOS_TRIPLETS)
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
    prov = json.loads(OOS_PROVENANCE.read_text())
    meta = {
        "path": str(OOS_TRIPLETS),
        "file_sha256": file_sha,
        "expected_file_sha256": EXPECTED["oos_triplets_file_sha256"],
        "file_sha256_match": file_sha == EXPECTED["oos_triplets_file_sha256"],
        "content_sha256": prov.get("content_sha256"),
        "expected_content_sha256": EXPECTED["oos_triplets_content_sha256"],
        "content_sha256_match": prov.get("content_sha256") == EXPECTED["oos_triplets_content_sha256"],
        "n_rows": int(len(frame)),
        "n_subjects": int(frame["pid"].nunique()),
        "n_products": int(frame["product_id"].nunique()),
        "n_free": int(((frame["tier"] == 0) & (frame["price"] == "0.00")).sum()),
    }
    return lookup, meta


def write_summary(payload: dict[str, Any]) -> str:
    oos = payload["oos_core"]
    table = payload["oos_table_core"]
    agree = payload["oos_agree"]
    human = payload["human_core"]
    human_join = payload["human_join"]
    ins = payload["insample_p0_core"]
    ins_human = payload["insample_human_core"]
    m0 = payload["m0_core"]
    t0 = payload["t0_core"]
    default = payload["default_core"]
    lines = []
    lines.append("# Twin2K 双路 P0 正式统计（deepseek-flash，概率表臂，样本外 100 人）")
    lines.append("")
    lines.append(
        f"统计时间：{payload['generated_at']}。"
        f"模拟于 {payload['run_started']} 启动，{payload['run_ended']} 写完 `responses.jsonl`。"
        "没有重跑模拟，没有调用模型 API，也没有改任何 cache 或 `responses.jsonl`。"
        "没有覆盖 `/tmp/dual-path-P0-reports`、`/tmp/dual-path-reports` 或 `/tmp/dual-path-T0-reports`。"
        "也没有改官方 `triplets.parquet` 或官方 `sample.json`。"
    )
    lines.append("")
    lines.append("## 口径")
    lines.append("")
    lines.append(
        "这是对冻结 π 表的样本外测试：表内概率仍只用锁定的 93 人真人答案、按 deepseek-flash M0 的 (N, P) 归格估计，"
        "N=4、P=0 为加性 logit 补值 29；这 100 人来自其余 1965 人，种子 42，没有参与填表，也没有用来重估 π。"
        "官方购买率一律用模型写出的 `[答案]` 解析后的 `buy`。"
        "官方真人参考点仍用固定值 p(0)=0.731、p(100)=0.381、p(200)=0.122、α≈1.00、β=−0.01486，不在这 100 人上重估。"
        "这 100 人自己的真人原始购买率另行报告，作为同样本对照。"
        "作答规则仍是题干后的可复现随机数 U（0–99）满足 U < π 则买。"
        "下面与这 100 人真人答案的逐题一致率，才是样本外验证；"
        "样本内 93 人的 P0 / M0 / T0 / 默认两选项数字只作对照，不是同一批人，不能做逐题对比。"
    )
    lines.append("")
    lines.append("## 解析与守表")
    lines.append("")
    lines.append(
        f"deepseek-flash 的 P0-oos100 在 100 人 × 40 题上得到 {oos['n_mapped']}/{oos['n_rows']} 已映射"
        f"（解析率 {pct(oos['parse_rate'], 4)}），未映射 {oos['n_unmapped']} 行。"
        f"与 U < π 规则一致 {agree['n_true']}/{agree['n']}（{pct(agree['rate_all'], 2)}），"
        f"不一致 {agree['n_false']} 行。"
        + (
            f"不一致方向：模型买、规则应为不买 {payload['disagree_model_buy_table_no']} 行；"
            f"模型不买、规则应为买 {payload['disagree_model_no_table_buy']} 行。"
            if agree["n_false"]
            else ""
        )
    )
    lines.append("")
    lines.append("## 官方原始购买率与斜率（样本外 100 人）")
    lines.append("")
    lines.append(
        f"官方原始购买率（已映射、用模型 `buy`）：p(0)={pct(oos['raw_p0'])}（{oos['raw_p0_buy']}/{oos['raw_p0_n']}），"
        f"p(100)={pct(oos['raw_p100'])}（{oos['raw_p100_buy']}/{oos['raw_p100_n']}），"
        f"p(200)={pct(oos['raw_p200'])}（{oos['raw_p200_buy']}/{oos['raw_p200_n']}）。"
        f"拟合 α={oos['alpha']:.3f}（se {oos['se_alpha']:.3f}），β={oos['beta']:.5f}（se {oos['se_beta']:.5f}），"
        f"拟合购买率 {pct(oos['fitted_p0'])} / {pct(oos['fitted_p100'])} / {pct(oos['fitted_p200'])}。"
        f"|β| / |β_human| = {oos['beta_over_human_abs']:.2f}。"
    )
    lines.append("")
    lines.append(
        f"这 100 人真人原始购买率：p(0)={pct(human['raw_p0'])}（{human['raw_p0_buy']}/{human['raw_p0_n']}），"
        f"p(100)={pct(human['raw_p100'])}（{human['raw_p100_buy']}/{human['raw_p100_n']}），"
        f"p(200)={pct(human['raw_p200'])}（{human['raw_p200_buy']}/{human['raw_p200_n']}）。"
        f"与模型 `[答案]` 逐题一致 {human_join['n_agree']}/{human_join['n']}（{pct(human_join['agreement_rate'], 2)}）。"
        "这是样本外对照。"
    )
    lines.append("")
    lines.append(
        f"若改用完全守表的 `table_choice` 作为购买（不是官方口径）："
        f"p(0)={pct(table['raw_p0'])}（{table['raw_p0_buy']}/{table['raw_p0_n']}），"
        f"p(100)={pct(table['raw_p100'])}（{table['raw_p100_buy']}/{table['raw_p100_n']}），"
        f"p(200)={pct(table['raw_p200'])}（{table['raw_p200_buy']}/{table['raw_p200_n']}）。"
        f"已映射各题 π 的均值（期望购买率）为 {pct(payload['mean_pi']['all'])}；"
        f"免费档为 {pct(payload['mean_pi']['free'])}，付费档为 {pct(payload['mean_pi']['paid'])}。"
    )
    lines.append("")
    lines.append("## 对照（不同样本，只作参考）")
    lines.append("")
    lines.append(
        f"同一套 P0 skill 在样本内 93 人上的官方原始购买率为 "
        f"{pct(ins['raw_p0'])} / {pct(ins['raw_p100'])} / {pct(ins['raw_p200'])}，"
        f"β={ins['beta']:.5f}；那 93 人真人原始购买率为 "
        f"{pct(ins_human['raw_p0'])} / {pct(ins_human['raw_p100'])} / {pct(ins_human['raw_p200'])}，"
        "逐题一致率是样本内数字，这里不再当作验证。"
        f"同一模型在锁定 93 人上：无 skill 默认两选项为 {pct(default['raw_p0'])} / {pct(default['raw_p100'])} / {pct(default['raw_p200'])}；"
        f"M0 为 {pct(m0['raw_p0'])} / {pct(m0['raw_p100'])} / {pct(m0['raw_p200'])}，β={m0['beta']:.5f}；"
        f"T0 为 {pct(t0['raw_p0'])} / {pct(t0['raw_p100'])} / {pct(t0['raw_p200'])}，β={t0['beta']:.5f}。"
        f"官方真人参考仍为 {pct(HUMAN['p0'])} / {pct(HUMAN['p100'])} / {pct(HUMAN['p200'])}，β={HUMAN['beta']:.5f}。"
    )
    lines.append("")
    gate = payload["need_tier"]
    nd = payload["need_dist"]
    lines.append("## 需求分档与价格泄漏")
    lines.append("")
    slope_txt = (
        f"需求对档位（tier）的斜率是 {gate['beta']:.4f}（se {gate['se_beta']:.4f}）。"
        if gate.get("beta") is not None and gate.get("se_beta") is not None
        else "需求对档位（tier）的斜率未能估计。"
    )
    lines.append(
        f"P0-oos100 的 N 分布（0–4）为 {nd['n0']}/{nd['n1']}/{nd['n2']}/{nd['n3']}/{nd['n4']}，"
        f"均值 {nd['mean']:.2f}，众数仍是 {nd['mode']}。"
        f"{slope_txt}"
    )
    lines.append("")
    return "\n".join(lines) + "\n"


def main() -> None:
    generated = now_shanghai()

    for key, path in {
        "insample_p0_responses": INSAMPLE_P0_PATH,
        "insample_p0_manifest": INSAMPLE_P0_MANIFEST,
        "official_triplets": OFFICIAL_TRIPLETS,
        "official_sample": OFFICIAL_SAMPLE,
        "m0_responses": M0_PATH,
        "t0_responses": T0_PATH,
        "insample_p0_results": INSAMPLE_RESULTS,
        "insample_p0_params": Path("/tmp/dual-path-P0-reports/dual_path_p0_params.csv"),
        "insample_p0_summary": Path("/tmp/dual-path-P0-reports/dual_path_p0_summary.md"),
    }.items():
        PROTECTED_BEFORE[key] = snapshot(path)

    if PROTECTED_BEFORE["insample_p0_responses"]["sha256"] != EXPECTED["insample_p0_responses_sha256"]:
        raise SystemExit("in-sample P0 responses sha256 changed before stats; abort")
    if PROTECTED_BEFORE["insample_p0_manifest"]["sha256"] != EXPECTED["insample_p0_manifest_sha256"]:
        raise SystemExit("in-sample P0 manifest sha256 changed before stats; abort")
    if PROTECTED_BEFORE["official_sample"]["sha256"] != EXPECTED["official_sample_sha256"]:
        raise SystemExit("official sample.json sha256 changed; abort")
    if PROTECTED_BEFORE["official_triplets"]["sha256"] != EXPECTED["official_triplets_file_sha256"]:
        raise SystemExit("official triplets sha256 changed; abort")

    trip_lookup, trip_meta = load_oos_triplets()
    if not trip_meta["file_sha256_match"]:
        raise SystemExit(f"OOS triplets file sha256 mismatch: {trip_meta['file_sha256']}")
    if trip_meta["n_rows"] != 4000 or trip_meta["n_subjects"] != 100:
        raise SystemExit(f"unexpected OOS triplets shape: {trip_meta}")

    sample = json.loads(OOS_SAMPLE.read_text())
    sample_ids = [str(x) for x in sample["subject_ids"]]
    if len(sample_ids) != 100 or len(set(sample_ids)) != 100:
        raise SystemExit("OOS sample.json is not 100 unique ids")

    official_ids = set(str(x) for x in json.loads(OFFICIAL_SAMPLE.read_text())["subject_ids"])
    overlap = set(sample_ids) & official_ids
    if overlap:
        raise SystemExit(f"OOS sample overlaps locked 93: {sorted(overlap)[:10]}")

    rows = load_jsonl(OOS_PATH)
    rows, mismatches = attach_triplets(rows, trip_lookup, already_priced=True)
    if len(rows) != 4000:
        raise SystemExit(f"attach_triplets dropped rows: {len(rows)}")
    if mismatches:
        raise SystemExit(f"OOS responses disagree with OOS triplets on {mismatches} rows")

    response_ids = {get_pid(row) for row in rows}
    if response_ids != set(sample_ids):
        raise SystemExit("response subject ids do not match OOS sample.json")

    ok = mapped(rows)
    core = arm_core(ok)
    core["n_rows"] = len(rows)
    core["n_mapped"] = len(ok)
    core["n_unmapped"] = len(rows) - len(ok)
    core["parse_rate"] = len(ok) / len(rows) if rows else None

    table_ok = with_table_buy(rows)
    table_core = arm_core(table_ok)
    agree = agree_counts(rows)

    subjects = {get_pid(row) for row in rows}
    human_raw = load_human_for(subjects)
    human_rows = attach_human_tier(human_raw, rows)
    if len(human_rows) != 4000:
        raise SystemExit(f"human join incomplete: {len(human_rows)} / 4000")
    human_core = arm_core(human_rows)
    human_join = {
        k: v
        for k, v in item_agreement(ok, human_rows).items()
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
    mean_pi = {
        "all": expected_pi_rate(ok)["mean_pi"],
        "free": expected_pi_rate(free_ok)["mean_pi"],
        "paid": expected_pi_rate(paid_ok)["mean_pi"],
        "all_n": expected_pi_rate(ok)["n"],
        "free_n": expected_pi_rate(free_ok)["n"],
        "paid_n": expected_pi_rate(paid_ok)["n"],
    }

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

    insample = json.loads(INSAMPLE_RESULTS.read_text())
    manifest = json.loads(OOS_MANIFEST.read_text())
    run_ended = datetime.fromtimestamp(OOS_PATH.stat().st_mtime, now_shanghai().tzinfo)
    run_started = "2026-11-20 12:16:26 CST"

    payload = {
        "generated_at": generated.strftime("%Y-%m-%d %H:%M:%S %Z"),
        "run_started": run_started,
        "run_ended": run_ended.strftime("%Y-%m-%d %H:%M:%S %Z"),
        "oos_core": core,
        "oos_table_core": table_core,
        "oos_agree": agree,
        "human_core": human_core,
        "human_join": human_join,
        "insample_p0_core": insample["p0_core"],
        "insample_human_core": insample["human_sample_core"],
        "m0_core": insample["m0_core"],
        "t0_core": insample["t0_core"],
        "default_core": insample["default_core"],
        "mean_pi": mean_pi,
        "need_dist": need_counts(rows),
        "need_tier": need_tier,
        "in_sample": False,
        "n_subjects": 100,
        "sample_seed": 42,
        "disagree_model_buy_table_no": n_model_buy_table_no,
        "disagree_model_no_table_buy": n_model_no_table_buy,
    }
    summary = write_summary(payload)

    if OUT_DIR.exists() and any(OUT_DIR.iterdir()):
        raise SystemExit(f"{OUT_DIR} already has files; refusing to overwrite")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if WORKTREE_COPY.exists() and any(WORKTREE_COPY.iterdir()):
        raise SystemExit(f"{WORKTREE_COPY} already has files; refusing to overwrite")

    params_row = {
        "model": MODEL,
        "arm": "P0-oos100",
        "in_sample": False,
        "n_subjects": 100,
        "sample_seed": 42,
        **{f"oos_{k}": v for k, v in core.items()},
        **{f"table_{k}": v for k, v in table_core.items()},
        "table_agree_n_true": agree["n_true"],
        "table_agree_n_false": agree["n_false"],
        "table_agree_rate": agree["rate_all"],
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
    write_csv(OUT_DIR / "dual_path_p0_oos100_params.csv", [params_row])
    write_csv(OUT_DIR / "dual_path_p0_oos100_table_disagreements.csv", disagree)
    write_csv(
        OUT_DIR / "dual_path_p0_oos100_contrasts.csv",
        [
            {"contrast": "P0_oos100_vs_human_oos100", **human_join},
        ],
    )
    (OUT_DIR / "dual_path_p0_oos100_summary.md").write_text(summary, encoding="utf-8")
    results = {
        "model": MODEL,
        "arm": "P0-oos100",
        "in_sample": False,
        "n_subjects": 100,
        "sample_seed": 42,
        "human_reference_fixed": HUMAN,
        "oos_core": core,
        "oos_table_core": table_core,
        "oos_agree": agree,
        "human_sample_core": human_core,
        "human_join_oos": human_join,
        "mean_pi": mean_pi,
        "need_dist": need_counts(rows),
        "need_tier": need_tier,
        "insample_p0_core_reference": insample["p0_core"],
        "insample_human_core_reference": insample["human_sample_core"],
        "m0_core_reference_locked93": insample["m0_core"],
        "t0_core_reference_locked93": insample["t0_core"],
        "default_core_reference_locked93": insample["default_core"],
        "disagree_model_buy_table_no": n_model_buy_table_no,
        "disagree_model_no_table_buy": n_model_no_table_buy,
        "n_disagreements": len(disagree),
    }
    (OUT_DIR / "dual_path_p0_oos100_results.json").write_text(
        json.dumps(results, indent=2, default=str, ensure_ascii=False),
        encoding="utf-8",
    )

    after = {key: snapshot(Path(info["path"])) for key, info in PROTECTED_BEFORE.items()}
    for key, before in PROTECTED_BEFORE.items():
        later = after[key]
        if later["sha256"] != before["sha256"] or later["mtime"] != before["mtime"] or later["size"] != before["size"]:
            raise SystemExit(f"protected file changed during stats: {key}")

    provenance = {
        "generated_at": payload["generated_at"],
        "oos_responses": str(OOS_PATH),
        "oos_responses_sha256": file_sha256(OOS_PATH),
        "oos_manifest": str(OOS_MANIFEST),
        "oos_manifest_sha256": file_sha256(OOS_MANIFEST),
        "oos_triplets_meta": trip_meta,
        "oos_sample": str(OOS_SAMPLE),
        "output_dir": str(OUT_DIR),
        "did_not_overwrite": [
            "/tmp/dual-path-P0-reports",
            "/tmp/dual-path-reports",
            "/tmp/dual-path-T0-reports",
            str(OFFICIAL_TRIPLETS),
            str(OFFICIAL_SAMPLE),
            str(INSAMPLE_P0_PATH),
        ],
        "protected_sha256_after": {k: v["sha256"] for k, v in after.items()},
        "estimators": (
            "identical to official M0 helpers imported from dual_path_m0_stats.py; "
            "T0 driver functions reused for arm_core/agreement; "
            "in-sample P0 official numbers read from /tmp/dual-path-P0-reports/dual_path_p0_results.json, not recomputed"
        ),
        "oos_note": (
            "π estimated on the locked 93 using M0 N,P and human answers; "
            "this run tests the frozen table on 100 of the 1965 held-out people, seed 42; "
            "the remaining 1865 were not used"
        ),
        "manifest": manifest,
        "script_sha256": file_sha256(Path(__file__).resolve()),
    }
    (OUT_DIR / "dual_path_p0_oos100_provenance.json").write_text(
        json.dumps(provenance, indent=2, default=str, ensure_ascii=False),
        encoding="utf-8",
    )
    WORKTREE_COPY.mkdir(parents=True, exist_ok=True)
    for path in OUT_DIR.iterdir():
        if path.is_file():
            (WORKTREE_COPY / path.name).write_bytes(path.read_bytes())
    print(summary)
    print("P0_OOS100_STATS_OK", OUT_DIR)


if __name__ == "__main__":
    main()
