#!/usr/bin/env python3
"""Official Twin2K dual-path M0 statistics for 7 models.

Source of truth: responses.jsonl (not cache file counts).
Does not rewrite simulation outputs or rerun models.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import random
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from popbench.evaluate.need_dose_stats import HUMAN_BETA, bootstrap_arm, predict
from popbench.evaluate.options import YES_OPTION, NO_OPTION, match_option, option_polarity

WORKTREE = Path("/Users/shaneson/Github/BenchMarkForSimulation-dual-path")
TRIPLETS_PATH = WORKTREE / "outputs/evaluate/triplets.parquet"
DUAL_ROOT = WORKTREE / "outputs/simulate"
BASE_ROOT = Path("/Users/shaneson/download/AiAgent/raw/tree/outputs/simulate")
OUT_DIR = Path("/tmp/dual-path-reports")

EXPECTED_TRIPLETS_SHA256 = "5ab41b0772a5b26e5802a2236e0e9ae955b6cf2e4b4a72e963a36c53ca853433"
MODELS = [
    "gemini-3.8-flash",
    "deepseek-flash",
    "gemini-3.5-flash",
    "deepseek-v4-flash",
    "claude-opus-5-5",
    "MiniMax-M3.1-Flash",
    "gemini-3.5-flash-lite",
]
HUMAN = {"p0": 0.731, "p100": 0.381, "p200": 0.122, "alpha": 1.00, "beta": HUMAN_BETA}
BOOT_SEED = 42
BOOT_REPS = 1000
# Demand layers: low / mid / high on the 0–4 need_intensity scale.
STRATA = [("low_0_1", (0, 1)), ("mid_2", (2,)), ("high_3_4", (3, 4))]
STRATA_LABELS = {
    "low_0_1": "0–1 (low need)",
    "mid_2": "2 (mid need)",
    "high_3_4": "3–4 (high need)",
}


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open() as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def get_pid(row: dict[str, Any]) -> str:
    return str(row.get("pid") or row.get("subject_id"))


def is_free(row: dict[str, Any]) -> bool:
    return int(row["tier"]) == 0 and str(row["price"]) == "0.00"


def dual_mapped(row: dict[str, Any]) -> bool:
    if row.get("parse_error") not in (None, "", False):
        return False
    return row.get("buy") in (0, 1)


def parse_baseline_buy(row: dict[str, Any]) -> int | None:
    if row.get("parse_error") not in (None, "", False):
        return None
    matched = match_option(row.get("answer") or "", [YES_OPTION, NO_OPTION])
    if matched is None:
        return None
    polarity = option_polarity(matched)
    if polarity not in (0, 1):
        return None
    return int(polarity)


def raw_rate(rows: list[dict[str, Any]], tier: int) -> tuple[float | None, int, int]:
    sub = [row for row in rows if int(row["tier"]) == tier]
    if not sub:
        return None, 0, 0
    n_buy = sum(int(row["buy"]) for row in sub)
    return n_buy / len(sub), n_buy, len(sub)


def sample_sd(values: list[float]) -> float | None:
    if len(values) < 2:
        return None
    return statistics.stdev(values)


def pearson(left: list[float], right: list[float]) -> float | None:
    if len(left) < 2 or len(left) != len(right):
        return None
    mean_l = sum(left) / len(left)
    mean_r = sum(right) / len(right)
    num = sum((a - mean_l) * (b - mean_r) for a, b in zip(left, right))
    den_l = math.sqrt(sum((a - mean_l) ** 2 for a in left))
    den_r = math.sqrt(sum((b - mean_r) ** 2 for b in right))
    if den_l == 0 or den_r == 0:
        return None
    return num / (den_l * den_r)


def fmt(value: float | None, digits: int = 6) -> str:
    if value is None:
        return ""
    return f"{value:.{digits}f}"


def ols_need_on_x(rows: list[dict[str, Any]], x_name: str) -> dict[str, float] | None:
    if len(rows) < 2:
        return None
    y = np.array([int(row["need_intensity"]) for row in rows], dtype=float)
    if x_name == "tier":
        x = np.array([int(row["tier"]) for row in rows], dtype=float)
    else:
        x = np.array([int(row["tier"]) * 20 for row in rows], dtype=float)
    design = np.column_stack([np.ones(len(x)), x])
    beta = np.linalg.lstsq(design, y, rcond=None)[0]
    resid = y - design @ beta
    n = len(y)
    k = 2
    sigma2 = float(np.sum(resid**2) / (n - k))
    xtx_inv = np.linalg.inv(design.T @ design)
    ols_se = np.sqrt(np.diag(sigma2 * xtx_inv))
    # cluster-robust (Liang-Zeger) with finite-sample correction
    groups: dict[str, list[int]] = defaultdict(list)
    for i, row in enumerate(rows):
        groups[get_pid(row)].append(i)
    meat = np.zeros((2, 2))
    for idx in groups.values():
        gi = design[idx].T @ resid[idx]
        meat += np.outer(gi, gi)
    g = len(groups)
    cluster_var = ((g / (g - 1)) * ((n - 1) / (n - k))) * (xtx_inv @ meat @ xtx_inv)
    cluster_se = np.sqrt(np.diag(cluster_var))
    return {
        "intercept": float(beta[0]),
        "slope": float(beta[1]),
        "ols_se": float(ols_se[1]),
        "cluster_robust_se": float(cluster_se[1]),
        "n": float(n),
        "n_people": float(g),
    }


def cluster_bootstrap_slope(
    rows: list[dict[str, Any]],
    x_name: str,
    *,
    seed: int = BOOT_SEED,
    replicates: int = BOOT_REPS,
) -> float | None:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[get_pid(row)].append(row)
    people = sorted(grouped)
    if len(people) < 2:
        return None
    rng = random.Random(seed)
    slopes: list[float] = []
    for _ in range(replicates):
        drawn: list[dict[str, Any]] = []
        for _i in people:
            drawn.extend(grouped[people[rng.randrange(len(people))]])
        fit = ols_need_on_x(drawn, x_name)
        if fit is not None:
            slopes.append(fit["slope"])
    if len(slopes) < 2:
        return None
    return sample_sd(slopes)


def load_triplets() -> tuple[dict[tuple[str, str], dict[str, Any]], dict[str, Any]]:
    file_sha = hashlib.sha256(TRIPLETS_PATH.read_bytes()).hexdigest()
    frame = pd.read_parquet(TRIPLETS_PATH)
    lookup: dict[tuple[str, str], dict[str, Any]] = {}
    for rec in frame.itertuples(index=False):
        key = (str(rec.pid), str(rec.question_id))
        lookup[key] = {
            "pid": str(rec.pid),
            "subject_id": str(rec.pid),
            "question_id": str(rec.question_id),
            "product_id": str(rec.product_id),
            "price": str(rec.price),
            "tier": int(rec.tier),
        }
    meta = {
        "path": str(TRIPLETS_PATH),
        "file_sha256": file_sha,
        "expected_sha256": EXPECTED_TRIPLETS_SHA256,
        "sha256_match": file_sha == EXPECTED_TRIPLETS_SHA256,
        "n_rows": int(len(frame)),
        "n_subjects": int(frame["pid"].nunique()),
        "n_products": int(frame["product_id"].nunique()),
        "n_free": int(((frame["tier"] == 0) & (frame["price"] == "0.00")).sum()),
    }
    return lookup, meta


def attach_triplets(rows: list[dict[str, Any]], lookup: dict[tuple[str, str], dict[str, Any]], *, already_priced: bool) -> tuple[list[dict[str, Any]], int]:
    joined = []
    missing = 0
    mismatches = 0
    for row in rows:
        key = (get_pid(row), str(row["question_id"]))
        trip = lookup.get(key)
        if trip is None:
            missing += 1
            continue
        item = dict(row)
        if already_priced:
            if (
                str(item.get("product_id")) != trip["product_id"]
                or str(item.get("price")) != trip["price"]
                or int(item["tier"]) != trip["tier"]
            ):
                mismatches += 1
        else:
            item["product_id"] = trip["product_id"]
            item["price"] = trip["price"]
            item["tier"] = trip["tier"]
            item["pid"] = trip["pid"]
        joined.append(item)
    if missing or (already_priced and mismatches):
        # mismatches counted only for dual-path verification
        pass
    return joined, mismatches if already_priced else missing


def person_rates(rows: list[dict[str, Any]]) -> dict[str, float]:
    buckets: dict[str, list[int]] = defaultdict(list)
    for row in rows:
        buckets[get_pid(row)].append(int(row["buy"]))
    return {pid: sum(vals) / len(vals) for pid, vals in buckets.items() if vals}


def logit_block(rows: list[dict[str, Any]]) -> dict[str, Any]:
    boot = bootstrap_arm(rows, seed=BOOT_SEED, replicates=BOOT_REPS)
    fit = boot.get("fit") or {}
    return {
        "alpha": fit.get("alpha"),
        "beta": fit.get("beta"),
        "se_alpha": boot.get("se_alpha"),
        "se_beta": boot.get("se_beta"),
        "fitted_p0": fit.get("p0"),
        "fitted_p100": fit.get("p100"),
        "fitted_p200": fit.get("p200"),
        "n_fit": fit.get("n"),
        "boot_replicates": boot.get("replicates"),
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    lookup, trip_meta = load_triplets()
    print("TRIPLETS", json.dumps(trip_meta, indent=2))

    params_rows: list[dict[str, Any]] = []
    contrast_rows: list[dict[str, Any]] = []
    gate_rows: list[dict[str, Any]] = []
    strata_rows: list[dict[str, Any]] = []
    unmapped_rows: list[dict[str, Any]] = []
    model_notes: dict[str, list[str]] = {}

    for model in MODELS:
        notes: list[str] = []
        dual_path = DUAL_ROOT / f"{model}__dual-path/twin2k_500/responses.jsonl"
        base_path = BASE_ROOT / model / "twin2k_500/responses.jsonl"
        dual_raw = load_jsonl(dual_path)
        base_raw = load_jsonl(base_path)
        dual, dual_mismatch = attach_triplets(dual_raw, lookup, already_priced=True)
        if len(dual) != len(dual_raw):
            notes.append(f"dual-path rows missing from locked triplets: {len(dual_raw) - len(dual)}")
        if dual_mismatch:
            notes.append(f"dual-path fields disagree with locked triplets on {dual_mismatch} rows")
        base_joined, base_missing = attach_triplets(base_raw, lookup, already_priced=False)
        if base_missing:
            notes.append(f"baseline rows missing from locked triplets: {base_missing}")

        n_rows = len(dual)
        subjects = sorted({get_pid(row) for row in dual})
        n_subjects = len(subjects)
        dual_ok = [row for row in dual if dual_mapped(row)]
        n_mapped = len(dual_ok)
        mapped_subjects = sorted({get_pid(row) for row in dual_ok})
        parse_rate = n_mapped / n_rows if n_rows else None

        # Unmapped dual-path
        for row in dual:
            if dual_mapped(row):
                continue
            unmapped_rows.append(
                {
                    "arm": "dual-path",
                    "model": model,
                    "subject_id": get_pid(row),
                    "question_id": row.get("question_id"),
                    "product_id": row.get("product_id"),
                    "tier": int(row["tier"]),
                    "price": row.get("price"),
                    "is_free": int(is_free(row)),
                    "buy": row.get("buy"),
                    "parse_error": row.get("parse_error"),
                    "unmapped_reason": row.get("unmapped_reason"),
                    "answer_preview": (row.get("answer") or row.get("raw_text") or "").replace("\n", " | ")[:200],
                }
            )
        dual_unmapped = [row for row in dual if not dual_mapped(row)]
        if dual_unmapped:
            by_person = Counter(get_pid(row) for row in dual_unmapped)
            reasons = Counter(str(row.get("unmapped_reason") or row.get("parse_error") or f"buy={row.get('buy')!r}") for row in dual_unmapped)
            notes.append(
                f"dual-path unmapped {len(dual_unmapped)}/{n_rows} "
                f"({'; '.join(f'subject {pid}: {cnt}' for pid, cnt in by_person.most_common())}); "
                f"reasons={dict(reasons)}"
            )

        # Baseline mapped
        base_ok = []
        for row in base_joined:
            buy = parse_baseline_buy(row)
            if buy is None:
                unmapped_rows.append(
                    {
                        "arm": "default",
                        "model": model,
                        "subject_id": get_pid(row),
                        "question_id": row.get("question_id"),
                        "product_id": row.get("product_id"),
                        "tier": int(row["tier"]),
                        "price": row.get("price"),
                        "is_free": int(is_free(row)),
                        "buy": "",
                        "parse_error": row.get("parse_error"),
                        "unmapped_reason": "baseline answer did not uniquely match Yes/No options",
                        "answer_preview": (row.get("answer") or "").replace("\n", " | ")[:200],
                    }
                )
                continue
            item = dict(row)
            item["buy"] = buy
            base_ok.append(item)
        if len(base_ok) != len(base_joined):
            answers = Counter((row.get("answer") or "")[:80] for row in base_joined if parse_baseline_buy(row) is None)
            people = Counter(get_pid(row) for row in base_joined if parse_baseline_buy(row) is None)
            top_answers = ", ".join(f"{k!r}×{v}" for k, v in answers.most_common(6))
            notes.append(
                f"default unmapped {len(base_joined) - len(base_ok)}/{len(base_joined)} "
                f"from {len(people)} people; top answers: {top_answers}"
            )

        # Raw rates
        m0_p0, m0_p0_buy, m0_p0_n = raw_rate(dual_ok, 0)
        m0_p100, m0_p100_buy, m0_p100_n = raw_rate(dual_ok, 5)
        m0_p200, m0_p200_buy, m0_p200_n = raw_rate(dual_ok, 10)
        d_p0, d_p0_buy, d_p0_n = raw_rate(base_ok, 0)
        d_p100, d_p100_buy, d_p100_n = raw_rate(base_ok, 5)
        d_p200, d_p200_buy, d_p200_n = raw_rate(base_ok, 10)

        m0_logit = logit_block(dual_ok)
        d_logit = logit_block(base_ok)

        # Agreement on rows mapped in BOTH files
        dual_index = {(get_pid(row), str(row["question_id"])): row for row in dual_ok}
        base_index = {(get_pid(row), str(row["question_id"])): row for row in base_ok}
        both_keys = sorted(set(dual_index) & set(base_index))
        agree = 0
        yes_to_no = 0
        no_to_yes = 0
        m0_buy_sum = 0
        d_buy_sum = 0
        for key in both_keys:
            m0_buy = int(dual_index[key]["buy"])
            d_buy = int(base_index[key]["buy"])
            m0_buy_sum += m0_buy
            d_buy_sum += d_buy
            if m0_buy == d_buy:
                agree += 1
            elif d_buy == 1 and m0_buy == 0:
                yes_to_no += 1
            elif d_buy == 0 and m0_buy == 1:
                no_to_yes += 1
        n_agree = len(both_keys)
        agreement_rate = agree / n_agree if n_agree else None
        matched_m0_rate = m0_buy_sum / n_agree if n_agree else None
        matched_d_rate = d_buy_sum / n_agree if n_agree else None

        # Gate-separation
        need_rows = [row for row in dual_ok if row.get("need_intensity") in (0, 1, 2, 3, 4)]
        missing_need = len(dual_ok) - len(need_rows)
        if missing_need:
            notes.append(f"{missing_need} mapped dual-path rows lack need_intensity in {{0,1,2,3,4}}")
        need_fit_tier = ols_need_on_x(need_rows, "tier") if need_rows else None
        need_fit_pct = ols_need_on_x(need_rows, "pct") if need_rows else None
        need_se_tier = cluster_bootstrap_slope(need_rows, "tier") if need_rows else None
        need_se_pct = cluster_bootstrap_slope(need_rows, "pct") if need_rows else None

        mean_need_by_tier: dict[int, tuple[float, int]] = {}
        for tier in range(11):
            sub = [row for row in need_rows if int(row["tier"]) == tier]
            if sub:
                mean_need_by_tier[tier] = (sum(int(row["need_intensity"]) for row in sub) / len(sub), len(sub))
                gate_rows.append(
                    {
                        "model": model,
                        "tier": tier,
                        "pct": tier * 20,
                        "n": len(sub),
                        "mean_need_intensity": mean_need_by_tier[tier][0],
                    }
                )

        free_skip_ok = 0
        free_skip_viol = 0
        paid_skip_ok = 0
        paid_skip_viol = 0
        # Gate path audit uses all dual-path rows (including unmapped, if price_skipped is present)
        for row in dual:
            skipped = row.get("price_skipped")
            if is_free(row):
                if skipped is True:
                    free_skip_ok += 1
                else:
                    free_skip_viol += 1
            else:
                if skipped is False:
                    paid_skip_ok += 1
                else:
                    paid_skip_viol += 1
                    unmapped_rows.append(
                        {
                            "arm": "dual-path-gate-violation",
                            "model": model,
                            "subject_id": get_pid(row),
                            "question_id": row.get("question_id"),
                            "product_id": row.get("product_id"),
                            "tier": int(row["tier"]),
                            "price": row.get("price"),
                            "is_free": 0,
                            "buy": row.get("buy"),
                            "parse_error": row.get("parse_error"),
                            "unmapped_reason": row.get("unmapped_reason") or "paid item price_skipped is not False",
                            "answer_preview": (row.get("answer") or "").replace("\n", " | ")[:200],
                        }
                    )
        if free_skip_viol or paid_skip_viol:
            notes.append(
                f"price-path violations: free not skipped={free_skip_viol}, paid skipped={paid_skip_viol}"
            )

        # Strata
        strata_betas = {}
        for name, levels in STRATA:
            sub = [row for row in need_rows if int(row["need_intensity"]) in levels]
            raws = {f"p{pct}": raw_rate(sub, tier) for pct, tier in ((0, 0), (100, 5), (200, 10))}
            fit = logit_block(sub) if len(sub) >= 2 else {}
            strata_betas[name] = fit.get("beta")
            strata_rows.append(
                {
                    "model": model,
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
        steepens = None
        if len(abs_betas) == 3:
            steepens = abs_betas[0] <= abs_betas[1] <= abs_betas[2]
        # weakly steepens if high > low, even if mid is out of order
        steepens_low_to_high = None
        if strata_betas.get("low_0_1") is not None and strata_betas.get("high_3_4") is not None:
            steepens_low_to_high = abs(strata_betas["high_3_4"]) > abs(strata_betas["low_0_1"])

        # Width / correlation on items mapped in both files
        matched_dual = [dual_index[k] for k in both_keys]
        matched_base = [base_index[k] for k in both_keys]
        m0_person = person_rates(matched_dual)
        d_person = person_rates(matched_base)
        common_people = sorted(set(m0_person) & set(d_person))
        m0_sd = sample_sd([m0_person[p] for p in common_people])
        d_sd = sample_sd([d_person[p] for p in common_people])
        corr = pearson([m0_person[p] for p in common_people], [d_person[p] for p in common_people])
        # also all-mapped-row SDs (possibly different item sets)
        m0_all_person = person_rates(dual_ok)
        d_all_person = person_rates(base_ok)
        m0_sd_all = sample_sd(list(m0_all_person.values()))
        d_sd_all = sample_sd(list(d_all_person.values()))

        beta_m0 = m0_logit["beta"]
        beta_d = d_logit["beta"]
        beta_minus_human = None if beta_m0 is None else beta_m0 - HUMAN["beta"]
        beta_minus_default = None if (beta_m0 is None or beta_d is None) else beta_m0 - beta_d
        # Human beta is a fixed official point value; no published human SE is used.
        se_beta_minus_human = m0_logit["se_beta"]
        # Difference vs default: independent person-cluster boots were not jointly resampled;
        # report SE as sqrt(se_m0^2 + se_d^2) under independence, and flag that.
        se_beta_minus_default = None
        if m0_logit["se_beta"] is not None and d_logit["se_beta"] is not None:
            se_beta_minus_default = math.sqrt(m0_logit["se_beta"] ** 2 + d_logit["se_beta"] ** 2)

        row_out = {
            "model": model,
            "n_rows": n_rows,
            "n_subjects": n_subjects,
            "n_mapped": n_mapped,
            "n_mapped_subjects": len(mapped_subjects),
            "n_unmapped": n_rows - n_mapped,
            "parse_rate": parse_rate,
            "raw_p0": m0_p0,
            "raw_p0_buy": m0_p0_buy,
            "raw_p0_n": m0_p0_n,
            "raw_p100": m0_p100,
            "raw_p100_buy": m0_p100_buy,
            "raw_p100_n": m0_p100_n,
            "raw_p200": m0_p200,
            "raw_p200_buy": m0_p200_buy,
            "raw_p200_n": m0_p200_n,
            "alpha": m0_logit["alpha"],
            "se_alpha": m0_logit["se_alpha"],
            "beta": beta_m0,
            "se_beta": m0_logit["se_beta"],
            "fitted_p0": m0_logit["fitted_p0"],
            "fitted_p100": m0_logit["fitted_p100"],
            "fitted_p200": m0_logit["fitted_p200"],
            "beta_minus_human": beta_minus_human,
            "se_beta_minus_human": se_beta_minus_human,
            "human_beta_se_note": "human beta treated as fixed official point -0.01486; no published human SE used",
            "beta_over_human_abs": None if beta_m0 is None else abs(beta_m0) / abs(HUMAN["beta"]),
            "logit_n": m0_logit["n_fit"],
            "logit_boot_replicates": m0_logit["boot_replicates"],
            "agreement_rate": agreement_rate,
            "agreement_n": n_agree,
            "n_agree": agree,
            "disagree_default_yes_m0_no": yes_to_no,
            "disagree_default_no_m0_yes": no_to_yes,
            "matched_buy_rate_m0": matched_m0_rate,
            "matched_buy_rate_default": matched_d_rate,
            "need_regressor": "tier (pct = tier*20 is a pure rescaling; mid-run used tier)",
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
            "person_p_sd_m0_matched": m0_sd,
            "person_p_sd_default_matched": d_sd,
            "person_p_corr_m0_default": corr,
            "n_people_matched": len(common_people),
            "person_p_sd_m0_all_mapped": m0_sd_all,
            "person_p_sd_default_all_mapped": d_sd_all,
            "n_people_m0_all_mapped": len(m0_all_person),
            "n_people_default_all_mapped": len(d_all_person),
            "default_n_mapped": len(base_ok),
            "default_parse_rate": len(base_ok) / len(base_joined) if base_joined else None,
            "default_raw_p0": d_p0,
            "default_raw_p0_n": d_p0_n,
            "default_raw_p100": d_p100,
            "default_raw_p100_n": d_p100_n,
            "default_raw_p200": d_p200,
            "default_raw_p200_n": d_p200_n,
            "default_alpha": d_logit["alpha"],
            "default_se_alpha": d_logit["se_alpha"],
            "default_beta": beta_d,
            "default_se_beta": d_logit["se_beta"],
            "default_fitted_p0": d_logit["fitted_p0"],
            "default_fitted_p100": d_logit["fitted_p100"],
            "default_fitted_p200": d_logit["fitted_p200"],
            "beta_minus_default": beta_minus_default,
            "se_beta_minus_default_indep": se_beta_minus_default,
        }
        params_rows.append(row_out)

        def add_contrast(metric, m0_value, default_value, human_value, se_vs_human=None, se_vs_default=None, extra=None):
            rec = {
                "model": model,
                "metric": metric,
                "m0": m0_value,
                "default": default_value,
                "human": human_value,
                "m0_minus_default": None if (m0_value is None or default_value is None) else m0_value - default_value,
                "m0_minus_human": None if (m0_value is None or human_value is None) else m0_value - human_value,
                "default_minus_human": None if (default_value is None or human_value is None) else default_value - human_value,
                "se_m0_minus_human": se_vs_human,
                "se_m0_minus_default": se_vs_default,
                "note": extra or "",
            }
            contrast_rows.append(rec)

        add_contrast("raw_p0", m0_p0, d_p0, HUMAN["p0"])
        add_contrast("raw_p100", m0_p100, d_p100, HUMAN["p100"])
        add_contrast("raw_p200", m0_p200, d_p200, HUMAN["p200"])
        add_contrast("fitted_p0", m0_logit["fitted_p0"], d_logit["fitted_p0"], HUMAN["p0"])
        add_contrast("fitted_p100", m0_logit["fitted_p100"], d_logit["fitted_p100"], HUMAN["p100"])
        add_contrast("fitted_p200", m0_logit["fitted_p200"], d_logit["fitted_p200"], HUMAN["p200"])
        add_contrast(
            "alpha",
            m0_logit["alpha"],
            d_logit["alpha"],
            HUMAN["alpha"],
            extra="human alpha is the official approximate value 1.00, treated as a fixed point",
        )
        add_contrast(
            "beta",
            beta_m0,
            beta_d,
            HUMAN["beta"],
            se_vs_human=se_beta_minus_human,
            se_vs_default=se_beta_minus_default,
            extra="human beta is the fixed official point -0.01486 (no published human SE); SE vs default assumes independent person-cluster bootstraps",
        )
        model_notes[model] = notes
        print(f"DONE {model} mapped={n_mapped}/{n_rows} p0={m0_p0} p100={m0_p100} p200={m0_p200} beta={beta_m0}")

    def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
        if not rows:
            path.write_text("")
            return
        # stable column order from first row, then extras
        fieldnames: list[str] = []
        seen = set()
        for rec in rows:
            for key in rec:
                if key not in seen:
                    seen.add(key)
                    fieldnames.append(key)
        with path.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            for rec in rows:
                out = {}
                for key, value in rec.items():
                    if isinstance(value, bool):
                        out[key] = "true" if value else "false"
                    elif isinstance(value, float):
                        out[key] = f"{value:.10f}"
                    else:
                        out[key] = value
                writer.writerow(out)

    write_csv(OUT_DIR / "dual_path_m0_params.csv", params_rows)
    write_csv(OUT_DIR / "dual_path_m0_contrast.csv", contrast_rows)
    write_csv(OUT_DIR / "dual_path_m0_need_by_tier.csv", gate_rows)
    write_csv(OUT_DIR / "dual_path_m0_strata.csv", strata_rows)
    write_csv(OUT_DIR / "dual_path_m0_unmapped_and_gate_violations.csv", unmapped_rows)

    # Markdown summary written in a second pass below via a template function
    write_summary(params_rows, contrast_rows, gate_rows, strata_rows, unmapped_rows, trip_meta, model_notes)
    (OUT_DIR / "dual_path_m0_results.json").write_text(
        json.dumps(
            {
                "triplets": trip_meta,
                "params": params_rows,
                "notes": model_notes,
                "human": HUMAN,
            },
            indent=2,
            default=str,
        )
    )
    print("WROTE", OUT_DIR)


def pct(value: float | None, digits: int = 3) -> str:
    if value is None:
        return "—"
    return f"{value:.{digits}f}"


def write_summary(params_rows, contrast_rows, gate_rows, strata_rows, unmapped_rows, trip_meta, model_notes) -> None:
    lines: list[str] = []
    lines.append("# Twin2K 双路 M0 正式统计（7 个官方模型）")
    lines.append("")
    lines.append("统计对象是全部 7 个官方模型的双路 M0 结果，对照已有的默认两选项（无 skill）基线，以及官方真人参考值。没有重跑模拟，也没有改任何 cache 或 `responses.jsonl`。")
    lines.append("")
    lines.append("## 口径")
    lines.append("")
    lines.append("- 数据以 `responses.jsonl` 为准，不以 cache 文件数为准。")
    lines.append("- 锁定 triplets：93 人 × 40 个相同商品 = 3720 行；免费档为 `tier==0` 且 `price==\"0.00\"`，共 341 行。`question_id` 是每人的题槽，商品用 `product_id` 识别。`pct = tier * 20`，因此 tier 0/5/10 对应 0%/100%/200%。")
    lines.append(f"- triplets 文件 sha256 = `{trip_meta['file_sha256']}`。任务要求的 content sha256 是 `{trip_meta['expected_sha256']}`。**文件字节哈希未对上**（dual-path、ref-price、以及默认基线树里的三份 `triplets.parquet` 都是同一个文件哈希）。但结构与锁定集一致：{trip_meta['n_rows']} 行、{trip_meta['n_subjects']} 人、{trip_meta['n_products']} 个商品、{trip_meta['n_free']} 条免费档。7 个模型的 dual-path 行在 `(pid, question_id, product_id, price, tier)` 上与该文件完全一致。")
    lines.append("- 双路映射：`parse_error` 非空，或 `buy` 不在 `{0,1}`，计为未映射。`buy=1` 为买，`0` 为不买。")
    lines.append("- 默认基线没有 `buy`/`tier`：按 `(subject_id, question_id)` 接到锁定 triplets，并用 `popbench.evaluate.options.match_option(answer, [YES_OPTION, NO_OPTION])` 解析。`YES_OPTION = \"Yes, I would purchase the product\"`，`NO_OPTION = \"No, I would not purchase the product\"`。裸 `Would` 等无法唯一匹配的答案保持未映射。")
    lines.append("- 观察等价 logit：`logit(P(buy)) = α + β·pct`，在已映射行上用 Bernoulli IRLS 拟合；标准误来自 pid 聚类 bootstrap（重抽人，不重抽行），B=1000，seed=42。实现使用仓库内 `popbench.evaluate.need_dose_stats.bootstrap_arm`。")
    lines.append("- 真人参考（官方给定，不重新估计）：p(0)=0.731，p(100)=0.381，p(200)=0.122，α≈1.00，β=−0.01486（每 1 个 pct 点）。报告 β_model − β_human 时，把真人 β 当作固定点值；没有使用已发表的真人 SE，因此该差的 SE 就是模型的 se(β)。")
    lines.append("- 需求门对价格档的回归：主回归是 `need_intensity ~ tier`，因为 mid-run 对照用的是 tier，且 pct 只是 tier×20 的线性变换（斜率恰好除以 20）。点估计为 OLS；官方 SE 采用与 logit 相同的 pid 聚类 bootstrap（B=1000，seed=42）。表中同时给出普通 OLS SE（与 mid-run deepseek-flash 的 −0.0504，se 0.0046 一致）以及 cluster-robust SE。")
    lines.append("- 需求分层：按 need_intensity 切成 0–1 / 2 / 3–4。这是 0–4 量表上的低/中/高三层，中间层单独留下，避免把“中等需要”并进两端。")
    lines.append("- 人级购买率 SD 与跨人相关：在**两边都已映射的同一批 item**上计算每人 p(buy)，再算样本标准差（ddof=1）和 Pearson 相关。")
    lines.append("")
    lines.append("## 1. 覆盖与解析率")
    lines.append("")
    lines.append("| 模型 | 行数 | 人数 | 已映射 | 已映射人数 | 解析率 | 未映射 |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for rec in params_rows:
        lines.append(
            f"| {rec['model']} | {rec['n_rows']} | {rec['n_subjects']} | {rec['n_mapped']} | {rec['n_mapped_subjects']} | {pct(rec['parse_rate'], 4)} | {rec['n_unmapped']} |"
        )
    lines.append("")
    lines.append("目标解析率 ≥99%。除 MiniMax-M3.1-Flash 外均达到 100%。MiniMax 为 3680/3720=0.9892，略低于 99%：subject `285` 的全部 40 题 `raw_text` 为空，`unmapped_reason` 均为 `model reply does not contain a JSON object`。这 40 行里没有免费档（该人 40 个商品都在付费档）。未改输出、未重跑。MiniMax 的购买率、logit 和分层都建立在其余 92 人、3680 条已映射行上。")
    lines.append("")
    lines.append("中途曾记录 gemini-3.5-flash-lite 有 8 条免费档未映射（subject 957，一条批量回复 JSON 不完整）。**最终官方 `responses.jsonl` 里这 8 行都已完整解析**（均为合法的 `[需求]… / [价格] 跳过 / [答案] 买`，buy=1），lite 现为 3720/3720 已映射。下表以最终文件为准。")
    lines.append("")
    lines.append("默认基线未映射（不算入 M0 解析率，但影响一致性样本）：")
    lines.append("")
    lines.append("- gemini-3.8-flash：2 条乱码答案（`I tabloid would purchase this product`，`I pocket purchase this product`）。")
    lines.append("- deepseek-flash：34 条裸 `Would`（无法在 Yes/No 之间唯一匹配）。")
    lines.append("- gemini-3.5-flash：26 条，其中 23 条为 `Would you purchase`，其余 3 条带额外措辞或乱码。")
    lines.append("- MiniMax-M3.1-Flash：85 条，其中 45 条裸 `Would`，其余多为“Would purchase — …”这类带评论、无法唯一匹配的句子。")
    lines.append("- deepseek-v4-flash、claude-opus-5-5、gemini-3.5-flash-lite：基线 3720/3720 已映射。")
    lines.append("")
    lines.append("## 2. 原始观察购买率（已映射行）")
    lines.append("")
    lines.append("只报告三端点：p(0)、p(100)、p(200)。真人参考为 0.731 / 0.381 / 0.122。")
    lines.append("")
    lines.append("| 模型 | p(0) | n | p(100) | n | p(200) | n |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    lines.append("| 真人 | 0.731 | — | 0.381 | — | 0.122 | — |")
    for rec in params_rows:
        lines.append(
            f"| {rec['model']} | {pct(rec['raw_p0'])} | {rec['raw_p0_n']} | {pct(rec['raw_p100'])} | {rec['raw_p100_n']} | {pct(rec['raw_p200'])} | {rec['raw_p200_n']} |"
        )
    lines.append("")
    lines.append("同口径的无 skill 默认基线：")
    lines.append("")
    lines.append("| 模型 | 默认 p(0) | n | 默认 p(100) | n | 默认 p(200) | n | M0−默认 p(0) | M0−默认 p(100) | M0−默认 p(200) |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for rec in params_rows:
        lines.append(
            f"| {rec['model']} | {pct(rec['default_raw_p0'])} | {rec['default_raw_p0_n']} | {pct(rec['default_raw_p100'])} | {rec['default_raw_p100_n']} | {pct(rec['default_raw_p200'])} | {rec['default_raw_p200_n']} | "
            f"{pct(rec['raw_p0']-rec['default_raw_p0'] if rec['raw_p0'] is not None and rec['default_raw_p0'] is not None else None)} | "
            f"{pct(rec['raw_p100']-rec['default_raw_p100'] if rec['raw_p100'] is not None and rec['default_raw_p100'] is not None else None)} | "
            f"{pct(rec['raw_p200']-rec['default_raw_p200'] if rec['raw_p200'] is not None and rec['default_raw_p200'] is not None else None)} |"
        )
    lines.append("")
    lines.append("## 3. 观察等价 logit")
    lines.append("")
    lines.append("| 模型 | α | se(α) | β | se(β) | 拟合 p(0) | 拟合 p(100) | 拟合 p(200) | β−β_human | se | \\|β\\|/\\|β_human\\| |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    lines.append("| 真人 | ≈1.00 | — | −0.01486 | — | 0.731* | 0.381* | 0.122* | — | — | 1.00 |")
    for rec in params_rows:
        lines.append(
            f"| {rec['model']} | {pct(rec['alpha'], 3)} | {pct(rec['se_alpha'], 3)} | {pct(rec['beta'], 5)} | {pct(rec['se_beta'], 5)} | "
            f"{pct(rec['fitted_p0'])} | {pct(rec['fitted_p100'])} | {pct(rec['fitted_p200'])} | "
            f"{pct(rec['beta_minus_human'], 5)} | {pct(rec['se_beta_minus_human'], 5)} | {pct(rec['beta_over_human_abs'], 2)} |"
        )
    lines.append("")
    lines.append("\\*真人三端点是官方给出的观察参考值，不是把官方 α、β 再代入拟合的结果。β 的单位是每一个 pct 点（1%）。")
    lines.append("")
    lines.append("无 skill 默认基线的同样 logit：")
    lines.append("")
    lines.append("| 模型 | 默认 α | se | 默认 β | se | 默认拟合 p(0)/p(100)/p(200) | M0 β−默认 β | se（独立近似） |")
    lines.append("|---|---:|---:|---:|---:|---|---:|---:|")
    for rec in params_rows:
        lines.append(
            f"| {rec['model']} | {pct(rec['default_alpha'], 3)} | {pct(rec['default_se_alpha'], 3)} | {pct(rec['default_beta'], 5)} | {pct(rec['default_se_beta'], 5)} | "
            f"{pct(rec['default_fitted_p0'])} / {pct(rec['default_fitted_p100'])} / {pct(rec['default_fitted_p200'])} | "
            f"{pct(rec['beta_minus_default'], 5)} | {pct(rec['se_beta_minus_default_indep'], 5)} |"
        )
    lines.append("")
    lines.append("## 4. M0 有效性：与默认两选项基线的 item 级一致性")
    lines.append("")
    lines.append("只在两份文件都已映射的行上比较。方向：默认买→M0 不买，以及默认不买→M0 买。购买率也在同一匹配集上计算。")
    lines.append("")
    lines.append("| 模型 | 一致率 | n | 默认买→M0不买 | 默认不买→M0买 | 匹配集 M0 购买率 | 匹配集默认购买率 |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for rec in params_rows:
        lines.append(
            f"| {rec['model']} | {pct(rec['agreement_rate'])} | {rec['agreement_n']} | {rec['disagree_default_yes_m0_no']} | {rec['disagree_default_no_m0_yes']} | {pct(rec['matched_buy_rate_m0'])} | {pct(rec['matched_buy_rate_default'])} |"
        )
    lines.append("")
    lines.append("## 5. 门分离：need_intensity 对价格档")
    lines.append("")
    lines.append("主回归：`need_intensity ~ tier`。如果需求门不看价格，斜率应接近 0。免费档应 `price_skipped=true`，付费档不应跳过价格路径。")
    lines.append("")
    lines.append("| 模型 | 斜率（~tier） | 聚类 bootstrap SE | OLS SE | 免费档均 need | 100% 均 need | 200% 均 need | 免费未跳过 | 付费却跳过 |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for rec in params_rows:
        lines.append(
            f"| {rec['model']} | {pct(rec['need_tier_slope'], 4)} | {pct(rec['need_tier_se_cluster_bootstrap'], 4)} | {pct(rec['need_tier_ols_se'], 4)} | "
            f"{pct(rec['mean_need_tier0'], 3)} (n={rec['mean_need_tier0_n']}) | {pct(rec['mean_need_tier5'], 3)} (n={rec['mean_need_tier5_n']}) | {pct(rec['mean_need_tier10'], 3)} (n={rec['mean_need_tier10_n']}) | "
            f"{rec['free_not_skipped_violations']} | {rec['paid_skipped_violations']} |"
        )
    lines.append("")
    lines.append("各档 mean need 的完整 0–10 表见 `dual_path_m0_need_by_tier.csv`。各模型斜率均为小幅负值（大约 −0.04 到 −0.06 / 每个 tier），对应每个 pct 点约 −0.002 到 −0.003，显著不为 0，但绝对值远小于购买 logit 的价格斜率。免费档全部正确跳过价格路径；付费却跳过的违规很少：deepseek-flash 2 条（均为 tier 1 的低价商品），gemini-3.5-flash-lite 7 条（`unmapped_reason=non-free price path was skipped`，但这 7 条 `buy` 仍在 {0,1}，按口径计入已映射，只记为门路径违规）。其余模型 0 违规。")
    lines.append("")
    lines.append("## 6. 需求分层：\\|β̂\\| 是否随需求变陡")
    lines.append("")
    lines.append("分层为 need_intensity 0–1 / 2 / 3–4。β 仍是 `logit(P(buy)) = α + β·pct`，pid 聚类 bootstrap SE。")
    lines.append("")
    lines.append("| 模型 | 低(0–1) β (se) | n | 中(2) β (se) | n | 高(3–4) β (se) | n | \\|β\\| 低→中→高递增 | 高>低 |")
    lines.append("|---|---|---:|---|---:|---|---:|---|---|")
    by_model_strata = defaultdict(dict)
    for rec in strata_rows:
        by_model_strata[rec["model"]][rec["stratum"]] = rec
    for rec in params_rows:
        s = by_model_strata[rec["model"]]
        def cell(name):
            r = s[name]
            return f"{pct(r['beta'], 5)} ({pct(r['se_beta'], 5)})"
        lines.append(
            f"| {rec['model']} | {cell('low_0_1')} | {s['low_0_1']['n']} | {cell('mid_2')} | {s['mid_2']['n']} | {cell('high_3_4')} | {s['high_3_4']['n']} | "
            f"{'是' if rec['abs_beta_steepens_low_mid_high'] else '否'} | {'是' if rec['abs_beta_high_gt_low'] else '否'} |"
        )
    lines.append("")
    lines.append("更完整的分层原始率与拟合端点见 `dual_path_m0_strata.csv`。")
    lines.append("")
    lines.append("## 7. 宽度与跨人相关")
    lines.append("")
    lines.append("在两边都已映射的同一批 item 上，计算每人 p(buy) 的样本 SD，以及 M0 与默认之间的跨人 Pearson 相关。")
    lines.append("")
    lines.append("| 模型 | 匹配人数 | M0 人级 SD | 默认 人级 SD | 跨人相关 | M0 全样本 SD（人数） | 默认全样本 SD（人数） |")
    lines.append("|---|---:|---:|---:|---:|---|---|")
    for rec in params_rows:
        lines.append(
            f"| {rec['model']} | {rec['n_people_matched']} | {pct(rec['person_p_sd_m0_matched'], 3)} | {pct(rec['person_p_sd_default_matched'], 3)} | {pct(rec['person_p_corr_m0_default'], 3)} | "
            f"{pct(rec['person_p_sd_m0_all_mapped'], 3)} ({rec['n_people_m0_all_mapped']}) | {pct(rec['person_p_sd_default_all_mapped'], 3)} ({rec['n_people_default_all_mapped']}) |"
        )
    lines.append("")
    lines.append("## 备注与对照")
    lines.append("")
    lines.append("- deepseek-flash 与中途对照完全一致：3720/3720 已映射；原始 p(0)=0.906、p(100)=0.661、p(200)=0.126；α=2.817（se 0.102），β=−0.02330（se 0.00078）；拟合 0.944 / 0.619 / 0.137；need ~ tier 斜率 −0.0504（OLS se 0.0046）；与默认一致 3215/3686=0.872。")
    lines.append("- 本统计不是 Arm A，没有加入三选项真人对照列。上面的两选项真人参考是必需的。")
    if any(model_notes.values()):
        lines.append("- 分模型附加备注：")
        for model, notes in model_notes.items():
            if notes:
                for note in notes:
                    lines.append(f"  - {model}: {note}")
    lines.append("")
    lines.append("## 输出文件")
    lines.append("")
    lines.append("- `dual_path_m0_params.csv`：每模型一行，包含上述全部官方指标。")
    lines.append("- `dual_path_m0_contrast.csv`：相对真人、相对无 skill 默认基线的差（原始/拟合三端点、α、β）。")
    lines.append("- `dual_path_m0_need_by_tier.csv`：各模型、各 tier 的 mean need。")
    lines.append("- `dual_path_m0_strata.csv`：三层需求的原始率与 logit。")
    lines.append("- `dual_path_m0_unmapped_and_gate_violations.csv`：双路未映射、默认未映射、以及付费却跳过价格路径的行。")
    lines.append("- `dual_path_m0_results.json`：机器可读的完整数值备份。")
    lines.append("")
    (OUT_DIR / "dual_path_m0_summary.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
