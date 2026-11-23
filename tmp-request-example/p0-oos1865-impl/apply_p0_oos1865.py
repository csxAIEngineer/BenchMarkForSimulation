#!/usr/bin/env python3
"""Build isolated P0-oos1865 sample/triplets/config and allow the new arm.

Does not overwrite official sample.json, official triplets, in-sample P0,
P0-oos100, M0, T0, T1, or T2 outputs/caches.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if not (ROOT / "src/popbench/simulate/run.py").is_file():
    # Allow running from tmp-request-example/p0-oos1865-impl/ or /workspace copy after copy.
    for candidate in (
        Path("/Users/shaneson/Github/BenchMarkForSimulation-dual-path"),
        Path(__file__).resolve().parents[3] if len(Path(__file__).resolve().parents) > 3 else Path("/"),
    ):
        if (candidate / "src/popbench/simulate/run.py").is_file():
            ROOT = candidate
            break

sys.path.insert(0, str(ROOT / "src"))

from popbench.evaluate.arm_a import (  # noqa: E402
    content_sha256,
    file_sha256,
    product_maxima,
    triplets_from_responses,
    write_triplets,
    read_triplets,
)

PROTECTED = [
    ROOT / "outputs/evaluate/triplets.parquet",
    ROOT / "outputs/prepro/twin2k_500/sample.json",
    ROOT / "outputs/simulate/deepseek-flash__dual-path-P0/twin2k_500/responses.jsonl",
    ROOT / "outputs/simulate/deepseek-flash__dual-path-P0/twin2k_500/manifest.json",
    ROOT / "outputs/simulate/deepseek-flash__dual-path-P0-oos100/twin2k_500/responses.jsonl",
    ROOT / "outputs/simulate/deepseek-flash__dual-path-P0-oos100/twin2k_500/manifest.json",
    ROOT / "outputs/simulate/deepseek-flash__dual-path/twin2k_500/responses.jsonl",
    ROOT / "outputs/simulate/deepseek-flash__dual-path-T0/twin2k_500/responses.jsonl",
    ROOT / "tmp-request-example/p0-oos100/sample_p0_oos100.json",
    ROOT / "tmp-request-example/p0-oos100/triplets_p0_oos100.parquet",
    ROOT / "config/simulate_dual_path_table_p0.json",
    ROOT / "config/simulate_dual_path_table_p0_oos100.json",
]

EXPECTED = {
    str(ROOT / "outputs/evaluate/triplets.parquet"): "a175daab268d7c442e55e97725aa794f1dd85e470325ea16f16e9aba559c0061",
    str(ROOT / "outputs/prepro/twin2k_500/sample.json"): "abc05542a2672196a1f1a3e1d563404d08a92c96e87a7ca568a8bbb12689dbfd",
    str(ROOT / "outputs/simulate/deepseek-flash__dual-path-P0/twin2k_500/responses.jsonl"): "c66804173eb8e06094196c43cc13282f105cb7fd3be01a9776670eedb29b1a15",
    str(ROOT / "outputs/simulate/deepseek-flash__dual-path-P0-oos100/twin2k_500/responses.jsonl"): "4a3d273e2f9720af09423cf83b8c2a0215a738df8e22476267bd7aeceafb1709",
}

OOS100_CONTENT = "dc27d134abcdcec2c631c5c21860d5156c1797adbed7c3a5ecf3f941274d616a"

OUT_DIR = ROOT / "tmp-request-example/p0-oos1865"
SAMPLE_PATH = OUT_DIR / "sample_p0_oos1865.json"
TRIPLETS_PATH = OUT_DIR / "triplets_p0_oos1865.parquet"
PROVENANCE_PATH = OUT_DIR / "provenance.json"
CONFIG_PATH = ROOT / "config/simulate_dual_path_table_p0_oos1865.json"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def snapshot(paths: list[Path]) -> dict[str, tuple[str, float] | None]:
    out: dict[str, tuple[str, float] | None] = {}
    for path in paths:
        if not path.is_file():
            out[str(path)] = None
            continue
        out[str(path)] = (sha256_file(path), path.stat().st_mtime)
    return out


def assert_protected(before: dict[str, tuple[str, float] | None], after: dict[str, tuple[str, float] | None]) -> None:
    for path, prev in before.items():
        now = after.get(path)
        if prev != now:
            raise SystemExit(f"protected file changed: {path}\n  before={prev}\n  after={now}")
        expected = EXPECTED.get(path)
        if expected and prev is not None and prev[0] != expected:
            raise SystemExit(f"protected hash mismatch at start: {path} {prev[0]}")


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def outcomes_index(rows: list[dict]) -> dict[str, list[dict]]:
    indexed: dict[str, list[dict]] = {}
    for row in rows:
        indexed[str(row["subject_id"])] = list(row["items"])
    return indexed


def keys_as_responses(indexed: dict[str, list[dict]], subject_ids: list[str]) -> list[dict[str, str]]:
    responses = []
    for subject_id in subject_ids:
        items = indexed.get(subject_id)
        if items is None:
            raise SystemExit(f"subject {subject_id} missing from outcomes")
        for item in items:
            responses.append({"subject_id": subject_id, "question_id": str(item["question_id"])})
    return responses


def patch_once(path: Path, old: str, new: str, *, required: bool = True) -> bool:
    text = path.read_text(encoding="utf-8")
    if new in text and old not in text:
        return False
    if old not in text:
        if required:
            raise SystemExit(f"patch anchor not found in {path}: {old[:120]}")
        return False
    updated = text.replace(old, new, 1)
    if text.count(old) != 1:
        raise SystemExit(f"patch anchor not unique in {path}: {old[:120]}")
    path.write_text(updated, encoding="utf-8")
    return True


def apply_code_patches() -> list[str]:
    changed = []
    run_py = ROOT / "src/popbench/simulate/run.py"
    if patch_once(
        run_py,
        '        "dual-path-table-P0-oos100": (SKILL_P0, SKILL_VERSION_P0, "P0-oos100"),\n    }',
        '        "dual-path-table-P0-oos100": (SKILL_P0, SKILL_VERSION_P0, "P0-oos100"),\n'
        '        "dual-path-table-P0-oos1865": (SKILL_P0, SKILL_VERSION_P0, "P0-oos1865"),\n    }',
    ):
        changed.append("run.py table_arms")
    old_allow = (
        'if value not in {"three-option", "need-inject", "need-dose", "dual-path", "dual-path-table", '
        '"dual-path-table-T1", "dual-path-table-T2", "dual-path-table-P0", "dual-path-table-P0-oos100"}:'
    )
    new_allow = (
        'if value not in {"three-option", "need-inject", "need-dose", "dual-path", "dual-path-table", '
        '"dual-path-table-T1", "dual-path-table-T2", "dual-path-table-P0", "dual-path-table-P0-oos100", '
        '"dual-path-table-P0-oos1865"}:'
    )
    if patch_once(run_py, old_allow, new_allow):
        changed.append("run.py allowlist")
    old_err = (
        'raise ValueError("arm must be three-option, need-inject, need-dose, dual-path, dual-path-table, '
        'dual-path-table-T1, dual-path-table-T2, dual-path-table-P0, dual-path-table-P0-oos100, or omitted")'
    )
    new_err = (
        'raise ValueError("arm must be three-option, need-inject, need-dose, dual-path, dual-path-table, '
        'dual-path-table-T1, dual-path-table-T2, dual-path-table-P0, dual-path-table-P0-oos100, '
        'dual-path-table-P0-oos1865, or omitted")'
    )
    if patch_once(run_py, old_err, new_err):
        changed.append("run.py error string")

    sim_py = ROOT / "scripts/simulate.py"
    old_sim_allow = (
        'if arm not in {"dual-path", "dual-path-table", "dual-path-table-T1", "dual-path-table-T2", '
        '"dual-path-table-P0", "dual-path-table-P0-oos100"}:'
    )
    new_sim_allow = (
        'if arm not in {"dual-path", "dual-path-table", "dual-path-table-T1", "dual-path-table-T2", '
        '"dual-path-table-P0", "dual-path-table-P0-oos100", "dual-path-table-P0-oos1865"}:'
    )
    if patch_once(sim_py, old_sim_allow, new_sim_allow):
        changed.append("simulate.py allowlist")
    if patch_once(
        sim_py,
        '    if arm == "dual-path-table-P0-oos100":\n        lock_dir = ROOT / "outputs/simulate/dual-path-P0-oos100-logs"\n',
        '    if arm == "dual-path-table-P0-oos1865":\n'
        '        lock_dir = ROOT / "outputs/simulate/dual-path-P0-oos1865-logs"\n'
        '    elif arm == "dual-path-table-P0-oos100":\n'
        '        lock_dir = ROOT / "outputs/simulate/dual-path-P0-oos100-logs"\n',
    ):
        changed.append("simulate.py lock dir")

    test_py = ROOT / "tests/test_simulate.py"
    needle = '''def test_p0_oos100_arm_is_accepted_and_isolated_from_p0():
    from popbench.simulate.run import _explicit_arm

    assert _explicit_arm("dual-path-table-P0", None, False) == "dual-path-table-P0"
    assert _explicit_arm("dual-path-table-P0-oos100", None, False) == "dual-path-table-P0-oos100"
'''
    insert = '''def test_p0_oos100_arm_is_accepted_and_isolated_from_p0():
    from popbench.simulate.run import _explicit_arm

    assert _explicit_arm("dual-path-table-P0", None, False) == "dual-path-table-P0"
    assert _explicit_arm("dual-path-table-P0-oos100", None, False) == "dual-path-table-P0-oos100"
    assert _explicit_arm("dual-path-table-P0-oos1865", None, False) == "dual-path-table-P0-oos1865"


def test_p0_oos1865_arm_is_accepted_and_isolated_from_p0_and_oos100():
    from popbench.simulate.run import _explicit_arm

    assert _explicit_arm("dual-path-table-P0", None, False) == "dual-path-table-P0"
    assert _explicit_arm("dual-path-table-P0-oos100", None, False) == "dual-path-table-P0-oos100"
    assert _explicit_arm("dual-path-table-P0-oos1865", None, False) == "dual-path-table-P0-oos1865"
'''
    if "dual-path-table-P0-oos1865" not in test_py.read_text(encoding="utf-8"):
        if patch_once(test_py, needle, insert):
            changed.append("tests/test_simulate.py")
    return changed


def main() -> int:
    before = snapshot(PROTECTED)
    for path, expected in EXPECTED.items():
        current = before.get(path)
        if current is None:
            raise SystemExit(f"missing protected file: {path}")
        if current[0] != expected:
            raise SystemExit(f"protected hash mismatch at start: {path} {current[0]} != {expected}")

    official_sample = json.loads((ROOT / "outputs/prepro/twin2k_500/sample.json").read_text(encoding="utf-8"))
    locked_ids = [str(x) for x in official_sample["subject_ids"]]
    locked_set = set(locked_ids)
    oos100_sample = json.loads((ROOT / "tmp-request-example/p0-oos100/sample_p0_oos100.json").read_text(encoding="utf-8"))
    oos100_ids = [str(x) for x in oos100_sample["subject_ids"]]
    oos100_set = set(oos100_ids)
    if len(oos100_ids) != 100:
        raise SystemExit(f"oos100 sample has {len(oos100_ids)} ids")

    outcomes = load_jsonl(ROOT / "data/prepro/outcomes/twin2k_500/outcomes.jsonl")
    all_ids = [str(row["subject_id"]) for row in outcomes]
    if len(all_ids) != 2058:
        raise SystemExit(f"outcomes has {len(all_ids)} subjects, expected 2058")
    if len(set(all_ids)) != 2058:
        raise SystemExit("outcomes subject ids are not unique")

    oos_sorted = sorted((i for i in all_ids if i not in locked_set), key=int)
    if len(oos_sorted) != 1965:
        raise SystemExit(f"oos pool is {len(oos_sorted)}, expected 1965")
    import random

    redrawn = random.Random(42).sample(oos_sorted, 100)
    if redrawn != oos100_ids:
        raise SystemExit("could not reproduce the official oos100 draw; refusing to build leftover sample")

    rest = [i for i in oos_sorted if i not in oos100_set]
    if len(rest) != 1865:
        raise SystemExit(f"leftover is {len(rest)}, expected 1865")
    if set(rest) & oos100_set or set(rest) & locked_set:
        raise SystemExit("leftover overlaps locked 93 or oos100")
    if set(rest) | oos100_set | locked_set != set(all_ids):
        raise SystemExit("93 + 100 + 1865 does not cover all 2058")

    indexed = outcomes_index(outcomes)
    maxima = product_maxima(outcomes, locked_set)

    # Reproduce oos100 content hash without writing.
    oos100_rows = triplets_from_responses(keys_as_responses(indexed, oos100_ids), indexed, maxima)
    got = content_sha256(oos100_rows)
    if got != OOS100_CONTENT:
        raise SystemExit(f"failed to reproduce oos100 content sha: {got}")
    existing_oos100 = content_sha256(read_triplets(ROOT / "tmp-request-example/p0-oos100/triplets_p0_oos100.parquet"))
    if existing_oos100 != OOS100_CONTENT:
        raise SystemExit("existing oos100 parquet content hash drifted")

    rows = triplets_from_responses(keys_as_responses(indexed, rest), indexed, maxima)
    if len(rows) != 1865 * 40:
        raise SystemExit(f"expected {1865 * 40} triplets, got {len(rows)}")
    n_free = sum(1 for row in rows if int(row["tier"]) == 0)
    content = content_sha256(rows)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sample_payload = {
        "dataset": "twin2k_500",
        "description": (
            "The remaining 1865 out-of-sample subjects in outcomes.jsonl after excluding "
            "the locked Twin2K-500 n=93 seed-42 sample and the already-run P0-oos100 draw "
            "(sorted numeric ids, random.Random(42).sample). Used only for the isolated "
            "P0-oos1865 run. Pi table is frozen from the locked 93 and is not re-estimated."
        ),
        "n": 1865,
        "population_size": 1965,
        "seed": 42,
        "sampling": (
            "oos pool = all 2058 outcomes subjects minus locked 93; leftover = sorted "
            "numeric oos ids minus the official oos100 draw; subject_ids kept in that sorted order"
        ),
        "source_outcomes": "data/prepro/outcomes/twin2k_500/outcomes.jsonl",
        "excluded_locked_sample": "outputs/prepro/twin2k_500/sample.json",
        "excluded_locked_n": 93,
        "excluded_locked_seed": 42,
        "excluded_oos100_sample": "tmp-request-example/p0-oos100/sample_p0_oos100.json",
        "excluded_oos100_n": 100,
        "subject_ids": rest,
    }
    if SAMPLE_PATH.exists() or TRIPLETS_PATH.exists() or CONFIG_PATH.exists():
        # idempotent only if identical
        if SAMPLE_PATH.exists():
            prev = json.loads(SAMPLE_PATH.read_text(encoding="utf-8"))
            if prev.get("subject_ids") != rest:
                raise SystemExit("sample_p0_oos1865.json already exists with different ids")
        if TRIPLETS_PATH.exists():
            prev_hash = content_sha256(read_triplets(TRIPLETS_PATH))
            if prev_hash != content:
                raise SystemExit("triplets_p0_oos1865.parquet already exists with different content")
        if CONFIG_PATH.exists():
            prev_cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
            if prev_cfg.get("arm") != "dual-path-table-P0-oos1865":
                raise SystemExit("existing oos1865 config has a different arm")

    SAMPLE_PATH.write_text(json.dumps(sample_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    file_hash = write_triplets(TRIPLETS_PATH, rows)
    if content_sha256(read_triplets(TRIPLETS_PATH)) != content:
        raise SystemExit("written triplets content hash mismatch")

    config = {
        "cards_dir": "outputs/prepro",
        "outcomes_dir": "data/prepro/outcomes",
        "output_dir": "outputs/simulate",
        "datasets": ["twin2k_500"],
        "use_sample": True,
        "sample_file": "tmp-request-example/p0-oos1865/sample_p0_oos1865.json",
        "temperature": 0,
        "timeout": 300,
        "attempts": 3,
        "limit_subjects": None,
        "arm": "dual-path-table-P0-oos1865",
        "questions_per_request": "all",
        "triplets": "tmp-request-example/p0-oos1865/triplets_p0_oos1865.parquet",
        "triplet_sha256": content,
    }
    CONFIG_PATH.write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    provenance = {
        "arm": "dual-path-table-P0-oos1865",
        "content_sha256": content,
        "file_sha256": file_hash,
        "n_questions": len(rows),
        "n_subjects": 1865,
        "n_free_tier": n_free,
        "sample_seed": 42,
        "sample_file": "tmp-request-example/p0-oos1865/sample_p0_oos1865.json",
        "triplets": "tmp-request-example/p0-oos1865/triplets_p0_oos1865.parquet",
        "product_maxima_from": "locked 93 in outputs/prepro/twin2k_500/sample.json (identical to all 2058)",
        "official_triplets_untouched": "outputs/evaluate/triplets.parquet",
        "official_triplets_file_sha256": EXPECTED[str(ROOT / "outputs/evaluate/triplets.parquet")],
        "excluded_oos100": "tmp-request-example/p0-oos100/sample_p0_oos100.json",
        "skill_version": "P0",
        "pi_table_frozen": True,
        "first10_subject_ids": rest[:10],
        "last10_subject_ids": rest[-10:],
    }
    PROVENANCE_PATH.write_text(json.dumps(provenance, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    patches = apply_code_patches()
    after = snapshot(PROTECTED)
    assert_protected(before, after)

    print(
        json.dumps(
            {
                "ok": True,
                "n_subjects": 1865,
                "n_questions": len(rows),
                "n_free_tier": n_free,
                "content_sha256": content,
                "file_sha256": file_hash,
                "first10": rest[:10],
                "patches": patches,
                "protected_unchanged": True,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
