#!/usr/bin/env python3
"""Isolate a tail-parallel P0-oos1865 worker that shares the front cache."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

PROTECTED = {
    "outputs/evaluate/triplets.parquet": "a175daab268d7c442e55e97725aa794f1dd85e470325ea16f16e9aba559c0061",
    "outputs/prepro/twin2k_500/sample.json": "abc05542a2672196a1f1a3e1d563404d08a92c96e87a7ca568a8bbb12689dbfd",
    "outputs/simulate/deepseek-flash__dual-path-P0/twin2k_500/responses.jsonl": "c66804173eb8e06094196c43cc13282f105cb7fd3be01a9776670eedb29b1a15",
    "outputs/simulate/deepseek-flash__dual-path-P0-oos100/twin2k_500/responses.jsonl": "4a3d273e2f9720af09423cf83b8c2a0215a738df8e22476267bd7aeceafb1709",
    "tmp-request-example/p0-oos1865/sample_p0_oos1865.json": "27d1c32421082f23c69e7e1ee3facbaad6d3240bc081e1091ab264a863c9ec08",
    "tmp-request-example/p0-oos1865/triplets_p0_oos1865.parquet": "18c3cc5b07e74befe9b0be4c0462749c4d77d95307f2680ae2901f2507310a0a",
}
TRIPLETS_CONTENT_SHA = "9d69db24f0fa85ca3266a75d4fc459a42c537c7578d7fe2adc815dbe0a360c6b"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_protected() -> None:
    for rel, expected in PROTECTED.items():
        path = ROOT / rel
        got = sha256(path)
        if got != expected:
            raise SystemExit(f"protected hash mismatch: {rel}\n expected {expected}\n got      {got}")


def replace_once(path: Path, old: str, new: str) -> None:
    text = path.read_text(encoding="utf-8")
    if new in text and old not in text:
        return
    count = text.count(old)
    if count != 1:
        raise SystemExit(f"{path} expected 1 occurrence of patch text, found {count}")
    path.write_text(text.replace(old, new, 1), encoding="utf-8")


def patch_run_py() -> None:
    path = ROOT / "src/popbench/simulate/run.py"
    replace_once(
        path,
        '        "dual-path-table-P0-oos1865": (SKILL_P0, SKILL_VERSION_P0, "P0-oos1865"),\n',
        '        "dual-path-table-P0-oos1865": (SKILL_P0, SKILL_VERSION_P0, "P0-oos1865"),\n'
        '        "dual-path-table-P0-oos1865-tail": (SKILL_P0, SKILL_VERSION_P0, "P0-oos1865"),\n',
    )
    replace_once(
        path,
        '        target = output_dir / storage / dataset / "responses.jsonl"\n'
        '        if dose_subdir is not None:\n'
        '            target = output_dir / storage / dataset / dose_subdir / "responses.jsonl"\n',
        '        response_storage = _response_storage(config, storage)\n'
        '        target = output_dir / response_storage / dataset / "responses.jsonl"\n'
        '        if dose_subdir is not None:\n'
        '            target = output_dir / response_storage / dataset / dose_subdir / "responses.jsonl"\n',
    )
    allow = (
        '{"three-option", "need-inject", "need-dose", "dual-path", "dual-path-table", '
        '"dual-path-table-T1", "dual-path-table-T2", "dual-path-table-P0", '
        '"dual-path-table-P0-oos100", "dual-path-table-P0-oos1865"}'
    )
    allow_new = allow[:-1] + ', "dual-path-table-P0-oos1865-tail"}'
    replace_once(path, allow, allow_new)
    err = (
        'raise ValueError("arm must be three-option, need-inject, need-dose, dual-path, '
        'dual-path-table, dual-path-table-T1, dual-path-table-T2, dual-path-table-P0, '
        'dual-path-table-P0-oos100, dual-path-table-P0-oos1865, or omitted")'
    )
    err_new = err.replace(
        "dual-path-table-P0-oos1865, or omitted",
        "dual-path-table-P0-oos1865, dual-path-table-P0-oos1865-tail, or omitted",
    )
    replace_once(path, err, err_new)
    helper = (
        "def _explicit_arm(value: object, reasoning_effort: str | None, single_question: bool) -> str | None:\n"
    )
    helper_pre = (
        "def _response_storage(config: Mapping[str, object], storage: str) -> str:\n"
        '    """Write responses to an isolated directory while keeping the shared cache storage."""\n'
        '    override = config.get("output_storage")\n'
        "    if override:\n"
        "        return str(override)\n"
        "    return storage\n\n\n"
    )
    replace_once(path, helper, helper_pre + helper)


def patch_simulate_py() -> None:
    path = ROOT / "scripts/simulate.py"
    allow = (
        '{"dual-path", "dual-path-table", "dual-path-table-T1", "dual-path-table-T2", '
        '"dual-path-table-P0", "dual-path-table-P0-oos100", "dual-path-table-P0-oos1865"}'
    )
    allow_new = allow[:-1] + ', "dual-path-table-P0-oos1865-tail"}'
    replace_once(path, allow, allow_new)
    replace_once(
        path,
        '    if arm == "dual-path-table-P0-oos1865":\n'
        '        lock_dir = ROOT / "outputs/simulate/dual-path-P0-oos1865-logs"\n',
        '    if arm == "dual-path-table-P0-oos1865-tail":\n'
        '        lock_dir = ROOT / "outputs/simulate/dual-path-P0-oos1865-tail-logs"\n'
        '    elif arm == "dual-path-table-P0-oos1865":\n'
        '        lock_dir = ROOT / "outputs/simulate/dual-path-P0-oos1865-logs"\n',
    )


def patch_tests() -> None:
    path = ROOT / "tests/test_simulate.py"
    addition = '''

def test_p0_oos1865_tail_arm_is_accepted_and_shares_cache_storage():
    from popbench.simulate.run import _explicit_arm, _response_storage

    assert _explicit_arm("dual-path-table-P0-oos1865-tail", None, False) == "dual-path-table-P0-oos1865-tail"
    assert _response_storage({}, "deepseek-flash__dual-path-P0-oos1865") == "deepseek-flash__dual-path-P0-oos1865"
    assert (
        _response_storage(
            {"output_storage": "deepseek-flash__dual-path-P0-oos1865-tail"},
            "deepseek-flash__dual-path-P0-oos1865",
        )
        == "deepseek-flash__dual-path-P0-oos1865-tail"
    )
'''
    text = path.read_text(encoding="utf-8")
    if "test_p0_oos1865_tail_arm_is_accepted_and_shares_cache_storage" in text:
        return
    marker = "def test_sample_file_overrides_default_sample(tmp_path: Path):"
    if marker not in text:
        raise SystemExit("could not find insertion point in tests/test_simulate.py")
    path.write_text(text.replace(marker, addition + "\n" + marker, 1), encoding="utf-8")


def write_sample_and_config() -> dict[str, object]:
    src = json.loads((ROOT / "tmp-request-example/p0-oos1865/sample_p0_oos1865.json").read_text(encoding="utf-8"))
    ids = [str(x) for x in src["subject_ids"]]
    if len(ids) != 1865:
        raise SystemExit(f"expected 1865 leftover ids, got {len(ids)}")
    if len(set(ids)) != 1865:
        raise SystemExit("leftover ids are not unique")
    reversed_ids = list(reversed(ids))
    if set(reversed_ids) != set(ids):
        raise SystemExit("reversed sample changed the id set")
    if reversed_ids[0] != ids[-1] or reversed_ids[-1] != ids[0]:
        raise SystemExit("reversed sample is not a reversal")
    sample = dict(src)
    sample["subject_ids"] = reversed_ids
    sample["sampling"] = "leftover 1865 after locked 93 and oos100 seed 42, reversed for tail-parallel worker"
    sample["description"] = (
        "Same 1865 leftover out-of-sample subjects as sample_p0_oos1865.json, in reverse order, "
        "so a second deepseek-flash worker can fill the shared P0-oos1865 cache from the tail."
    )
    sample["order"] = "reversed"
    sample["source_sample"] = "tmp-request-example/p0-oos1865/sample_p0_oos1865.json"
    out_dir = ROOT / "tmp-request-example/p0-oos1865-tail"
    out_dir.mkdir(parents=True, exist_ok=True)
    sample_path = out_dir / "sample_p0_oos1865_tail.json"
    sample_path.write_text(json.dumps(sample, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    provenance = {
        "n": 1865,
        "order": "reversed",
        "source_sample_sha256": sha256(ROOT / "tmp-request-example/p0-oos1865/sample_p0_oos1865.json"),
        "triplets": "tmp-request-example/p0-oos1865/triplets_p0_oos1865.parquet",
        "triplets_file_sha256": sha256(ROOT / "tmp-request-example/p0-oos1865/triplets_p0_oos1865.parquet"),
        "triplets_content_sha256": TRIPLETS_CONTENT_SHA,
        "first_10": reversed_ids[:10],
        "last_10": reversed_ids[-10:],
        "shared_cache_storage": "deepseek-flash__dual-path-P0-oos1865",
        "output_storage": "deepseek-flash__dual-path-P0-oos1865-tail",
        "note": "Reuses the official leftover 1865 triplets; does not rewrite them.",
    }
    (out_dir / "provenance.json").write_text(json.dumps(provenance, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    config = {
        "cards_dir": "outputs/prepro",
        "outcomes_dir": "data/prepro/outcomes",
        "output_dir": "outputs/simulate",
        "datasets": ["twin2k_500"],
        "use_sample": True,
        "sample_file": "tmp-request-example/p0-oos1865-tail/sample_p0_oos1865_tail.json",
        "temperature": 0,
        "timeout": 300,
        "attempts": 3,
        "limit_subjects": None,
        "arm": "dual-path-table-P0-oos1865-tail",
        "output_storage": "deepseek-flash__dual-path-P0-oos1865-tail",
        "questions_per_request": "all",
        "triplets": "tmp-request-example/p0-oos1865/triplets_p0_oos1865.parquet",
        "triplet_sha256": TRIPLETS_CONTENT_SHA,
    }
    config_path = ROOT / "config/simulate_dual_path_table_p0_oos1865_tail.json"
    config_path.write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return {
        "sample_sha256": sha256(sample_path),
        "first_10": reversed_ids[:10],
        "last_10": reversed_ids[-10:],
        "config": str(config_path),
    }


def main() -> None:
    check_protected()
    patch_run_py()
    patch_simulate_py()
    patch_tests()
    info = write_sample_and_config()
    check_protected()
    print(json.dumps({"ok": True, **info}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
