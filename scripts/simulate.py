#!/usr/bin/env python3
"""Ask the CR API to simulate pricing decisions for local basic-info cards.

    python3 scripts/simulate.py

Reads ``config/simulate.json``. Cards and outcomes must already exist from
``scripts/build_prepro.py``. Responses are written under ``outputs/simulate/``
and are not committed. Requires ``CR_API_KEY`` in the environment or ``.env``.
"""

from __future__ import annotations

import fcntl
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from cr_api import CRError  # noqa: E402
from popbench.simulate.run import run_simulation  # noqa: E402



def _acquire_dual_path_lock(config: dict) -> object | None:
    """Keep a second process from running the same dual-path model at once."""
    arm = str(config.get("arm") or "")
    if arm not in {"dual-path", "dual-path-table", "dual-path-table-T1", "dual-path-table-T2", "dual-path-table-P0", "dual-path-table-P0-oos100", "dual-path-table-P0-oos1865", "dual-path-table-P0-oos1865-tail", "dual-path-table-P0-tail", "dual-path-table-P0-oos1965", "dual-path-table-P0-oos1965-tail"}:
        return None
    model = str(config.get("model") or "")
    if not model:
        return None
    if arm == "dual-path-table-P0-oos1965-tail":
        lock_dir = ROOT / "outputs/simulate/dual-path-P0-oos1965-tail-logs"
    elif arm == "dual-path-table-P0-oos1965":
        lock_dir = ROOT / "outputs/simulate/dual-path-P0-oos1965-logs"
    elif arm == "dual-path-table-P0-oos1865-tail":
        lock_dir = ROOT / "outputs/simulate/dual-path-P0-oos1865-tail-logs"
    elif arm == "dual-path-table-P0-tail":
        lock_dir = ROOT / "outputs/simulate/dual-path-P0-tail-logs"
    elif arm == "dual-path-table-P0-oos1865":
        lock_dir = ROOT / "outputs/simulate/dual-path-P0-oos1865-logs"
    elif arm == "dual-path-table-P0-oos100":
        lock_dir = ROOT / "outputs/simulate/dual-path-P0-oos100-logs"
    elif arm == "dual-path-table-P0":
        lock_dir = ROOT / "outputs/simulate/dual-path-P0-logs"
    elif arm == "dual-path-table-T2":
        lock_dir = ROOT / "outputs/simulate/dual-path-T2-logs"
    elif arm == "dual-path-table-T1":
        lock_dir = ROOT / "outputs/simulate/dual-path-T1-logs"
    elif arm == "dual-path-table":
        lock_dir = ROOT / "outputs/simulate/dual-path-T0-logs"
    else:
        lock_dir = ROOT / "outputs/simulate/dual-path-logs"
    lock_dir.mkdir(parents=True, exist_ok=True)
    handle = open(lock_dir / f"{model}.lock", "a+")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print(f"skip: {model} already has a running {arm} job", file=sys.stderr)
        handle.close()
        raise SystemExit(0)
    handle.seek(0)
    handle.truncate()
    handle.write(str(os.getpid()))
    handle.flush()
    return handle


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Simulate pricing answers through the CR API.")
    parser.add_argument("config", nargs="?", default=str(ROOT / "config" / "simulate.json"))
    parser.add_argument("--limit-subjects", type=int, default=None)
    parser.add_argument("--model", default=None, help="CR text model id; default is the config value")
    parser.add_argument("--need-arm", default=None, help="Dose arm N1, N2, N3, N4, or BUD")
    args = parser.parse_args(argv)
    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    if args.limit_subjects is not None:
        config["limit_subjects"] = args.limit_subjects
    if args.model:
        config["model"] = args.model
    if args.need_arm:
        config["need_arm"] = args.need_arm
    lock = _acquire_dual_path_lock(config)
    try:
        summary = run_simulation(ROOT, config)
    except (OSError, ValueError, KeyError, CRError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
