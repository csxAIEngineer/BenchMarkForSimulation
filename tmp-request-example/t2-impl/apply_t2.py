#!/usr/bin/env python3
"""Apply isolated T2 (N2P3=不买, keeps T1 N3P2=不买). Does not touch T0/T1/M0 outputs."""
from __future__ import annotations

from pathlib import Path

WT = Path("/Users/shaneson/Github/BenchMarkForSimulation-dual-path")
HERE = Path(__file__).resolve().parent
OLD_ROW = "N=2      不买   不买   不买    买     买"
NEW_ROW = "N=2      不买   不买   不买   不买    买"
OLD_EQ = "  N=2 → 需 P≥3；"
NEW_EQ = "  N=2 → 需 P≥4；"


def t2_from_t1(text: str) -> str:
    if text.count(OLD_ROW) != 1:
        raise SystemExit(f"OLD_ROW count={text.count(OLD_ROW)}")
    if text.count(OLD_EQ) != 1:
        raise SystemExit(f"OLD_EQ count={text.count(OLD_EQ)}")
    return text.replace(OLD_ROW, NEW_ROW, 1).replace(OLD_EQ, NEW_EQ, 1)


def replace_once(text: str, old: str, new: str, label: str) -> str:
    if old not in text:
        raise SystemExit(f"missing snippet for {label}:\n{old}")
    if text.count(old) != 1:
        raise SystemExit(f"{label} matched {text.count(old)} times")
    return text.replace(old, new, 1)


def patch_dual_path() -> None:
    path = WT / "src/popbench/simulate/dual_path.py"
    text = path.read_text()
    if "SKILL_VERSION_T2" in text:
        raise SystemExit("dual_path.py already has T2")
    start = text.index('SKILL_T1 = """')
    end = text.index('"""', start + len('SKILL_T1 = """')) + 3
    skill_t1 = text[start + len('SKILL_T1 = """') : end - 3]
    skill_t2 = t2_from_t1(skill_t1)
    insertion = 'SKILL_VERSION_T2 = "T2"\n\nSKILL_T2 = """' + skill_t2 + '"""\n\n'
    text = text[:end] + "\n\n" + insertion + text[end:].lstrip("\n")
    text = replace_once(
        text,
        '    """Return A (buy) or B (not buy) from the T0 or T1 table. Missing inputs stay None."""\n',
        '    """Return A (buy) or B (not buy) from the T0, T1, or T2 table. Missing inputs stay None."""\n',
        "table_expected_choice docstring",
    )
    text = replace_once(
        text,
        "    if need_intensity == 2:\n"
        '        return "A" if price_intensity >= 3 else "B"\n',
        "    if need_intensity == 2:\n"
        "        threshold = 4 if skill_version == SKILL_VERSION_T2 else 3\n"
        '        return "A" if price_intensity >= threshold else "B"\n',
        "N=2 threshold",
    )
    text = replace_once(
        text,
        "        threshold = 3 if skill_version == SKILL_VERSION_T1 else 2\n",
        "        threshold = 3 if skill_version in {SKILL_VERSION_T1, SKILL_VERSION_T2} else 2\n",
        "N=3 threshold",
    )
    text = replace_once(
        text,
        "        if skill_version in {SKILL_VERSION_T0, SKILL_VERSION_T1}:\n",
        "        if skill_version in {SKILL_VERSION_T0, SKILL_VERSION_T1, SKILL_VERSION_T2}:\n",
        "annotate table version",
    )
    if text.count(NEW_ROW) != 1:
        raise SystemExit(f"T2 N=2 row count={text.count(NEW_ROW)}")
    if "SKILL_T0" in text and text[text.index("SKILL_T0") : text.index("SKILL_T1")].count(OLD_ROW) != 1:
        raise SystemExit("T0 N=2 row missing after patch")
    path.write_text(text)
    print("patched", path)


def patch_run() -> None:
    path = WT / "src/popbench/simulate/run.py"
    text = path.read_text()
    text = replace_once(
        text,
        "    SKILL_T1,\n"
        "    SKILL_VERSION,\n"
        "    SKILL_VERSION_T0,\n"
        "    SKILL_VERSION_T1,\n",
        "    SKILL_T1,\n"
        "    SKILL_T2,\n"
        "    SKILL_VERSION,\n"
        "    SKILL_VERSION_T0,\n"
        "    SKILL_VERSION_T1,\n"
        "    SKILL_VERSION_T2,\n",
        "run imports",
    )
    text = replace_once(
        text,
        '        "dual-path-table-T1": (SKILL_T1, SKILL_VERSION_T1, "T1"),\n'
        "    }\n",
        '        "dual-path-table-T1": (SKILL_T1, SKILL_VERSION_T1, "T1"),\n'
        '        "dual-path-table-T2": (SKILL_T2, SKILL_VERSION_T2, "T2"),\n'
        "    }\n",
        "table_arms",
    )
    text = replace_once(
        text,
        '    if value not in {"three-option", "need-inject", "need-dose", "dual-path", "dual-path-table", "dual-path-table-T1"}:\n'
        '        raise ValueError("arm must be three-option, need-inject, need-dose, dual-path, dual-path-table, dual-path-table-T1, or omitted")\n',
        '    if value not in {"three-option", "need-inject", "need-dose", "dual-path", "dual-path-table", "dual-path-table-T1", "dual-path-table-T2"}:\n'
        '        raise ValueError("arm must be three-option, need-inject, need-dose, dual-path, dual-path-table, dual-path-table-T1, dual-path-table-T2, or omitted")\n',
        "explicit arm",
    )
    path.write_text(text)
    print("patched", path)


def patch_simulate() -> None:
    path = WT / "scripts/simulate.py"
    text = path.read_text()
    text = replace_once(
        text,
        '    if arm not in {"dual-path", "dual-path-table", "dual-path-table-T1"}:\n',
        '    if arm not in {"dual-path", "dual-path-table", "dual-path-table-T1", "dual-path-table-T2"}:\n',
        "lock arms",
    )
    text = replace_once(
        text,
        '    if arm == "dual-path-table-T1":\n'
        '        lock_dir = ROOT / "outputs/simulate/dual-path-T1-logs"\n'
        '    elif arm == "dual-path-table":\n'
        '        lock_dir = ROOT / "outputs/simulate/dual-path-T0-logs"\n'
        "    else:\n"
        '        lock_dir = ROOT / "outputs/simulate/dual-path-logs"\n',
        '    if arm == "dual-path-table-T2":\n'
        '        lock_dir = ROOT / "outputs/simulate/dual-path-T2-logs"\n'
        '    elif arm == "dual-path-table-T1":\n'
        '        lock_dir = ROOT / "outputs/simulate/dual-path-T1-logs"\n'
        '    elif arm == "dual-path-table":\n'
        '        lock_dir = ROOT / "outputs/simulate/dual-path-T0-logs"\n'
        "    else:\n"
        '        lock_dir = ROOT / "outputs/simulate/dual-path-logs"\n',
        "lock dir",
    )
    path.write_text(text)
    print("patched", path)


def write_config() -> None:
    src = WT / "config/simulate_dual_path_table_t1.json"
    dst = WT / "config/simulate_dual_path_table_t2.json"
    text = src.read_text()
    if '"arm": "dual-path-table-T1"' not in text:
        raise SystemExit(f"unexpected T1 config: {text}")
    dst.write_text(text.replace('"arm": "dual-path-table-T1"', '"arm": "dual-path-table-T2"', 1))
    print("wrote", dst)


def patch_tests() -> None:
    path = WT / "tests/test_dual_path.py"
    text = path.read_text()
    if "def test_t2_skill_changes_n2p3_and_keeps_t1_n3p2" in text:
        raise SystemExit("T2 tests already present")
    text = replace_once(
        text,
        "    SKILL_T1,\n"
        "    SKILL_VERSION_T0,\n"
        "    SKILL_VERSION_T1,\n",
        "    SKILL_T1,\n"
        "    SKILL_T2,\n"
        "    SKILL_VERSION_T0,\n"
        "    SKILL_VERSION_T1,\n"
        "    SKILL_VERSION_T2,\n",
        "test imports",
    )
    addition = (HERE / "test_t2_addition.py").read_text()
    if not addition.startswith("\n"):
        addition = "\n" + addition
    path.write_text(text.rstrip() + "\n" + addition)
    print("patched", path)


def write_skills() -> None:
    src = WT / "skills/need-price-dual-path-skill-table-t1-source.md"
    raw = t2_from_t1(src.read_text())
    (WT / "skills/need-price-dual-path-skill-table-t2-source.md").write_text(raw)
    header = (HERE / "skill_t2_header.md").read_text().rstrip()
    footer = (HERE / "skill_t2_footer.md").read_text()
    organized = header + "\n\n```text\n" + raw.rstrip() + "\n```\n\n" + footer
    dest = WT / "skills/需求价格双路思考-查表-T2.md"
    dest.write_text(organized)
    print("wrote", dest)


def main() -> None:
    if not WT.is_dir():
        raise SystemExit(f"missing worktree {WT}")
    patch_dual_path()
    patch_run()
    patch_simulate()
    write_config()
    patch_tests()
    write_skills()
    print("APPLY_T2_OK")


if __name__ == "__main__":
    main()
