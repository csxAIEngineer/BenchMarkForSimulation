#!/usr/bin/env python3
"""Apply isolated T1 (N3P2=不买) changes on the dual-path worktree. Does not touch T0/M0 outputs."""
from __future__ import annotations

from pathlib import Path

WT = Path("/Users/shaneson/Github/BenchMarkForSimulation-dual-path")
HERE = Path(__file__).resolve().parent
OLD_ROW = "N=3      不买   不买    买     买     买"
NEW_ROW = "N=3      不买   不买   不买    买     买"
OLD_EQ = "  N=3 → 需 P≥2；"
NEW_EQ = "  N=3 → 需 P≥3；"


def t1_from_t0(text: str) -> str:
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
    if "SKILL_VERSION_T1" in text:
        raise SystemExit("dual_path.py already has T1")
    start = text.index('SKILL_T0 = """')
    end = text.index('"""', start + len('SKILL_T0 = """')) + 3
    skill_t0 = text[start + len('SKILL_T0 = """') : end - 3]
    skill_t1 = t1_from_t0(skill_t0)
    insertion = 'SKILL_VERSION_T1 = "T1"\n\nSKILL_T1 = """' + skill_t1 + '"""\n\n'
    text = text[:end] + "\n\n" + insertion + text[end:].lstrip("\n")
    text = replace_once(
        text,
        "def table_expected_choice(need_intensity: int | None, price_intensity: int | None, *, price_skipped: bool) -> str | None:\n"
        '    """Return A (buy) or B (not buy) from the T0 table. Missing inputs stay None."""\n',
        "def table_expected_choice(\n"
        "    need_intensity: int | None,\n"
        "    price_intensity: int | None,\n"
        "    *,\n"
        "    price_skipped: bool,\n"
        "    skill_version: str = SKILL_VERSION_T0,\n"
        ") -> str | None:\n"
        '    """Return A (buy) or B (not buy) from the T0 or T1 table. Missing inputs stay None."""\n',
        "table_expected_choice signature",
    )
    text = replace_once(
        text,
        "    if need_intensity == 3:\n"
        '        return "A" if price_intensity >= 2 else "B"\n',
        "    if need_intensity == 3:\n"
        "        threshold = 3 if skill_version == SKILL_VERSION_T1 else 2\n"
        '        return "A" if price_intensity >= threshold else "B"\n',
        "N=3 threshold",
    )
    text = replace_once(
        text,
        "        if skill_version == SKILL_VERSION_T0:\n"
        "            expected = table_expected_choice(\n"
        '                parsed["need_intensity"] if isinstance(parsed["need_intensity"], int) else None,\n'
        '                parsed["price_intensity"] if isinstance(parsed["price_intensity"], int) else None,\n'
        "                price_skipped=bool(parsed[\"price_skipped\"]),\n"
        "            )\n",
        "        if skill_version in {SKILL_VERSION_T0, SKILL_VERSION_T1}:\n"
        "            expected = table_expected_choice(\n"
        '                parsed["need_intensity"] if isinstance(parsed["need_intensity"], int) else None,\n'
        '                parsed["price_intensity"] if isinstance(parsed["price_intensity"], int) else None,\n'
        "                price_skipped=bool(parsed[\"price_skipped\"]),\n"
        "                skill_version=skill_version,\n"
        "            )\n",
        "annotate table version",
    )
    if text.count(OLD_ROW) != 1 or text.count(NEW_ROW) != 1:
        raise SystemExit(f"row counts T0={text.count(OLD_ROW)} T1={text.count(NEW_ROW)}")
    path.write_text(text)
    print("patched", path)


def patch_run() -> None:
    path = WT / "src/popbench/simulate/run.py"
    text = path.read_text()
    text = replace_once(
        text,
        "    SKILL_T0,\n"
        "    SKILL_VERSION,\n"
        "    SKILL_VERSION_T0,\n",
        "    SKILL_T0,\n"
        "    SKILL_T1,\n"
        "    SKILL_VERSION,\n"
        "    SKILL_VERSION_T0,\n"
        "    SKILL_VERSION_T1,\n",
        "run imports",
    )
    text = replace_once(
        text,
        '    dual_path = arm == "dual-path"\n'
        '    dual_path_table = arm == "dual-path-table"\n',
        '    dual_path = arm == "dual-path"\n'
        "    table_arms = {\n"
        '        "dual-path-table": (SKILL_T0, SKILL_VERSION_T0, "T0"),\n'
        '        "dual-path-table-T1": (SKILL_T1, SKILL_VERSION_T1, "T1"),\n'
        "    }\n"
        "    dual_path_table = arm in table_arms\n"
        "    table_skill, table_version, table_tag = table_arms.get(arm, (None, None, None))\n",
        "table_arms",
    )
    text = replace_once(
        text,
        "        elif dual_path_table:\n"
        '            storage = f"{model}__dual-path-T0"\n',
        "        elif dual_path_table:\n"
        '            storage = f"{model}__dual-path-{table_tag}"\n',
        "storage",
    )
    text = replace_once(
        text,
        "                        skill_text=SKILL_T0 if dual_path_table else SKILL_M0,\n"
        "                        system=DUAL_PATH_TABLE_SYSTEM if dual_path_table else DUAL_PATH_SYSTEM,\n"
        "                        skill_version=SKILL_VERSION_T0 if dual_path_table else SKILL_VERSION,\n",
        "                        skill_text=table_skill if dual_path_table else SKILL_M0,\n"
        "                        system=DUAL_PATH_TABLE_SYSTEM if dual_path_table else DUAL_PATH_SYSTEM,\n"
        "                        skill_version=table_version if dual_path_table else SKILL_VERSION,\n",
        "batch skill",
    )
    text = replace_once(
        text,
        "        elif dual_path_table:\n"
        '            manifest["arm"] = "dual-path-table"\n'
        '            manifest["skill_version"] = SKILL_VERSION_T0\n',
        "        elif dual_path_table:\n"
        '            manifest["arm"] = arm\n'
        '            manifest["skill_version"] = table_version\n',
        "manifest",
    )
    text = replace_once(
        text,
        '    if value not in {"three-option", "need-inject", "need-dose", "dual-path", "dual-path-table"}:\n'
        '        raise ValueError("arm must be three-option, need-inject, need-dose, dual-path, dual-path-table, or omitted")\n',
        '    if value not in {"three-option", "need-inject", "need-dose", "dual-path", "dual-path-table", "dual-path-table-T1"}:\n'
        '        raise ValueError("arm must be three-option, need-inject, need-dose, dual-path, dual-path-table, dual-path-table-T1, or omitted")\n',
        "explicit arm",
    )
    path.write_text(text)
    print("patched", path)


def patch_simulate() -> None:
    path = WT / "scripts/simulate.py"
    text = path.read_text()
    text = replace_once(
        text,
        '    if arm not in {"dual-path", "dual-path-table"}:\n',
        '    if arm not in {"dual-path", "dual-path-table", "dual-path-table-T1"}:\n',
        "lock arms",
    )
    text = replace_once(
        text,
        "    lock_dir = ROOT / (\n"
        '        "outputs/simulate/dual-path-T0-logs" if arm == "dual-path-table" else "outputs/simulate/dual-path-logs"\n'
        "    )\n",
        '    if arm == "dual-path-table-T1":\n'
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
    src = WT / "config/simulate_dual_path_table.json"
    dst = WT / "config/simulate_dual_path_table_t1.json"
    text = src.read_text()
    if '"arm": "dual-path-table"' not in text:
        raise SystemExit(f"unexpected T0 config: {text}")
    dst.write_text(text.replace('"arm": "dual-path-table"', '"arm": "dual-path-table-T1"', 1))
    print("wrote", dst)


def patch_tests() -> None:
    path = WT / "tests/test_dual_path.py"
    text = path.read_text()
    if "def test_t1_skill_changes_only_n3p2" in text:
        raise SystemExit("T1 tests already present")
    text = replace_once(
        text,
        "    SKILL_T0,\n"
        "    SKILL_VERSION_T0,\n",
        "    SKILL_T0,\n"
        "    SKILL_T1,\n"
        "    SKILL_VERSION_T0,\n"
        "    SKILL_VERSION_T1,\n",
        "test imports",
    )
    addition = (HERE / "test_t1_addition.py").read_text()
    if not addition.startswith("\n"):
        addition = "\n" + addition
    path.write_text(text.rstrip() + "\n" + addition)
    print("patched", path)


def write_skills() -> None:
    src = WT / "skills/need-price-dual-path-skill-table-source.md"
    raw = t1_from_t0(src.read_text())
    (WT / "skills/need-price-dual-path-skill-table-t1-source.md").write_text(raw)
    header = (HERE / "skill_t1_header.md").read_text().rstrip()
    footer = (HERE / "skill_t1_footer.md").read_text()
    organized = header + "\n\n```text\n" + raw.rstrip() + "\n```\n\n" + footer
    dest = WT / "skills/需求价格双路思考-查表-T1.md"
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
    print("APPLY_T1_OK")


if __name__ == "__main__":
    main()
