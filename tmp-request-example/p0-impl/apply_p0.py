#!/usr/bin/env python3
"""Apply isolated P0 probability arm. Does not touch T0/T1/T2/M0 outputs."""
from __future__ import annotations

from pathlib import Path

WT = Path("/Users/shaneson/Github/BenchMarkForSimulation-dual-path")
HERE = Path(__file__).resolve().parent
SKILL = (HERE / "SKILL_P0.txt").read_text()
CONSTANTS = (HERE / "p0_constants.py").read_text()


def replace_once(text: str, old: str, new: str, label: str) -> str:
    if old not in text:
        raise SystemExit(f"missing snippet for {label}:\n{old}")
    if text.count(old) != 1:
        raise SystemExit(f"{label} matched {text.count(old)} times")
    return text.replace(old, new, 1)


def helpers_block() -> str:
    # Drop module docstring and future import; keep constants and functions.
    lines = []
    skip_doc = False
    started = False
    raw = CONSTANTS.splitlines()
    i = 0
    while i < len(raw):
        line = raw[i]
        if not started:
            if line.startswith('"""'):
                if line.count('"""') == 1:
                    i += 1
                    while i < len(raw) and '"""' not in raw[i]:
                        i += 1
                    i += 1
                    continue
                i += 1
                continue
            if line.startswith("from __future__"):
                i += 1
                continue
            if line.strip() == "":
                i += 1
                continue
            started = True
        lines.append(line)
        i += 1
    body = "\n".join(lines).rstrip() + "\n"
    return (
        'SKILL_VERSION_P0 = "P0"\n\n'
        'SKILL_P0 = """' + SKILL.rstrip() + '"""\n\n'
        + body
        + "\n"
    )


def patch_dual_path() -> None:
    path = WT / "src/popbench/simulate/dual_path.py"
    text = path.read_text()
    if "SKILL_VERSION_P0" in text:
        raise SystemExit("dual_path.py already has P0")
    text = replace_once(
        text,
        "import re\nfrom collections.abc import Mapping, Sequence\n",
        "import hashlib\nimport re\nfrom collections.abc import Mapping, Sequence\n",
        "hashlib import",
    )
    # Insert after SKILL_T2 closing quotes, before DUAL_PATH_TABLE_SYSTEM
    marker = '  N=3 / 4     → 买\n"""\n\nDUAL_PATH_TABLE_SYSTEM = ('
    # SKILL_T2 ends with this, same footer appears in T0/T1 too. Need last occurrence before DUAL_PATH_TABLE_SYSTEM.
    idx = text.find("DUAL_PATH_TABLE_SYSTEM = (")
    if idx < 0:
        raise SystemExit("missing DUAL_PATH_TABLE_SYSTEM")
    # insert just before DUAL_PATH_TABLE_SYSTEM
    insertion = helpers_block()
    text = text[:idx] + insertion + text[idx:]
    text = replace_once(
        text,
        "        if skill_version in {SKILL_VERSION_T0, SKILL_VERSION_T1, SKILL_VERSION_T2}:\n"
        "            expected = table_expected_choice(\n"
        '                parsed["need_intensity"] if isinstance(parsed["need_intensity"], int) else None,\n'
        '                parsed["price_intensity"] if isinstance(parsed["price_intensity"], int) else None,\n'
        '                price_skipped=bool(parsed["price_skipped"]),\n'
        "                skill_version=skill_version,\n"
        "            )\n"
        '            annotated[-1]["table_choice"] = expected\n'
        '            parsed_choice = parsed["parsed_choice"] if isinstance(parsed["parsed_choice"], str) else None\n'
        '            annotated[-1]["table_agree"] = (\n'
        "                None if expected is None or parsed_choice is None else parsed_choice == expected\n"
        "            )\n",
        "        if skill_version in {SKILL_VERSION_T0, SKILL_VERSION_T1, SKILL_VERSION_T2}:\n"
        "            expected = table_expected_choice(\n"
        '                parsed["need_intensity"] if isinstance(parsed["need_intensity"], int) else None,\n'
        '                parsed["price_intensity"] if isinstance(parsed["price_intensity"], int) else None,\n'
        '                price_skipped=bool(parsed["price_skipped"]),\n'
        "                skill_version=skill_version,\n"
        "            )\n"
        '            annotated[-1]["table_choice"] = expected\n'
        '            parsed_choice = parsed["parsed_choice"] if isinstance(parsed["parsed_choice"], str) else None\n'
        '            annotated[-1]["table_agree"] = (\n'
        "                None if expected is None or parsed_choice is None else parsed_choice == expected\n"
        "            )\n"
        "        if skill_version == SKILL_VERSION_P0:\n"
        "            need = parsed[\"need_intensity\"] if isinstance(parsed[\"need_intensity\"], int) else None\n"
        "            price = parsed[\"price_intensity\"] if isinstance(parsed[\"price_intensity\"], int) else None\n"
        "            draw_u = probability_draw(subject_id, question_id)\n"
        "            pi = table_probability(need, price, price_skipped=bool(parsed[\"price_skipped\"]))\n"
        "            expected = table_prob_choice(\n"
        "                need,\n"
        "                price,\n"
        "                price_skipped=bool(parsed[\"price_skipped\"]),\n"
        "                draw_u=draw_u,\n"
        "            )\n"
        "            annotated[-1][\"draw_u\"] = draw_u\n"
        "            annotated[-1][\"table_prob\"] = pi\n"
        "            annotated[-1][\"table_choice\"] = expected\n"
        "            parsed_choice = parsed[\"parsed_choice\"] if isinstance(parsed[\"parsed_choice\"], str) else None\n"
        "            annotated[-1][\"table_agree\"] = (\n"
        "                None if expected is None or parsed_choice is None else parsed_choice == expected\n"
        "            )\n",
        "annotate P0 fields",
    )
    if 'SKILL_VERSION_P0 = "P0"' not in text:
        raise SystemExit("P0 version missing after patch")
    if "N=4        29     46     38     59     82" not in text:
        raise SystemExit("P0 paid table missing")
    path.write_text(text)
    print("patched", path)


def patch_run() -> None:
    path = WT / "src/popbench/simulate/run.py"
    text = path.read_text()
    text = replace_once(
        text,
        "    DUAL_PATH_SYSTEM,\n"
        "    DUAL_PATH_TABLE_SYSTEM,\n"
        "    SKILL_M0,\n"
        "    SKILL_T0,\n"
        "    SKILL_T1,\n"
        "    SKILL_T2,\n"
        "    SKILL_VERSION,\n"
        "    SKILL_VERSION_T0,\n"
        "    SKILL_VERSION_T1,\n"
        "    SKILL_VERSION_T2,\n",
        "    DUAL_PATH_PROB_SYSTEM,\n"
        "    DUAL_PATH_SYSTEM,\n"
        "    DUAL_PATH_TABLE_SYSTEM,\n"
        "    SKILL_M0,\n"
        "    SKILL_T0,\n"
        "    SKILL_T1,\n"
        "    SKILL_T2,\n"
        "    SKILL_P0,\n"
        "    SKILL_VERSION,\n"
        "    SKILL_VERSION_T0,\n"
        "    SKILL_VERSION_T1,\n"
        "    SKILL_VERSION_T2,\n"
        "    SKILL_VERSION_P0,\n"
        "    prompt_with_probability_draw,\n",
        "run imports",
    )
    text = replace_once(
        text,
        '        "dual-path-table-T2": (SKILL_T2, SKILL_VERSION_T2, "T2"),\n'
        "    }\n",
        '        "dual-path-table-T2": (SKILL_T2, SKILL_VERSION_T2, "T2"),\n'
        '        "dual-path-table-P0": (SKILL_P0, SKILL_VERSION_P0, "P0"),\n'
        "    }\n",
        "table_arms",
    )
    text = replace_once(
        text,
        "                        skill_text=table_skill if dual_path_table else SKILL_M0,\n"
        "                        system=DUAL_PATH_TABLE_SYSTEM if dual_path_table else DUAL_PATH_SYSTEM,\n"
        "                        skill_version=table_version if dual_path_table else SKILL_VERSION,\n",
        "                        skill_text=table_skill if dual_path_table else SKILL_M0,\n"
        "                        system=(\n"
        "                            DUAL_PATH_PROB_SYSTEM\n"
        "                            if table_version == SKILL_VERSION_P0\n"
        "                            else DUAL_PATH_TABLE_SYSTEM if dual_path_table else DUAL_PATH_SYSTEM\n"
        "                        ),\n"
        "                        skill_version=table_version if dual_path_table else SKILL_VERSION,\n",
        "P0 system prompt",
    )
    text = replace_once(
        text,
        '    if value not in {"three-option", "need-inject", "need-dose", "dual-path", "dual-path-table", "dual-path-table-T1", "dual-path-table-T2"}:\n'
        '        raise ValueError("arm must be three-option, need-inject, need-dose, dual-path, dual-path-table, dual-path-table-T1, dual-path-table-T2, or omitted")\n',
        '    if value not in {"three-option", "need-inject", "need-dose", "dual-path", "dual-path-table", "dual-path-table-T1", "dual-path-table-T2", "dual-path-table-P0"}:\n'
        '        raise ValueError("arm must be three-option, need-inject, need-dose, dual-path, dual-path-table, dual-path-table-T1, dual-path-table-T2, dual-path-table-P0, or omitted")\n',
        "explicit arm",
    )
    text = replace_once(
        text,
        "    for question_id, stem, item in questions:\n"
        "        if (subject_id, question_id) not in triplets:\n"
        "            raise ValueError(f\"{subject_id} {question_id} is not in the locked triplets\")\n"
        "        prompts.append((question_id, stem))\n"
        "        items_by_question[question_id] = item\n",
        "    for question_id, stem, item in questions:\n"
        "        if (subject_id, question_id) not in triplets:\n"
        "            raise ValueError(f\"{subject_id} {question_id} is not in the locked triplets\")\n"
        "        if skill_version == SKILL_VERSION_P0:\n"
        "            stem = prompt_with_probability_draw(stem, subject_id, question_id)\n"
        "        prompts.append((question_id, stem))\n"
        "        items_by_question[question_id] = item\n",
        "inject U",
    )
    path.write_text(text)
    print("patched", path)


def patch_simulate() -> None:
    path = WT / "scripts/simulate.py"
    text = path.read_text()
    text = replace_once(
        text,
        '    if arm not in {"dual-path", "dual-path-table", "dual-path-table-T1", "dual-path-table-T2"}:\n',
        '    if arm not in {"dual-path", "dual-path-table", "dual-path-table-T1", "dual-path-table-T2", "dual-path-table-P0"}:\n',
        "lock arms",
    )
    text = replace_once(
        text,
        '    if arm == "dual-path-table-T2":\n'
        '        lock_dir = ROOT / "outputs/simulate/dual-path-T2-logs"\n',
        '    if arm == "dual-path-table-P0":\n'
        '        lock_dir = ROOT / "outputs/simulate/dual-path-P0-logs"\n'
        '    elif arm == "dual-path-table-T2":\n'
        '        lock_dir = ROOT / "outputs/simulate/dual-path-T2-logs"\n',
        "lock dir",
    )
    path.write_text(text)
    print("patched", path)


def write_config() -> None:
    src = WT / "config/simulate_dual_path_table_t2.json"
    dst = WT / "config/simulate_dual_path_table_p0.json"
    text = src.read_text()
    if '"arm": "dual-path-table-T2"' not in text:
        raise SystemExit(f"unexpected T2 config: {text}")
    dst.write_text(text.replace('"arm": "dual-path-table-T2"', '"arm": "dual-path-table-P0"', 1))
    print("wrote", dst)


def patch_tests() -> None:
    path = WT / "tests/test_dual_path.py"
    text = path.read_text()
    if "def test_p0_skill_uses_probability_table_and_persona_need" in text:
        raise SystemExit("P0 tests already present")
    text = replace_once(
        text,
        "    SKILL_T2,\n"
        "    SKILL_VERSION_T0,\n"
        "    SKILL_VERSION_T1,\n"
        "    SKILL_VERSION_T2,\n"
        "    annotate_dual_path,\n"
        "    parse_dual_path,\n"
        "    table_expected_choice,\n",
        "    DUAL_PATH_PROB_SYSTEM,\n"
        "    SKILL_P0,\n"
        "    SKILL_T2,\n"
        "    SKILL_VERSION_P0,\n"
        "    SKILL_VERSION_T0,\n"
        "    SKILL_VERSION_T1,\n"
        "    SKILL_VERSION_T2,\n"
        "    annotate_dual_path,\n"
        "    parse_dual_path,\n"
        "    probability_draw,\n"
        "    prompt_with_probability_draw,\n"
        "    table_expected_choice,\n"
        "    table_prob_choice,\n"
        "    table_probability,\n",
        "test imports",
    )
    addition = (HERE / "test_p0_addition.py").read_text()
    if not addition.startswith("\n"):
        addition = "\n" + addition
    path.write_text(text.rstrip() + "\n" + addition)
    print("patched", path)


def write_skills() -> None:
    raw = SKILL
    (WT / "skills/need-price-dual-path-skill-table-p0-source.md").write_text(raw if raw.endswith("\n") else raw + "\n")
    header = (HERE / "skill_p0_header.md").read_text().rstrip()
    footer = (HERE / "skill_p0_footer.md").read_text()
    organized = header + "\n\n```text\n" + raw.rstrip() + "\n```\n\n" + footer
    dest = WT / "skills/需求价格双路思考-查表-P0.md"
    dest.write_text(organized if organized.endswith("\n") else organized + "\n")
    print("wrote", dest)


def main() -> None:
    if not WT.is_dir():
        raise SystemExit(f"missing worktree {WT}")
    if "结合 persona 内容估算消费习惯" not in SKILL:
        raise SystemExit("SKILL_P0.txt looks wrong")
    patch_dual_path()
    patch_run()
    patch_simulate()
    write_config()
    patch_tests()
    write_skills()
    print("APPLY_P0_OK")


if __name__ == "__main__":
    main()
