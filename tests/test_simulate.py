"""CR simulation requests use local cards and do not send held-out answers."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from cr_api.client import TEXT_MODELS
from popbench.simulate.prompt import build_messages, question_prompt
from popbench.simulate.run import known_model_ids, run_simulation


def test_cr_text_models_remain_the_simulation_catalog():
    assert "deepseek-v4-pro" in known_model_ids()
    assert known_model_ids() == {model for family in TEXT_MODELS.values() for model in family}


def test_prompt_keeps_the_card_and_drops_the_human_answer():
    item = {
        "answer": "SECRET_HUMAN_BID",
        "answer_position": 2,
        "question_id": "QID9_1",
        "question_text": "Would you buy oat milk at $3.40?",
    }
    prompt = question_prompt(item)
    messages = build_messages("## Identity\npid: 7\n", [("QID9_1", prompt)])
    blob = "\n".join(message["content"] for message in messages)
    assert "SECRET_HUMAN_BID" not in blob
    assert "answer_position" not in blob
    assert "Would you buy oat milk at $3.40?" in blob
    assert "pid: 7" in blob
    assert messages[0]["role"] == "system"


def test_bdm_purchase_prompt_uses_the_draw_and_not_the_decision():
    item = {
        "answer": "PURCHASED_SECRET",
        "question_id": "conclusion_purchased_product",
        "question_text": "",
        "stimulus": {
            "conclusion_generated_price": "1.25",
            "conclusion_selected_product": "local_field",
        },
    }
    prompt = question_prompt(item)
    assert "local_field" in prompt
    assert "1.25" in prompt
    assert "PURCHASED_SECRET" not in prompt
    assert "TRUE or FALSE" in prompt


def test_run_calls_cr_and_writes_local_responses(tmp_path: Path):
    root = tmp_path
    _write_inputs(root)
    calls: list[dict] = []

    class FakeCR:
        def chat(self, messages, model="deepseek-v4-pro", temperature=None, timeout=300):
            calls.append({"messages": messages, "model": model, "temperature": temperature})
            return SimpleNamespace(
                content=json.dumps(
                    {"answers": [{"question_id": "QID9_1", "answer": "Buy"}]},
                    ensure_ascii=False,
                )
            )

    summary = run_simulation(
        root,
        {
            "attempts": 1,
            "cards_dir": "cards",
            "datasets": ["twin2k_500"],
            "limit_subjects": 1,
            "model": "deepseek-v4-pro",
            "outcomes_dir": "outcomes",
            "output_dir": "out",
            "temperature": 0,
            "timeout": 30,
            "use_sample": True,
        },
        client=FakeCR(),
    )
    assert summary["provider"] == "cr"
    assert calls and calls[0]["model"] == "deepseek-v4-pro"
    user = calls[0]["messages"][1]["content"]
    persona, _questions = user.split("## Questions", 1)
    assert "Sex: What is the sex that you were assigned at birth?: Female" in persona
    assert "## Identity" not in persona
    assert "## Basics" not in persona
    assert "QID" not in persona
    assert "evidence" not in user
    assert "ONLY_IN_AUDIT" not in user
    assert "SECRET_HUMAN_BID" not in user
    written = Path(summary["responses"][0])
    row = json.loads(written.read_text(encoding="utf-8").splitlines()[0])
    assert row["answer"] == "Buy"
    assert row["parse_error"] is None
    assert "human" not in row
    again = run_simulation(
        root,
        {
            "attempts": 1,
            "cards_dir": "cards",
            "datasets": ["twin2k_500"],
            "limit_subjects": 1,
            "model": "deepseek-v4-pro",
            "outcomes_dir": "outcomes",
            "output_dir": "out",
            "temperature": 0,
            "timeout": 30,
            "use_sample": True,
        },
        client=FakeCR(),
    )
    assert len(calls) == 1
    assert again["responses"]


def test_reasoning_effort_is_cache_isolated_and_sent(tmp_path: Path) -> None:
    root = tmp_path
    _write_inputs(root)
    calls: list[dict] = []

    class FakeCR:
        def chat(self, messages, model="deepseek-v4-pro", temperature=None, timeout=300, reasoning_effort=None):
            calls.append({"model": model, "reasoning_effort": reasoning_effort, "temperature": temperature})
            return SimpleNamespace(
                content=json.dumps({"answers": [{"question_id": "QID9_1", "answer": reasoning_effort or "omitted"}]})
            )

    base = {
        "attempts": 1,
        "cards_dir": "cards",
        "datasets": ["twin2k_500"],
        "limit_subjects": 1,
        "model": "deepseek-v4-pro",
        "outcomes_dir": "outcomes",
        "output_dir": "out",
        "temperature": 0,
        "timeout": 30,
        "use_sample": True,
    }
    omitted = run_simulation(root, base, client=FakeCR())
    assert calls[-1]["reasoning_effort"] is None
    assert Path(omitted["responses"][0]) == root / "out" / "deepseek-v4-pro" / "twin2k_500" / "responses.jsonl"
    manifest = json.loads((root / "out" / "deepseek-v4-pro" / "twin2k_500" / "manifest.json").read_text())
    assert manifest["reasoning_effort"] == "default-omitted"
    assert manifest["temperature"] == 0
    calls.clear()
    again = run_simulation(root, base, client=FakeCR())
    assert calls == []
    assert again["responses"] == omitted["responses"]

    none_arm = run_simulation(root, {**base, "reasoning_effort": "none"}, client=FakeCR())
    low_arm = run_simulation(root, {**base, "reasoning_effort": "low"}, client=FakeCR())
    assert [call["reasoning_effort"] for call in calls] == ["none", "low"]
    assert "deepseek-v4-pro__reasoning-none" in str(none_arm["responses"][0])
    assert "deepseek-v4-pro__reasoning-low" in str(low_arm["responses"][0])
    legacy = root / "out" / "deepseek-v4-pro" / "twin2k_500" / "responses.jsonl"
    none_text = Path(none_arm["responses"][0]).read_text(encoding="utf-8")
    low_text = Path(low_arm["responses"][0]).read_text(encoding="utf-8")
    assert legacy.read_text(encoding="utf-8") != none_text
    assert none_text != low_text
    calls.clear()
    run_simulation(root, {**base, "reasoning_effort": "none"}, client=FakeCR())
    assert calls == []
    with pytest.raises(ValueError, match="reasoning_effort"):
        run_simulation(root, {**base, "reasoning_effort": "not a slug"}, client=FakeCR())


def test_single_question_requests_do_not_reuse_batched_directories(tmp_path: Path) -> None:
    root = tmp_path
    _write_inputs(root)
    outcome_path = root / "outcomes" / "twin2k_500" / "outcomes.jsonl"
    outcome = json.loads(outcome_path.read_text(encoding="utf-8"))
    outcome["items"].append(
        {
            "answer": "SECRET_SECOND",
            "question_id": "QID9_2",
            "question_text": (
                "Please consider the following product category: Snacks. "
                "Suppose you are in a grocery store, and you see the following product in that category: "
                "Oats. The product is priced at: $0.00. "
                "Would you or would you not purchase this product?"
            ),
        }
    )
    outcome_path.write_text(json.dumps(outcome) + "\n", encoding="utf-8")
    calls: list[str] = []

    class FakeCR:
        def chat(self, messages, model="deepseek-v4-pro", temperature=None, timeout=300, reasoning_effort=None):
            user = messages[1]["content"]
            calls.append(user)
            question_id = "QID9_2" if "QID9_2" in user else "QID9_1"
            return SimpleNamespace(
                content=json.dumps({"answers": [{"question_id": question_id, "answer": "Yes"}]}),
                reasoning_content="thought" if reasoning_effort == "none" else "",
            )

    config = {
        "attempts": 1,
        "cards_dir": "cards",
        "datasets": ["twin2k_500"],
        "limit_subjects": 1,
        "model": "gemini-3.8-flash",
        "outcomes_dir": "outcomes",
        "output_dir": "out",
        "questions_per_request": 1,
        "reasoning_effort": "none",
        "temperature": 0,
        "timeout": 30,
        "use_sample": True,
    }
    summary = run_simulation(root, config, client=FakeCR())
    assert len(calls) == 2
    assert "QID9_1" in calls[0] and "QID9_2" not in calls[0]
    assert "QID9_2" in calls[1] and "QID9_1" not in calls[1]
    assert "Sex: What is the sex" in calls[0]
    target = Path(summary["responses"][0])
    assert target == root / "out" / "gemini-3.8-flash__reasoning-none__single-q" / "twin2k_500" / "responses.jsonl"
    assert not (root / "out" / "gemini-3.8-flash").exists()
    assert not (root / "out" / "gemini-3.8-flash__reasoning-none").exists()
    requests = [
        json.loads(line)
        for line in (target.parent / "requests.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert [row["question_id"] for row in requests] == ["QID9_1", "QID9_2"]
    assert requests[1]["price_usd"] == "0.00"
    assert requests[1]["product"] == "Oats"
    assert requests[1]["purchase_code"] == 1
    assert requests[1]["reasoning_content"] == "thought"
    assert requests[1]["mapped_option"] == "Yes, I would purchase the product"
    calls.clear()
    run_simulation(root, config, client=FakeCR())
    assert calls == []


def test_unknown_model_is_rejected_before_a_call(tmp_path: Path):
    with pytest.raises(ValueError, match="TEXT_MODELS"):
        run_simulation(
            tmp_path,
            {
                "cards_dir": "cards",
                "datasets": ["twin2k_500"],
                "model": "not-a-cr-model",
                "outcomes_dir": "outcomes",
                "output_dir": "out",
            },
            client=object(),
        )


def _write_inputs(root: Path) -> None:
    card = {
        "basic_info": [
            {
                "evidence": {"qid": "QID12", "source_column": "QID12"},
                "qid": "QID12",
                "source_column": "QID12",
                "source_options": ["ONLY_IN_AUDIT"],
                "source_question_text": "What is the sex that you were assigned at birth?",
                "value": "Female",
            }
        ],
        "subject_id": "7",
        "text": "Sex: What is the sex that you were assigned at birth?: Female\n",
    }
    cards = root / "cards" / "twin2k_500"
    cards.mkdir(parents=True)
    (cards / "cards.jsonl").write_text(json.dumps(card) + "\n", encoding="utf-8")
    sample = {"subject_ids": ["7"]}
    (cards / "sample.json").write_text(json.dumps(sample), encoding="utf-8")
    outcome = {
        "dataset": "twin2k_500",
        "items": [
            {
                "answer": "SECRET_HUMAN_BID",
                "question_id": "QID9_1",
                "question_text": "Would you buy oat milk at $3.40?",
            }
        ],
        "subject_id": "7",
    }
    outcomes = root / "outcomes" / "twin2k_500"
    outcomes.mkdir(parents=True)
    (outcomes / "outcomes.jsonl").write_text(json.dumps(outcome) + "\n", encoding="utf-8")


def test_p0_oos100_arm_is_accepted_and_isolated_from_p0():
    from popbench.simulate.run import _explicit_arm

    assert _explicit_arm("dual-path-table-P0", None, False) == "dual-path-table-P0"
    assert _explicit_arm("dual-path-table-P0-oos100", None, False) == "dual-path-table-P0-oos100"
    assert _explicit_arm("dual-path-table-P0-oos1865", None, False) == "dual-path-table-P0-oos1865"


def test_p0_oos1865_arm_is_accepted_and_isolated_from_p0_and_oos100():
    from popbench.simulate.run import _explicit_arm

    assert _explicit_arm("dual-path-table-P0", None, False) == "dual-path-table-P0"
    assert _explicit_arm("dual-path-table-P0-oos100", None, False) == "dual-path-table-P0-oos100"
    assert _explicit_arm("dual-path-table-P0-oos1865", None, False) == "dual-path-table-P0-oos1865"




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



def test_p0_in_sample_tail_arm_is_accepted_and_shares_p0_cache_storage():
    from popbench.simulate.run import _explicit_arm, _response_storage

    assert _explicit_arm("dual-path-table-P0-tail", None, False) == "dual-path-table-P0-tail"
    assert _response_storage({}, "gemini-3.8-flash__dual-path-P0") == "gemini-3.8-flash__dual-path-P0"
    assert (
        _response_storage(
            {"output_storage": "gemini-3.8-flash__dual-path-P0-tail"},
            "gemini-3.8-flash__dual-path-P0",
        )
        == "gemini-3.8-flash__dual-path-P0-tail"
    )


def test_p0_oos1965_front_and_tail_arms_are_accepted_and_share_cache_storage():
    from popbench.simulate.run import _explicit_arm, _response_storage

    assert _explicit_arm("dual-path-table-P0-oos1965", None, False) == "dual-path-table-P0-oos1965"
    assert _explicit_arm("dual-path-table-P0-oos1965-tail", None, False) == "dual-path-table-P0-oos1965-tail"
    assert _response_storage({}, "gemini-3.8-flash__dual-path-P0-oos1965") == "gemini-3.8-flash__dual-path-P0-oos1965"
    assert (
        _response_storage(
            {"output_storage": "gemini-3.8-flash__dual-path-P0-oos1965-tail"},
            "gemini-3.8-flash__dual-path-P0-oos1965",
        )
        == "gemini-3.8-flash__dual-path-P0-oos1965-tail"
    )

def test_sample_file_overrides_default_sample(tmp_path: Path):
    from popbench.simulate.run import _subject_order

    cards = {"1": {}, "2": {}, "3": {}}
    default = tmp_path / "sample.json"
    default.write_text(json.dumps({"subject_ids": ["1", "2"]}), encoding="utf-8")
    custom = tmp_path / "custom.json"
    custom.write_text(json.dumps({"subject_ids": ["3", "1"]}), encoding="utf-8")
    assert _subject_order(default, cards, use_sample=True) == ["1", "2"]
    assert _subject_order(custom, cards, use_sample=True) == ["3", "1"]
