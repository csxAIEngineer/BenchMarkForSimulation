"""M0 dual-path need/price thinking for Twin2K pricing questions."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Mapping, Sequence

from popbench.evaluate.options import NO_OPTION, YES_OPTION, match_option
from popbench.evaluate.stimulus import parse_stimulus
from popbench.simulate.need_inject import buy_code, parse_two_option

SKILL_VERSION = "M0"

SKILL_M0 = """你在填写一份市场调查，不是在做消费决策咨询。你就是下面描述的这个人。
回答要快，可以不一致，可以凭感觉；不要写长推理。

请对每一道题分两路判断，再给最终答案，严格按格式输出：

[需求] 只看商品本身：如果这个东西免费送你，你会不会要？
      输出 0-4 的强度档，并给一句不超过 15 字的理由。
      0=完全不要，1=不太想要，2=一般，3=比较想要，4=非常想要。
      禁止参考价格、收入、预算、性价比。
[价格] 只看这个价格相对于这件商品的值不值：
      输出 0-4 的强度档，并给一句不超过 15 字的理由。
      0=完全不值，1=不太值，2=一般，3=比较值，4=非常值。
      禁止参考这个人的年龄、职业、收入、家庭、宗教等个人信息。
      如果本题是免费（价格为 $0.00），这一路写「跳过」，不要给强度档。
[答案] 只输出选项原文（买 / 不买），不要解释。"""

DUAL_PATH_SYSTEM = (
    "You answer as the person in the persona card. The card is copied from a survey. "
    "Do not add a life history. Reply with one JSON object and no other text:\n"
    '{"answers":[{"question_id":"...","answer":"..."}]}\n'
    "Copy each question_id exactly. Put only the three-line block in answer, in this form:\n"
    "[需求] <0-4>. <reason of at most 15 characters>\n"
    "[价格] <0-4>. <reason of at most 15 characters>  OR  [价格] 跳过  when the item is free ($0.00)\n"
    "[答案] 买  or  不买  (Yes / No purchase wording is also accepted)\n"
    "Do not explain outside that block. Do not compute any formula, coefficient, or probability."
)

SKILL_VERSION_T0 = "T0"

SKILL_T0 = """你在填写一份市场调查，不是在做消费决策咨询。你就是下面描述的这个人。
回答要快，可以不一致，可以凭感觉；不要写长推理。

请对每一道题分两路判断，再给最终答案，严格按格式输出：

[需求] 只看商品本身：如果这个东西免费送你，你会不会要？
      输出 0-4 的强度档，并给一句不超过 15 字的理由。
      0=完全不要，1=不太想要，2=一般，3=比较想要，4=非常想要。
      禁止参考价格、收入、预算、性价比。
[价格] 只看这个价格相对于这件商品的值不值：
      输出 0-4 的强度档，并给一句不超过 15 字的理由。
      0=完全不值，1=不太值，2=一般，3=比较值，4=非常值。
      禁止参考这个人的年龄、职业、收入、家庭、宗教等个人信息。
      如果本题是免费（价格为 $0.00），这一路写「跳过」，不要给强度档。
[答案] 只输出选项原文（买 / 不买），不要解释。

== 25 种组合 → 唯一答案 ==

先定出本题的 (需求 N, 价格 P)，再按下表取 [答案]。
下表每一格只有一个结果。[答案] 必须等于该格的值：不得凭感觉改，
不得加「刚需例外」，不得因为便宜或喜欢就翻盘。
两路的短理由只解释「为什么给这个强度档」，不改变该格结果。

          P=0    P=1    P=2    P=3    P=4
N=0      不买   不买   不买   不买   不买
N=1      不买   不买   不买   不买   不买
N=2      不买   不买   不买    买     买
N=3      不买   不买    买     买     买
N=4      不买    买     买     买     买

等价记法（不必计算，只作核对）：
  N=0 或 N=1 → 一律不买，价格再划算也不构成「需要」；
  N=2 → 需 P≥3；
  N=3 → 需 P≥2；
  N=4 → 需 P≥1；P=0 时「完全不值」是一票否决。

== 免费档（[价格] 跳过）==

免费只去掉价格阻力，不去掉「不需要」，白送也不要是正常回答。
按 N 单独定，同样不得翻转：
  N=0 / 1 / 2 → 不买
  N=3 / 4     → 买
"""

SKILL_VERSION_T1 = "T1"

SKILL_T1 = """你在填写一份市场调查，不是在做消费决策咨询。你就是下面描述的这个人。
回答要快，可以不一致，可以凭感觉；不要写长推理。

请对每一道题分两路判断，再给最终答案，严格按格式输出：

[需求] 只看商品本身：如果这个东西免费送你，你会不会要？
      输出 0-4 的强度档，并给一句不超过 15 字的理由。
      0=完全不要，1=不太想要，2=一般，3=比较想要，4=非常想要。
      禁止参考价格、收入、预算、性价比。
[价格] 只看这个价格相对于这件商品的值不值：
      输出 0-4 的强度档，并给一句不超过 15 字的理由。
      0=完全不值，1=不太值，2=一般，3=比较值，4=非常值。
      禁止参考这个人的年龄、职业、收入、家庭、宗教等个人信息。
      如果本题是免费（价格为 $0.00），这一路写「跳过」，不要给强度档。
[答案] 只输出选项原文（买 / 不买），不要解释。

== 25 种组合 → 唯一答案 ==

先定出本题的 (需求 N, 价格 P)，再按下表取 [答案]。
下表每一格只有一个结果。[答案] 必须等于该格的值：不得凭感觉改，
不得加「刚需例外」，不得因为便宜或喜欢就翻盘。
两路的短理由只解释「为什么给这个强度档」，不改变该格结果。

          P=0    P=1    P=2    P=3    P=4
N=0      不买   不买   不买   不买   不买
N=1      不买   不买   不买   不买   不买
N=2      不买   不买   不买    买     买
N=3      不买   不买   不买    买     买
N=4      不买    买     买     买     买

等价记法（不必计算，只作核对）：
  N=0 或 N=1 → 一律不买，价格再划算也不构成「需要」；
  N=2 → 需 P≥3；
  N=3 → 需 P≥3；
  N=4 → 需 P≥1；P=0 时「完全不值」是一票否决。

== 免费档（[价格] 跳过）==

免费只去掉价格阻力，不去掉「不需要」，白送也不要是正常回答。
按 N 单独定，同样不得翻转：
  N=0 / 1 / 2 → 不买
  N=3 / 4     → 买
"""

SKILL_VERSION_T2 = "T2"

SKILL_T2 = """你在填写一份市场调查，不是在做消费决策咨询。你就是下面描述的这个人。
回答要快，可以不一致，可以凭感觉；不要写长推理。

请对每一道题分两路判断，再给最终答案，严格按格式输出：

[需求] 只看商品本身：如果这个东西免费送你，你会不会要？
      输出 0-4 的强度档，并给一句不超过 15 字的理由。
      0=完全不要，1=不太想要，2=一般，3=比较想要，4=非常想要。
      禁止参考价格、收入、预算、性价比。
[价格] 只看这个价格相对于这件商品的值不值：
      输出 0-4 的强度档，并给一句不超过 15 字的理由。
      0=完全不值，1=不太值，2=一般，3=比较值，4=非常值。
      禁止参考这个人的年龄、职业、收入、家庭、宗教等个人信息。
      如果本题是免费（价格为 $0.00），这一路写「跳过」，不要给强度档。
[答案] 只输出选项原文（买 / 不买），不要解释。

== 25 种组合 → 唯一答案 ==

先定出本题的 (需求 N, 价格 P)，再按下表取 [答案]。
下表每一格只有一个结果。[答案] 必须等于该格的值：不得凭感觉改，
不得加「刚需例外」，不得因为便宜或喜欢就翻盘。
两路的短理由只解释「为什么给这个强度档」，不改变该格结果。

          P=0    P=1    P=2    P=3    P=4
N=0      不买   不买   不买   不买   不买
N=1      不买   不买   不买   不买   不买
N=2      不买   不买   不买   不买    买
N=3      不买   不买   不买    买     买
N=4      不买    买     买     买     买

等价记法（不必计算，只作核对）：
  N=0 或 N=1 → 一律不买，价格再划算也不构成「需要」；
  N=2 → 需 P≥4；
  N=3 → 需 P≥3；
  N=4 → 需 P≥1；P=0 时「完全不值」是一票否决。

== 免费档（[价格] 跳过）==

免费只去掉价格阻力，不去掉「不需要」，白送也不要是正常回答。
按 N 单独定，同样不得翻转：
  N=0 / 1 / 2 → 不买
  N=3 / 4     → 买
"""

SKILL_VERSION_P0 = "P0"

SKILL_P0 = """你在填写一份市场调查，不是在做消费决策咨询。你就是下面描述的这个人。
回答要快，可以不一致，可以凭感觉；不要写长推理。

请对每一道题分两路判断，再给最终答案，严格按格式输出：

[需求] 结合 persona 内容估算消费习惯：如果这个商品免费送你，你会不会要？
      输出 0-4 的强度档，并给一句不超过 15 字的理由。
      0=完全不要，1=不太想要，2=一般，3=比较想要，4=非常想要。
      可以参考 persona；禁止参考本题价格、性价比。
[价格] 只看这个价格相对于这件商品的值不值：
      输出 0-4 的强度档，并给一句不超过 15 字的理由。
      0=完全不值，1=不太值，2=一般，3=比较值，4=非常值。
      禁止参考这个人的年龄、职业、收入、家庭、宗教等个人信息。
      如果本题是免费（价格为 $0.00），这一路写「跳过」，不要给强度档。
[答案] 只输出选项原文（买 / 不买），不要解释。

== 25 种组合 → 购买概率（0-100）==

先定出本题的 (需求 N, 价格 P)，再按下表取购买概率 π。
π=100 表示肯定买，π=0 表示肯定不买。下表每一格只有一个 π。
本题在题干后会给出随机数 U（0-99）。[答案] 必须按「U < π 则买，否则不买」选择：
不得改用 50 为分界一刀切，不得凭感觉改，不得加「刚需例外」，
不得因为便宜或喜欢就翻盘。两路的短理由只解释「为什么给这个强度档」，
不改变该格的 π，也不直接决定买或不买。

          P=0    P=1    P=2    P=3    P=4
N=0        17     22     18     35     25
N=1         6     10     20     25     42
N=2        13     16     22     35     55
N=3        15     21     26     44     64
N=4        29     46     38     59     82

== 免费档（[价格] 跳过）==

免费只去掉价格阻力，不去掉「不需要」。按 N 查下面的 π，同样用本题的 U 比较：若 U < π 则买，否则不买。
  N=0 → 70
  N=1 → 52
  N=2 → 75
  N=3 → 81
  N=4 → 95"""

import hashlib

PROB_DRAW_SEED = 42

TABLE_PROB_PAID = {
    (0, 0): 17, (0, 1): 22, (0, 2): 18, (0, 3): 35, (0, 4): 25,
    (1, 0): 6,  (1, 1): 10, (1, 2): 20, (1, 3): 25, (1, 4): 42,
    (2, 0): 13, (2, 1): 16, (2, 2): 22, (2, 3): 35, (2, 4): 55,
    (3, 0): 15, (3, 1): 21, (3, 2): 26, (3, 3): 44, (3, 4): 64,
    (4, 0): 29, (4, 1): 46, (4, 2): 38, (4, 3): 59, (4, 4): 82,
}

TABLE_PROB_FREE = {0: 70, 1: 52, 2: 75, 3: 81, 4: 95}

DUAL_PATH_PROB_SYSTEM = (
    "You answer as the person in the persona card. The card is copied from a survey. "
    "Do not add a life history. Reply with one JSON object and no other text:\n"
    '{"answers":[{"question_id":"...","answer":"..."}]}\n'
    "Copy each question_id exactly. Put only the three-line block in answer, in this form:\n"
    "[需求] <0-4>. <reason of at most 15 characters>\n"
    "[价格] <0-4>. <reason of at most 15 characters>  OR  [价格] 跳过  when the item is free ($0.00)\n"
    "[答案] 买  or  不买  (Yes / No purchase wording is also accepted)\n"
    "The [答案] must follow the probability table in the skill and the U value on that question: "
    "buy if U < π, otherwise do not buy. Do not use a 50 cutoff. "
    "Do not explain outside that block. Do not compute regression coefficients or refit the table."
)


def probability_draw(subject_id: str, question_id: str, *, seed: int = PROB_DRAW_SEED) -> int:
    """Reproducible U in 0..99 for one person and question."""
    digest = hashlib.sha256(f"P0|{subject_id}|{question_id}|{seed}".encode()).digest()
    return int.from_bytes(digest[:4], "big") % 100


def table_probability(
    need_intensity: int | None,
    price_intensity: int | None,
    *,
    price_skipped: bool,
) -> int | None:
    """Return the skill's purchase probability π in 0-100. Missing inputs stay None."""
    if need_intensity not in {0, 1, 2, 3, 4}:
        return None
    if price_skipped:
        return TABLE_PROB_FREE[need_intensity]
    if price_intensity not in {0, 1, 2, 3, 4}:
        return None
    return TABLE_PROB_PAID[(need_intensity, price_intensity)]


def table_prob_choice(
    need_intensity: int | None,
    price_intensity: int | None,
    *,
    price_skipped: bool,
    draw_u: int | None,
) -> str | None:
    """Return A (buy) or B (not buy) by the rule U < π."""
    if draw_u is None or not (0 <= int(draw_u) <= 99):
        return None
    pi = table_probability(need_intensity, price_intensity, price_skipped=price_skipped)
    if pi is None:
        return None
    return "A" if int(draw_u) < pi else "B"


def prompt_with_probability_draw(stem: str, subject_id: str, question_id: str) -> str:
    u = probability_draw(subject_id, question_id)
    return f"{stem.rstrip()}\n随机数 U={u}"

DUAL_PATH_TABLE_SYSTEM = (
    "You answer as the person in the persona card. The card is copied from a survey. "
    "Do not add a life history. Reply with one JSON object and no other text:\n"
    '{"answers":[{"question_id":"...","answer":"..."}]}\n'
    "Copy each question_id exactly. Put only the three-line block in answer, in this form:\n"
    "[需求] <0-4>. <reason of at most 15 characters>\n"
    "[价格] <0-4>. <reason of at most 15 characters>  OR  [价格] 跳过  when the item is free ($0.00)\n"
    "[答案] 买  or  不买  (Yes / No purchase wording is also accepted)\n"
    "The [答案] must match the lookup table in the skill. "
    "Do not explain outside that block. Do not compute probabilities or regression coefficients."
)


def table_expected_choice(
    need_intensity: int | None,
    price_intensity: int | None,
    *,
    price_skipped: bool,
    skill_version: str = SKILL_VERSION_T0,
) -> str | None:
    """Return A (buy) or B (not buy) from the T0, T1, or T2 table. Missing inputs stay None."""
    if need_intensity is None:
        return None
    if price_skipped:
        if need_intensity in {3, 4}:
            return "A"
        if need_intensity in {0, 1, 2}:
            return "B"
        return None
    if price_intensity is None:
        return None
    if need_intensity in {0, 1}:
        return "B"
    if need_intensity == 2:
        threshold = 4 if skill_version == SKILL_VERSION_T2 else 3
        return "A" if price_intensity >= threshold else "B"
    if need_intensity == 3:
        threshold = 3 if skill_version in {SKILL_VERSION_T1, SKILL_VERSION_T2} else 2
        return "A" if price_intensity >= threshold else "B"
    if need_intensity == 4:
        return "A" if price_intensity >= 1 else "B"
    return None


_QID_LABEL = re.compile(r"(QID9_\d+)\s*[:：]?")
_NEED = re.compile(r"\[需求\]\s*([0-4])(?:\s*[。.\u3001,，:：-]?\s*(.*))?", re.S)
_PRICE = re.compile(r"\[价格\]\s*(跳过|跳過|[0-4])(?:\s*[。.\u3001,，:：-]?\s*(.*))?", re.S)
_ANSWER = re.compile(r"\[答案\]\s*(.+)", re.S)
_BUY_NO = re.compile(r"(不买|不會買|不会买|不購買|不购买)")
_BUY_YES = re.compile(r"(买|買|購買|购买)")



def parse_labeled_blocks(raw: str, question_ids: Sequence[str]) -> dict[str, str]:
    """Split a non-JSON packed reply into per-question blocks labeled by QID."""
    found: dict[str, str] = {}
    matches = list(_QID_LABEL.finditer(raw or ""))
    for index, match in enumerate(matches):
        end = matches[index + 1].start() if index + 1 < len(matches) else len(raw)
        found[match.group(1)] = raw[match.end():end].strip()
    return {qid: found[qid] for qid in question_ids if qid in found and found[qid]}


def parse_dual_path(text: str | None) -> dict[str, object]:
    """Parse one item's three-line block. Missing fields stay None."""
    raw = "" if text is None else str(text).strip()
    result: dict[str, object] = {
        "need_intensity": None,
        "need_reason": None,
        "price_intensity": None,
        "price_reason": None,
        "price_skipped": False,
        "parsed_choice": None,
        "unmapped_reason": None,
    }
    if not raw:
        result["unmapped_reason"] = "empty dual-path answer"
        return result

    need = _NEED.search(raw)
    price = _PRICE.search(raw)
    answer = _ANSWER.search(raw)
    if need:
        result["need_intensity"] = int(need.group(1))
        reason = (need.group(2) or "").strip().splitlines()[0].strip()
        result["need_reason"] = reason or None
    if price:
        token = price.group(1)
        if token in {"跳过", "跳過"}:
            result["price_skipped"] = True
        else:
            result["price_intensity"] = int(token)
            reason = (price.group(2) or "").strip().splitlines()[0].strip()
            if reason and reason not in {"跳过", "跳過"}:
                result["price_reason"] = reason
    answer_text = (answer.group(1).strip().splitlines()[0].strip() if answer else raw)
    parsed = _parse_buy(answer_text)
    if parsed is None and answer:
        parsed = _parse_buy(answer.group(1))
    result["parsed_choice"] = parsed

    missing: list[str] = []
    if result["need_intensity"] is None:
        missing.append("need")
    if not result["price_skipped"] and result["price_intensity"] is None:
        missing.append("price")
    if parsed is None:
        missing.append("answer")
    if missing:
        result["unmapped_reason"] = "unmapped dual-path fields: " + ",".join(missing)
    return result


def _parse_buy(text: str) -> str | None:
    stripped = text.strip()
    if not stripped:
        return None
    # Check the Chinese negatives first so 不买 is not read as 买.
    if _BUY_NO.search(stripped):
        return "B"
    mapped = parse_two_option(stripped)
    if mapped is not None:
        return mapped
    matched = match_option(stripped, [YES_OPTION, NO_OPTION])
    if matched == YES_OPTION:
        return "A"
    if matched == NO_OPTION:
        return "B"
    # A lone 买 after 不买 was already excluded.
    if _BUY_YES.search(stripped):
        return "A"
    return None


def annotate_dual_path(
    rows: Sequence[Mapping[str, object]],
    items_by_question: Mapping[str, Mapping[str, object]],
    triplets: Mapping[tuple[str, str], Mapping[str, object]],
    *,
    full_raw: str,
    skill_version: str = SKILL_VERSION,
) -> list[dict[str, object]]:
    """Attach locked triplets and parsed dual-path fields. Unmapped rows stay."""
    annotated: list[dict[str, object]] = []
    for row in rows:
        question_id = str(row["question_id"])
        subject_id = str(row["subject_id"])
        locked = triplets.get((subject_id, question_id))
        if locked is None:
            raise ValueError(f"{subject_id} {question_id} is not in the locked triplets")
        item = items_by_question[question_id]
        stimulus = parse_stimulus(str(item.get("question_text") or ""))
        if stimulus is None:
            raise ValueError(f"{question_id} is not a locked pricing stimulus")
        product_id = str(locked["product_id"])
        price = str(locked["price"])
        if str(stimulus["product"]) != product_id or f"{stimulus['price_usd']:.2f}" != price:
            raise ValueError(f"{subject_id} {question_id} does not match the locked triplet")
        answer_text = "" if row.get("answer") is None else str(row.get("answer"))
        parse_error = row.get("parse_error")
        if parse_error:
            parsed = {
                "need_intensity": None,
                "need_reason": None,
                "price_intensity": None,
                "price_reason": None,
                "price_skipped": False,
                "parsed_choice": None,
                "unmapped_reason": str(parse_error),
            }
            raw_text = answer_text or full_raw
        else:
            parsed = parse_dual_path(answer_text)
            raw_text = answer_text
        tier = int(locked["tier"])
        if tier == 0 and not parsed["price_skipped"] and parsed["price_intensity"] is not None:
            extra = "free-tier price path was not skipped"
            parsed["unmapped_reason"] = (
                extra if not parsed["unmapped_reason"] else f"{parsed['unmapped_reason']}; {extra}"
            )
        if tier != 0 and parsed["price_skipped"]:
            extra = "non-free price path was skipped"
            parsed["unmapped_reason"] = (
                extra if not parsed["unmapped_reason"] else f"{parsed['unmapped_reason']}; {extra}"
            )
        annotated.append(
            {
                "answer": answer_text,
                "buy": buy_code(parsed["parsed_choice"] if isinstance(parsed["parsed_choice"], str) else None),
                "dataset": row["dataset"],
                "model": row["model"],
                "need_intensity": parsed["need_intensity"],
                "need_reason": parsed["need_reason"],
                "parse_error": parse_error,
                "parsed_choice": parsed["parsed_choice"],
                "pid": subject_id,
                "price": price,
                "price_intensity": parsed["price_intensity"],
                "price_reason": parsed["price_reason"],
                "price_skipped": parsed["price_skipped"],
                "product_id": product_id,
                "question_id": question_id,
                "raw_text": raw_text,
                "skill_version": skill_version,
                "subject_id": subject_id,
                "tier": tier,
                "unmapped_reason": parsed["unmapped_reason"],
            }
        )
        if skill_version in {SKILL_VERSION_T0, SKILL_VERSION_T1, SKILL_VERSION_T2}:
            expected = table_expected_choice(
                parsed["need_intensity"] if isinstance(parsed["need_intensity"], int) else None,
                parsed["price_intensity"] if isinstance(parsed["price_intensity"], int) else None,
                price_skipped=bool(parsed["price_skipped"]),
                skill_version=skill_version,
            )
            annotated[-1]["table_choice"] = expected
            parsed_choice = parsed["parsed_choice"] if isinstance(parsed["parsed_choice"], str) else None
            annotated[-1]["table_agree"] = (
                None if expected is None or parsed_choice is None else parsed_choice == expected
            )
        if skill_version == SKILL_VERSION_P0:
            need = parsed["need_intensity"] if isinstance(parsed["need_intensity"], int) else None
            price = parsed["price_intensity"] if isinstance(parsed["price_intensity"], int) else None
            draw_u = probability_draw(subject_id, question_id)
            pi = table_probability(need, price, price_skipped=bool(parsed["price_skipped"]))
            expected = table_prob_choice(
                need,
                price,
                price_skipped=bool(parsed["price_skipped"]),
                draw_u=draw_u,
            )
            annotated[-1]["draw_u"] = draw_u
            annotated[-1]["table_prob"] = pi
            annotated[-1]["table_choice"] = expected
            parsed_choice = parsed["parsed_choice"] if isinstance(parsed["parsed_choice"], str) else None
            annotated[-1]["table_agree"] = (
                None if expected is None or parsed_choice is None else parsed_choice == expected
            )
    return annotated
