"""P0 probability table and draw helpers. Imported by apply script and tests."""
from __future__ import annotations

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
