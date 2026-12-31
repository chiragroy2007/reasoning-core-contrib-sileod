import json
import random
from fractions import Fraction

import pytest

from reasoning_core.template import Entry
from reasoning_core.tasks.generated.k3_algorithms_and_data_structures_r4.arithmetic_target_expression.arithmetic_target_expression import (
    ArithmeticTargetExpression,
    _parse_answer,
)


def test_difficulty_levels_are_non_decreasing():
    previous = None
    first = None
    for level in range(7):
        task = ArithmeticTargetExpression()
        task.config.set_level(level)
        current = (task.config.num_numbers, task.config.max_value, task.config.target_range)
        if previous is not None:
            assert all(c >= p for c, p in zip(current, previous))
        if first is None:
            first = current
        previous = current
    assert previous != first


@pytest.mark.parametrize("level", [0, 1, 2, 3, 4, 5, 6])
def test_generated_puzzles_are_solvable_and_round_trip(level):
    task = ArithmeticTargetExpression()
    task.config.set_level(level)
    answers = set()
    for _ in range(12):
        entry = task.generate_entry()
        metadata = json.loads(json.dumps(entry.metadata))
        assert task.render_prompt(metadata) == task.render_prompt(entry.metadata)
        numbers = metadata["numbers"]
        target = metadata["target"]
        expression = metadata["expression"]
        assert len(numbers) == task.config.num_numbers
        assert all(1 <= n <= task.config.max_value for n in numbers)
        assert 1 <= target <= task.config.target_range
        assert set(expression) <= set("0123456789+-*/() ")
        assert _parse_answer(expression, numbers) == Fraction(target)
        assert entry.answer == expression
        prompt = task.render_prompt(metadata)
        assert f"Numbers: {', '.join(str(n) for n in numbers)}" in prompt
        assert f"Target: {target}" in prompt
        assert "+ - * /" in prompt
        assert "exactly once" in prompt
        assert task.score_answer(entry.answer, entry) == 1
        assert task.score_answer("", entry) == 0
        assert task.score_answer("no solution", entry) == 0
        answers.add(entry.answer)
    assert len(answers) > 1


def test_accepts_any_expression_meeting_the_constraints():
    task = ArithmeticTargetExpression()
    entry = Entry(metadata={"numbers": [1, 2, 3, 4], "target": 24}, answer="(1 + 2 + 3) * 4")
    for good in [
        "(1 + 2 + 3) * 4",
        "(1 + 3) * (2 + 4)",
        "2 * 3 * 4 * 1",
        "4 / (1 / (2 * 3))",
    ]:
        assert task.score_answer(good, entry) == 1


def test_scorer_reads_only_numbers_and_target():
    task = ArithmeticTargetExpression()
    entry = Entry(metadata={"numbers": [1, 2, 3, 4], "target": 24}, answer="stored ground truth")
    assert task.score_answer("(1 + 2 + 3) * 4", entry) == 1
    assert task.score_answer("1 + 2 + 3 + 4", entry) == 0


def test_rejects_invalid_answers():
    task = ArithmeticTargetExpression()
    entry = Entry(metadata={"numbers": [1, 2, 3, 4], "target": 24}, answer="(1 + 2 + 3) * 4")
    for bad in [
        "",
        "   ",
        None,
        24,
        "1 + 2 + 3 + 4 + 4",
        "(1 + 2 + 3) * 5",
        "6 * 4",
        "24",
        "1 + 2 + 3",
        "1 + 2 + 3 + 4",
        "(1 - 2) * (3 + 4)",
        "2 ** 3 * 3",
        "-(1 + 2 + 3) * 4",
        "abs(4) * 6",
        "4 / (2 - 2) + 1 + 3",
        "1.5 * 4 * (2 + 3)",
        "no solution",
    ]:
        assert task.score_answer(bad, entry) == 0


def test_exact_rational_division():
    task = ArithmeticTargetExpression()
    entry = Entry(metadata={"numbers": [3, 3, 8, 8], "target": 24}, answer="8 / (3 - 8 / 3)")
    assert task.score_answer("8 / (3 - 8 / 3)", entry) == 1
    assert task.score_answer("(8 + 8) + (3 * 3)", entry) == 0


def test_parser_whitelist():
    assert _parse_answer("(1 + 2) * 3", [1, 2, 3]) == Fraction(9)
    assert _parse_answer("1 + 2", [1, 2, 3]) is None
    assert _parse_answer("1 + 2 + 3 + 3", [1, 2, 3]) is None
    assert _parse_answer("2 ** 3", [2, 3]) is None
    assert _parse_answer("x + 1", [1]) is None
    assert _parse_answer("1; 2", [1, 2]) is None
    assert _parse_answer(None, [1]) is None


def test_fixed_seed_reproduces_entries():
    state = random.getstate()
    try:
        random.seed(246813579)
        task = ArithmeticTargetExpression()
        first = task.generate_entry()
        random.seed(246813579)
        task = ArithmeticTargetExpression()
        second = task.generate_entry()
        assert first.metadata == second.metadata
        assert first.answer == second.answer
    finally:
        random.setstate(state)
