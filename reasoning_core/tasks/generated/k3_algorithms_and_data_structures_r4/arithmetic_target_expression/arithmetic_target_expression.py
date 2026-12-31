import ast
import random
from dataclasses import dataclass
from fractions import Fraction

from reasoning_core.template import Config, Entry, Task


@dataclass
class ArithmeticTargetConfig(Config):
    num_numbers: int = 3
    max_value: int = 6
    target_range: int = 25

    def apply_difficulty(self, level):
        self.num_numbers = min(5, 3 + int(level) // 2)
        self.max_value = min(13, 6 + int(level))
        self.target_range = min(150, 25 + 25 * int(level))


def _eval_node(node, remaining):
    if isinstance(node, ast.Constant):
        if type(node.value) is not int or node.value not in remaining:
            return None
        remaining.remove(node.value)
        return Fraction(node.value)
    if not isinstance(node, ast.BinOp) or not isinstance(
        node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div)
    ):
        return None
    left = _eval_node(node.left, remaining)
    if left is None:
        return None
    right = _eval_node(node.right, remaining)
    if right is None:
        return None
    if isinstance(node.op, ast.Add):
        return left + right
    if isinstance(node.op, ast.Sub):
        return left - right
    if isinstance(node.op, ast.Mult):
        return left * right
    if right == 0:
        return None
    return left / right


def _parse_answer(text, numbers):
    """Whitelisted AST walk: only integer literals taken from `numbers`,
    combined with the binary operators + - * /, are accepted. Returns the
    exact Fraction value, or None unless the text is a legal expression
    that uses each given number exactly its provided multiplicity."""
    if not isinstance(text, str):
        return None
    try:
        tree = ast.parse(text, mode="eval")
    except (SyntaxError, ValueError, RecursionError):
        return None
    remaining = list(numbers)
    value = _eval_node(tree.body, remaining)
    if value is None or remaining:
        return None
    return value


def _random_expression(numbers):
    """Build a random binary expression tree that uses every number exactly
    once; return (value, expression) with the value computed in exact
    rational arithmetic."""
    items = [(Fraction(n), str(n)) for n in numbers]
    while len(items) > 1:
        i, j = random.sample(range(len(items)), 2)
        a, ea = items[i]
        b, eb = items[j]
        op = random.choice("+-*/")
        if op == "/" and b == 0:
            op = random.choice("+-*")
        if op == "+":
            value = a + b
        elif op == "-":
            value = a - b
        elif op == "*":
            value = a * b
        else:
            value = a / b
        items[i] = (value, f"({ea} {op} {eb})")
        del items[j]
    return items[0]


class ArithmeticTargetExpression(Task):
    summary = (
        "Given a list of numbers and a target value, construct an arithmetic "
        "expression that uses each given number exactly once, with only + - * / "
        "and parentheses, and evaluates exactly to the target."
    )
    design_choice = (
        "Instances are generated constructively: a random binary expression tree "
        "over the sampled numbers (evaluated in exact rational arithmetic, with "
        "division by zero resampled) fixes the target, so every puzzle is solvable "
        "by construction; the stored expression is re-verified with the same "
        "whitelisted AST parser that scores submissions, and the scorer itself "
        "reads only the numbers and the target."
    )
    config_cls = ArithmeticTargetConfig
    task_version = 1

    def generate_entry(self):
        for _ in range(1000):
            numbers = sorted(
                random.randint(1, self.config.max_value)
                for _ in range(self.config.num_numbers)
            )
            value, expression = _random_expression(numbers)
            if value.denominator != 1 or not 1 <= value <= self.config.target_range:
                continue
            if "*" not in expression and "/" not in expression:
                continue
            target = value.numerator
            assert _parse_answer(expression, numbers) == Fraction(target)
            return Entry(
                metadata={"numbers": numbers, "target": target, "expression": expression},
                answer=expression,
            )
        raise RuntimeError("could not generate a solvable arithmetic target expression")

    def render_prompt(self, metadata):
        numbers = ", ".join(str(n) for n in metadata["numbers"])
        return (
            "Construct an arithmetic expression that evaluates exactly to the target value.\n"
            f"Numbers: {numbers}\n"
            f"Target: {metadata['target']}\n"
            "Rules:\n"
            "- Use every given number exactly once and use no other numbers.\n"
            "- Combine numbers only with the binary operators + - * / and parentheses.\n"
            "- Division is exact rational division; the final value must equal the target exactly.\n"
            "Return only the expression. Format example: (1 + 2) * (3 + 4)."
        )

    def score_answer(self, answer, entry):
        if not isinstance(answer, str) or not answer.strip():
            return 0.0
        value = _parse_answer(answer, entry.metadata["numbers"])
        if value is None:
            return 0.0
        return float(value == Fraction(entry.metadata["target"]))
