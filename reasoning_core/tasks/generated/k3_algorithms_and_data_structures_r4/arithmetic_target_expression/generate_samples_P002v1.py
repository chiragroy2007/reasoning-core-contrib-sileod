import random
from pathlib import Path

from reasoning_core.tasks.generated.k3_algorithms_and_data_structures_r4.arithmetic_target_expression.arithmetic_target_expression import (
    ArithmeticTargetExpression,
)

SEED = 246813579
LEVELS = (0, 2, 5)
EXAMPLES_PER_LEVEL = 2


def main():
    random.seed(SEED)
    task = ArithmeticTargetExpression()
    lines = ["# Samples for arithmetic_target_expression", ""]
    for level in LEVELS:
        task.config.set_level(level)
        lines.append(f"## Level {level}")
        lines.append("")
        for index in range(EXAMPLES_PER_LEVEL):
            ex = task.generate_example()
            lines.append(f"### Example {index + 1}")
            lines.append("")
            lines.append("**Prompt:**")
            lines.append("")
            lines.append(task.render_prompt(ex.metadata))
            lines.append("")
            lines.append("**Answer:** " + ex.answer)
            lines.append("")
    out = Path(__file__).with_name("samples_P002v1.md")
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("wrote", out)


if __name__ == "__main__":
    main()
