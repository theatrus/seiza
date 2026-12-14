import ast
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent.parent / "seiza_training"


def test_no_module_sets_a_constant_twice():
    # A second `NAME = ...` at a module's top level silently replaces the
    # first for every use, the first's included: the core relabel's
    # `CORE_REACH = 1.5` once shrank the made stars' stamps, whose
    # `CORE_REACH = 2.0` stood 190 lines above it.
    twice = []
    for path in sorted(PACKAGE.glob("*.py")):
        seen: dict[str, int] = {}
        for node in ast.parse(path.read_text()).body:
            targets = node.targets if isinstance(node, ast.Assign) else \
                [node.target] if isinstance(node, ast.AnnAssign) and node.value is not None else []
            for target in targets:
                if isinstance(target, ast.Name) and target.id.isupper():
                    if target.id in seen:
                        twice.append(f"{path.name}: {target.id} at lines {seen[target.id]} and {node.lineno}")
                    seen.setdefault(target.id, node.lineno)
    assert not twice, "\n".join(twice)
