"""Static, advisory quality measurements for generated Python tests."""

import ast
import io
import tokenize
from typing import Annotated, Literal

from pydantic import BaseModel, Field


class QualityIssue(BaseModel, frozen=True):
    code: str
    line: int
    detail: str


class TestQuality(BaseModel, frozen=True):
    assertions: int = 0
    distinct_checks: int = 0
    duplicate_assertions: int = 0
    repeated_calls: int = 0
    lexical_tokens: int = 0
    boilerplate_tokens: int = 0
    implementation_calls: int = 0
    distinct_literal_inputs: int = 0
    boundary_literal_inputs: int = 0
    implementation_dependent_assertions: int = 0
    constant_true_assertions: int = 0
    warnings: tuple[QualityIssue, ...] = ()


class PublicTestResult(BaseModel, frozen=True):
    status: Literal["passed", "rejected", "unavailable", "sandbox_error"]
    detail: str
    elapsed_ms: float = 0


JsonKind = Literal["null", "boolean", "integer", "number", "string", "array", "object"]
PublicPath = Annotated[tuple[Annotated[str, Field(max_length=48)] | int, ...], Field(max_length=6)]


class PublicExampleMismatch(BaseModel, frozen=True):
    example_number: Annotated[int, Field(ge=1, le=8)]
    path: PublicPath = ()
    difference: Literal["type", "length", "missing_key", "unexpected_key", "value"]
    expected_type: JsonKind
    observed_type: JsonKind
    expected_length: int | None = None
    observed_length: int | None = None
    observed_matches_public_input: PublicPath | None = None


class PublicExampleResult(PublicTestResult, frozen=True):
    cache_key: str | None = None
    reused: bool = False
    mismatch: PublicExampleMismatch | None = None


def _names(node: ast.AST) -> set[str]:
    return {part.id for part in ast.walk(node) if isinstance(part, ast.Name)}


def _tokens(code: str, imports: list[ast.Import | ast.ImportFrom]) -> tuple[int, int]:
    import_lines = {
        line
        for node in imports
        for line in range(node.lineno, (node.end_lineno or node.lineno) + 1)
    }
    ignored = {tokenize.NL, tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT, tokenize.ENDMARKER}
    try:
        tokens = [
            token
            for token in tokenize.generate_tokens(io.StringIO(code).readline)
            if token.type not in ignored
        ]
    except (tokenize.TokenError, IndentationError, SyntaxError):
        return 0, 0
    return len(tokens), sum(
        token.type == tokenize.COMMENT or token.start[0] in import_lines for token in tokens
    )


def analyze_test(code: str, entry: str = "check", parameter: str = "implementation") -> TestQuality:
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError, RecursionError):
        return TestQuality()
    nodes = list(ast.walk(tree))
    imports = [node for node in nodes if isinstance(node, (ast.Import, ast.ImportFrom))]
    tokens, boilerplate = _tokens(code, imports)
    functions = {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)}
    function = functions.get(entry)
    if function is None:
        return TestQuality(lexical_tokens=tokens, boilerplate_tokens=boilerplate)
    warnings: list[QualityIssue] = []

    def warn(kind: str, line: int, detail: str) -> None:
        if len(warnings) < 8:
            warnings.append(QualityIssue(code=kind, line=line, detail=detail))

    used = _names(function)
    reachable = {entry}
    pending = sorted((used & functions.keys()) - reachable)
    while pending:
        helper = pending.pop()
        if helper in reachable:
            continue
        reachable.add(helper)
        refs = _names(functions[helper])
        used.update(refs)
        pending.extend(sorted((refs & functions.keys()) - reachable))
    body = [node for name in sorted(reachable) for node in ast.walk(functions[name])]
    body.sort(key=lambda node: getattr(node, "lineno", 0))
    known = {parameter}
    for _ in range(8):
        previous = len(known)
        for node in body:
            if (
                isinstance(node, (ast.Assign, ast.AnnAssign))
                and node.value
                and _names(node.value) & known
            ):
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                known.update(target.id for target in targets if isinstance(target, ast.Name))
        if len(known) == previous:
            break
    assertions = [node for node in body if isinstance(node, ast.Assert)]
    entry_nodes = set(ast.walk(function))
    fingerprints: set[str] = set()
    duplicates = 0
    for assertion in assertions:
        value = assertion.test
        signature = ast.dump(value)
        if signature in fingerprints:
            duplicates += 1
            warn(
                "duplicate_assertion",
                assertion.lineno,
                "Replace the duplicate with a different behavior.",
            )
        fingerprints.add(signature)
        if isinstance(value, ast.Constant) and type(value.value) is bool:
            warn(
                "constant_assertion",
                assertion.lineno,
                "Assert an observed result instead of a constant.",
            )
        elif assertion in entry_nodes and not _names(value) & (known | (reachable - {entry})):
            warn(
                "no_visible_dependency",
                assertion.lineno,
                "Make the check visibly depend on the supplied callable.",
            )
    for node in functions.values():
        if node.name not in reachable and node.name not in used:
            warn(
                "unused_helper",
                node.lineno,
                "Remove the helper or call it from the test entry point.",
            )
    for node in imports:
        for alias in node.names:
            if (alias.asname or alias.name.split(".", 1)[0]) not in used and alias.name != "*":
                warn("unused_import", node.lineno, "Remove the import if the test does not use it.")
    terminated = False
    previous_check: tuple[str, object] | None = None
    for statement in function.body:
        if terminated and any(isinstance(node, ast.Assert) for node in ast.walk(statement)):
            warn(
                "unreachable_assertion",
                statement.lineno,
                "Move the check before the unconditional exit.",
            )
        if (
            isinstance(statement, ast.If)
            and isinstance(statement.test, ast.Constant)
            and not statement.test.value
            and any(
                isinstance(node, ast.Assert) for child in statement.body for node in ast.walk(child)
            )
        ):
            warn(
                "unreachable_assertion", statement.lineno, "Remove the branch that never executes."
            )
        terminated |= isinstance(statement, (ast.Return, ast.Raise))
        check = statement.test if isinstance(statement, ast.Assert) else None
        if (
            isinstance(check, ast.Compare)
            and isinstance(check.left, ast.Name)
            and len(check.ops) == 1
            and isinstance(check.ops[0], ast.Eq)
            and isinstance(check.comparators[0], ast.Constant)
        ):
            current = (check.left.id, check.comparators[0].value)
            if (
                previous_check is not None
                and current[0] == previous_check[0]
                and current[1] != previous_check[1]
            ):
                warn(
                    "contradictory_checks",
                    statement.lineno,
                    "Review consecutive equality checks on the same value.",
                )
            previous_check = current
        else:
            previous_check = None
    for node in body:
        if (
            isinstance(node, ast.While)
            and isinstance(node.test, ast.Constant)
            and node.test.value
            and not any(
                isinstance(child, (ast.Break, ast.Return, ast.Raise)) for child in ast.walk(node)
            )
        ):
            warn("unbounded_loop", node.lineno, "Use explicit finite test inputs.")
    if all(
        isinstance(node, ast.Pass)
        or isinstance(node, ast.Expr)
        and isinstance(node.value, ast.Constant)
        for node in function.body
    ):
        warn("empty_entry", function.lineno, "Exercise the supplied callable and check the result.")
    for node in tree.body:
        if isinstance(node, ast.If) and "__name__" in _names(node.test):
            warn("standalone_runner", node.lineno, "The verifier calls the entry point directly.")
    calls = [
        ast.dump(node)
        for node in body
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in known
    ]
    direct = [
        node
        for node in body
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == parameter
    ]
    inputs: set[str] = set()
    boundaries: set[str] = set()
    for call in direct:
        arguments = (*call.args, *(keyword.value for keyword in call.keywords))
        try:
            values = tuple(ast.literal_eval(arg) for arg in arguments)
        except (ValueError, SyntaxError, TypeError, RecursionError):
            continue
        key = ast.dump(call)
        inputs.add(key)
        if any(
            item is None
            or type(item) is int
            and item == 0
            or isinstance(item, (str, tuple, list, dict, set))
            and not item
            for item in values
        ):
            boundaries.add(key)
    repeated = len(calls) - len(set(calls))
    if repeated:
        warn(
            "repeated_call",
            function.lineno,
            "Use repeated calls only when state across calls is relevant.",
        )
    if boilerplate > 30 and boilerplate * 4 > tokens:
        warn(
            "boilerplate",
            function.lineno,
            "Keep only the code needed to exercise distinct behavior.",
        )
    return TestQuality(
        assertions=len(assertions),
        distinct_checks=len(fingerprints),
        duplicate_assertions=duplicates,
        repeated_calls=repeated,
        lexical_tokens=tokens,
        boilerplate_tokens=boilerplate,
        implementation_calls=len(direct),
        distinct_literal_inputs=len(inputs),
        boundary_literal_inputs=len(boundaries),
        implementation_dependent_assertions=sum(
            bool(_names(assertion.test) & known) for assertion in assertions
        ),
        constant_true_assertions=sum(
            isinstance(assertion.test, ast.Constant) and assertion.test.value is True
            for assertion in assertions
        ),
        warnings=tuple(warnings),
    )
