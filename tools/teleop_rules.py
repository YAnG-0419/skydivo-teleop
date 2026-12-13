"""Repo-local plumb rules enforcing non-blocking control-loop guarantees for stator-teleop."""

from __future__ import annotations

import ast
from collections.abc import Iterator, Mapping, Sequence
from typing import Final

from plumb import Diagnostic, FactStore, Rule

DEFAULT_INCLUDE_GLOBS: Final[tuple[str, ...]] = (
    "src/stator_teleop/inputs/**/*.py",
    "src/stator_teleop/session/**/*.py",
)

DEFAULT_FIX_HINT: Final[str] = (
    "Move blocking device I/O or waits into BackgroundPoller "
    "(src/stator_teleop/inputs/background.py) started in start() and read "
    "poller.snapshot() inside poll()."
)

_CONTROL_LOOP_FUNCS: Final[frozenset[str]] = frozenset(
    {"poll", "step", "execute_control_tick"}
)

_SUBPROCESS_BLOCKING_CALLS: Final[frozenset[str]] = frozenset(
    {
        "subprocess.run",
        "subprocess.call",
        "subprocess.check_call",
        "subprocess.check_output",
    }
)

_BLOCKING_SERIAL_BUS_CALLS: Final[frozenset[str]] = frozenset(
    {
        "txRxPacket",
        "txPacket",
        "rxPacket",
        "read1ByteTxRx",
        "read2ByteTxRx",
        "read4ByteTxRx",
        "write1ByteTxRx",
        "write2ByteTxRx",
        "write4ByteTxRx",
        "read_until",
        "readline",
    }
)

_BLOCKING_RECV_CALLS: Final[frozenset[str]] = frozenset(
    {
        "recv_frame",
        "recv_raw",
        "recv_multipart",
        "recv_pyobj",
        "recv_json",
        "recv_string",
        "recv",
    }
)

_NONBLOCKING_FLAG_NAMES: Final[frozenset[str]] = frozenset(
    {
        "NOBLOCK",
        "DONTWAIT",
        "MSG_DONTWAIT",
        "ZMQ_DONTWAIT",
    }
)


def _collect_import_aliases(nodes: Sequence[ast.AST]) -> dict[str, str]:
    aliases: dict[str, str] = {}
    for stmt in nodes:
        if isinstance(stmt, ast.Import):
            for alias in stmt.names:
                local = alias.asname or alias.name.split(".")[0]
                aliases[local] = alias.name if alias.asname else local
        elif isinstance(stmt, ast.ImportFrom) and stmt.module:
            for alias in stmt.names:
                if alias.name == "*":
                    continue
                local = alias.asname or alias.name
                aliases[local] = f"{stmt.module}.{alias.name}"
    return aliases


def _extract_dotted_parts(expr: ast.expr) -> list[str] | None:
    parts: list[str] = []
    cur: ast.expr = expr
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    if isinstance(cur, ast.Name):
        parts.append(cur.id)
        parts.reverse()
        return parts
    return None


def _resolve_dotted(expr: ast.expr, aliases: Mapping[str, str]) -> str | None:
    parts = _extract_dotted_parts(expr)
    if not parts:
        return None
    root = aliases.get(parts[0], parts[0])
    if len(parts) == 1:
        return root
    return ".".join([root, *parts[1:]])


def _leaf_name(expr: ast.expr) -> str | None:
    if isinstance(expr, ast.Name):
        return expr.id
    if isinstance(expr, ast.Attribute):
        return expr.attr
    return None


def _is_zero_literal(expr: ast.expr) -> bool:
    return (
        isinstance(expr, ast.Constant)
        and not isinstance(expr.value, bool)
        and isinstance(expr.value, (int, float))
        and expr.value == 0
    )


def _is_str_or_bytes_literal(expr: ast.expr) -> bool:
    return isinstance(expr, ast.Constant) and isinstance(expr.value, (str, bytes))


def _keyword_value(call: ast.Call, name: str) -> ast.expr | None:
    for kw in call.keywords:
        if kw.arg == name:
            return kw.value
    return None


def _expr_has_nonblocking_flag(expr: ast.expr) -> bool:
    if isinstance(expr, ast.Name):
        return expr.id in _NONBLOCKING_FLAG_NAMES
    if isinstance(expr, ast.Attribute):
        return expr.attr in _NONBLOCKING_FLAG_NAMES
    if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.BitOr):
        return _expr_has_nonblocking_flag(expr.left) or _expr_has_nonblocking_flag(
            expr.right
        )
    return False


def _iter_body_calls(
    func_node: ast.FunctionDef | ast.AsyncFunctionDef,
) -> Iterator[ast.Call]:
    """Yield every ast.Call in func_node's body without descending into nested defs/classes."""
    stack: list[ast.AST] = list(reversed(func_node.body))
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        if isinstance(node, ast.Call):
            yield node
        children = list(ast.iter_child_nodes(node))
        if children:
            stack.extend(reversed(children))


def _iter_body_imports(
    func_node: ast.FunctionDef | ast.AsyncFunctionDef,
) -> list[ast.AST]:
    imports: list[ast.AST] = []
    stack: list[ast.AST] = list(reversed(func_node.body))
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            imports.append(node)
        children = list(ast.iter_child_nodes(node))
        if children:
            stack.extend(reversed(children))
    return imports


def _check_call(
    call: ast.Call,
    *,
    fn_name: str,
    aliases: Mapping[str, str],
) -> str | None:
    resolved = _resolve_dotted(call.func, aliases)
    leaf = _leaf_name(call.func)
    display = ast.unparse(call.func)

    # 1. time.sleep(...) / bare sleep(...) / *.sleep(...)
    if (
        resolved in {"time.sleep", "asyncio.sleep"}
        or (isinstance(call.func, ast.Name) and call.func.id == "sleep")
        or (isinstance(call.func, ast.Attribute) and call.func.attr == "sleep")
    ):
        return f"blocking sleep call '{display}()' inside {fn_name}()"

    # 2. subprocess blocking helpers
    if resolved in _SUBPROCESS_BLOCKING_CALLS:
        return f"blocking subprocess call '{display}()' inside {fn_name}()"

    # 3. Blocking stdin input()
    if resolved in {"input", "builtins.input"} and (
        isinstance(call.func, ast.Name)
        or (isinstance(call.func, ast.Attribute) and resolved == "builtins.input")
    ):
        return f"blocking stdin call '{display}()' inside {fn_name}()"

    # 4. Dynamixel / serial blocking I/O
    if leaf in _BLOCKING_SERIAL_BUS_CALLS:
        return f"blocking serial/bus I/O call '{display}()' inside {fn_name}()"

    # 5. select.select(...) without literal 0 / 0.0 timeout
    if resolved == "select.select":
        timeout_kw = _keyword_value(call, "timeout")
        if timeout_kw is not None:
            if not _is_zero_literal(timeout_kw):
                return (
                    f"blocking select.select() with non-zero timeout inside {fn_name}()"
                )
            return None
        if len(call.args) >= 4:
            if not _is_zero_literal(call.args[3]):
                return (
                    f"blocking select.select() with non-zero timeout inside {fn_name}()"
                )
            return None
        return f"blocking select.select() without timeout=0 inside {fn_name}()"

    # 6. .wait(...) / .join(...) without literal 0 / 0.0 timeout
    if isinstance(call.func, ast.Attribute) and call.func.attr in {"wait", "join"}:
        if call.func.attr == "join" and _is_str_or_bytes_literal(call.func.value):
            return None
        timeout_kw = _keyword_value(call, "timeout")
        if timeout_kw is not None:
            if not _is_zero_literal(timeout_kw):
                return (
                    f"blocking .{call.func.attr}() call with non-zero timeout "
                    f"inside {fn_name}()"
                )
            return None
        if len(call.args) >= 1 and _is_zero_literal(call.args[0]):
            return None
        return (
            f"blocking .{call.func.attr}() call without literal timeout=0 "
            f"inside {fn_name}()"
        )

    # 7. Blocking socket / queue / stream recv calls
    if leaf in _BLOCKING_RECV_CALLS:
        timeout_kw = _keyword_value(call, "timeout") or _keyword_value(
            call, "timeout_s"
        )
        if timeout_kw is not None and _is_zero_literal(timeout_kw):
            return None
        flags_kw = _keyword_value(call, "flags")
        if flags_kw is not None and _expr_has_nonblocking_flag(flags_kw):
            return None
        if len(call.args) >= 2 and _expr_has_nonblocking_flag(call.args[1]):
            return None
        return (
            f"blocking recv call '{display}()' without non-blocking flag or "
            f"timeout=0 inside {fn_name}()"
        )

    return None


def inspect_source_for_blocking_calls(
    source: str,
    rel_path: str,
    *,
    code: str = "TELEOP011",
    fix_hint: str = DEFAULT_FIX_HINT,
) -> list[Diagnostic]:
    """Inspect Python source text for blocking calls inside poll(), step(), and execute_control_tick()."""
    try:
        tree = ast.parse(source, filename=rel_path)
    except SyntaxError:
        return []

    module_aliases = _collect_import_aliases(tree.body)
    diags: list[Diagnostic] = []

    for node in ast.walk(tree):
        if (
            not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            or node.name not in _CONTROL_LOOP_FUNCS
        ):
            continue

        local_aliases = dict(module_aliases)
        local_aliases.update(_collect_import_aliases(_iter_body_imports(node)))

        for call in _iter_body_calls(node):
            reason = _check_call(call, fn_name=node.name, aliases=local_aliases)
            if reason is not None:
                diags.append(
                    Diagnostic(
                        code=code,
                        path=rel_path,
                        line=call.lineno,
                        column=call.col_offset,
                        message=reason,
                        fix_hint=fix_hint,
                    )
                )

    return diags


def make_nonblocking_poll_step_rule(
    *,
    id: str = "teleop.nonblocking_poll_step",
    code: str = "TELEOP011",
    include_globs: Sequence[str] = DEFAULT_INCLUDE_GLOBS,
    exclude_globs: Sequence[str] = (),
    description: str = (
        "Forbid blocking I/O, sleep, or waits inside input poll() and session step() "
        "control-loop paths."
    ),
    rationale: str = (
        "Control-loop ticks must remain strictly non-blocking so slow or stalled "
        "hardware devices never stall the teleop loop."
    ),
    fix_hint: str = DEFAULT_FIX_HINT,
) -> Rule:
    """Create a plumb Rule enforcing non-blocking poll() and step() bodies."""
    inc_globs = tuple(include_globs)
    exc_globs = tuple(exclude_globs)

    def _run(store: FactStore) -> list[Diagnostic]:
        diags: list[Diagnostic] = []
        for entry in store.iter_files(
            suffixes=(".py",),
            include_globs=inc_globs,
            exclude_globs=exc_globs,
        ):
            source = entry.read_text(encoding="utf-8", errors="ignore")
            diags.extend(
                inspect_source_for_blocking_calls(
                    source,
                    entry.rel_path,
                    code=code,
                    fix_hint=fix_hint,
                )
            )
        return diags

    return Rule(
        id=id,
        code=code,
        description=description,
        requires=(),
        fn=_run,
        scope="repo",
        rationale=rationale,
        fix_hint=fix_hint,
    )


RULE_FACTORIES = {
    "teleop.nonblocking_poll_step": make_nonblocking_poll_step_rule,
}
