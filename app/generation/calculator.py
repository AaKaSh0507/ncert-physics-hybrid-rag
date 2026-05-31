"""Safe arithmetic evaluator used as an LLM tool.

LLMs are unreliable at multi-step arithmetic, especially with powers of ten, so
all numeric calculation is delegated to this deterministic evaluator. It parses
the expression with the ``ast`` module and only allows numbers, the basic
operators, parentheses, and a small whitelist of math functions/constants — no
names, attributes, or calls outside the whitelist, so it is safe to run on
model-generated strings.
"""

from __future__ import annotations

import ast
import math
import operator

_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
    ast.FloorDiv: operator.floordiv,
}
_UNARY_OPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}

_FUNCS = {
    "sqrt": math.sqrt, "abs": abs, "exp": math.exp, "log": math.log,
    "log10": math.log10, "sin": math.sin, "cos": math.cos, "tan": math.tan,
    "pi": math.pi, "e": math.e, "pow": math.pow, "round": round,
}


def _eval(node):
    if isinstance(node, ast.Expression):
        return _eval(node.body)
    if isinstance(node, ast.Constant):  # numbers only
        if isinstance(node.value, (int, float)):
            return node.value
        raise ValueError("only numeric constants are allowed")
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
        return _BIN_OPS[type(node.op)](_eval(node.left), _eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _UNARY_OPS[type(node.op)](_eval(node.operand))
    if isinstance(node, ast.Name) and node.id in _FUNCS:
        return _FUNCS[node.id]
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        fn = _FUNCS.get(node.func.id)
        if fn is None or not callable(fn):
            raise ValueError(f"function not allowed: {node.func.id}")
        return fn(*[_eval(a) for a in node.args])
    raise ValueError(f"unsupported expression element: {type(node).__name__}")


def safe_calculate(expression: str) -> float:
    """Evaluate an arithmetic expression safely and return the numeric result.

    Supports + - * / ** % //, parentheses, unary +/-, and whitelisted functions
    (sqrt, abs, exp, log, log10, sin, cos, tan, pow, round) and constants (pi, e).
    Scientific notation (e.g. ``8.99e9``) is supported via Python float literals.
    """
    tree = ast.parse(expression, mode="eval")
    result = _eval(tree)
    return float(result)
