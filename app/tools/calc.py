"""Safe arithmetic. The LLM never does maths itself; it calls this."""
import ast
import math
import operator as op

MAX_LEN = 200
_BIN = {ast.Add: op.add, ast.Sub: op.sub, ast.Mult: op.mul, ast.Div: op.truediv,
        ast.FloorDiv: op.floordiv, ast.Mod: op.mod, ast.Pow: op.pow}
_UN = {ast.UAdd: op.pos, ast.USub: op.neg}


def calculate(expression: str) -> float:
    """Evaluate +, -, *, /, //, %, ** and parentheses on numbers only."""
    if not isinstance(expression, str) or not expression.strip():
        raise ValueError("Expression must be a non-empty string.")
    if len(expression) > MAX_LEN:
        raise ValueError(f"Expression too long (max {MAX_LEN} characters).")
    try:
        tree = ast.parse(expression.strip(), mode="eval")
    except SyntaxError as e:
        raise ValueError(f"Invalid expression: {e.msg}") from None

    def ev(n):
        if isinstance(n, ast.Expression):
            return ev(n.body)
        if isinstance(n, ast.Constant) and type(n.value) in (int, float):
            return n.value
        if isinstance(n, ast.BinOp) and type(n.op) in _BIN:
            a, b = ev(n.left), ev(n.right)
            if isinstance(n.op, ast.Pow) and abs(b) > 100:
                raise ValueError("Exponent too large (max 100).")
            return _BIN[type(n.op)](a, b)
        if isinstance(n, ast.UnaryOp) and type(n.op) in _UN:
            return _UN[type(n.op)](ev(n.operand))
        raise ValueError("Only numbers and + - * / // % ** ( ) are allowed.")

    try:
        result = ev(tree)
    except ZeroDivisionError:
        raise ValueError("Division by zero.") from None
    if isinstance(result, complex) or not math.isfinite(result):
        raise ValueError("Result is not a finite real number.")
    return float(result)
