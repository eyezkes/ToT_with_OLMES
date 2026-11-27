# Eylül Keskin - 343078025
# Answer checker

import ast
import re
from collections import Counter
from typing import Optional

import sympy

def extract_24_answer(output: str):
    """Deterministic extractor: return the expression after the LAST 'Answer:' line, or None.

    Example: "Steps: ...\nAnswer: (6 - 4) * (4 + 8) = 24"  ->  "(6 - 4) * (4 + 8) = 24"
    Tolerates markdown bold (**Answer:**), lowercase 'answer:' and simple LaTeX (\\times, \\div, $, \\( \\)).
    """
    if not output:
        return None
    for line in reversed(output.split("\n")):       # walk from the last line up -> finds the LAST answer
        clean = line.replace("**", "")              # drop markdown bold
        if "answer:" in clean.lower():
            expr = clean[clean.lower().index("answer:") + len("answer:"):]
            expr = expr.replace("\\times", "*").replace("\\cdot", "*").replace("\\div", "/")
            expr = expr.replace("\\(", "").replace("\\)", "").replace("$", "").strip()
            return expr or None
    return None  # extraction failure (counted separately from wrong answers)

def _clean_expr(expr: str) -> str:
    """Shared cleanup for check_24 and normalize_24_expr: drop '= 24', map unicode operators."""
    expr = expr.split("=")[0]                       # drop a trailing "= 24"
    expr = expr.replace("×", "*").replace("÷", "/")  # accept common unicode operators
    return expr.strip()


def check_24(puzzle: str, expr: Optional[str]) -> bool:
    """Return True iff expr uses each number of the puzzle exactly once and equals 24."""
    if not expr:
        return False
    expr = _clean_expr(expr)

    # 1) Same numbers, each used exactly once (compare as sorted lists)
    if sorted(re.findall(r"\d+", expr)) != sorted(re.findall(r"\d+", puzzle)):
        return False

    # 2) Exact evaluation: sympy keeps integer division as exact fractions (8/3 -> Rational(8, 3))
    try:
        return bool(sympy.simplify(expr) == 24)
    except Exception:
        return False  # unparsable output counts as wrong, never crashes


def score_24_output(puzzle: str, output: str) -> dict:
    """Raw model output -> extracted expression + extraction-failure flag + correctness."""
    expr = extract_24_answer(output)
    return {
        "extracted": expr,
        "extract_fail": expr is None,
        "correct": check_24(puzzle, expr) if expr is not None else False,
    }


# ---------- CoT-SC (self-consistency) ----------

_COMMUTATIVE = {ast.Add: "+", ast.Mult: "*"}     # flattened + sorted
_ORDERED = {ast.Sub: "-", ast.Div: "/"}          # operand order kept


def _canon(node):
    """Return (canonical string, is_leaf) for an ast node; raise ValueError on unsupported nodes."""
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return repr(node.value), True
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        sign = "-" if isinstance(node.op, ast.USub) else "+"
        return sign + _wrap(node.operand), False
    if isinstance(node, ast.BinOp):
        op_type = type(node.op)
        if op_type in _COMMUTATIVE:
            # flatten chains of the same operator: (a+b)+c and a+(b+c) -> [a, b, c]
            operands: list = []
            stack: list = [node]
            while stack:
                n = stack.pop()
                if isinstance(n, ast.BinOp) and type(n.op) is op_type:
                    stack.extend([n.left, n.right])
                else:
                    operands.append(_wrap(n))
            return _COMMUTATIVE[op_type].join(sorted(operands)), False
        if op_type in _ORDERED:
            return _wrap(node.left) + _ORDERED[op_type] + _wrap(node.right), False
    raise ValueError("unsupported expression")


def _wrap(node):
    """Canonical string of a node, parenthesized unless it is a leaf."""
    s, is_leaf = _canon(node)
    return s if is_leaf else "(" + s + ")"


def normalize_24_expr(expr):
    """Canonical key for voting only: equivalent rewritings (commutativity/associativity of + and *) share a key."""
    if expr is None:
        return None
    expr = _clean_expr(expr)
    if not expr:
        return None
    try:
        return _canon(ast.parse(expr, mode="eval").body)[0]
    except (SyntaxError, ValueError, RecursionError):
        return re.sub(r"\s+", "", expr)  # deterministic fallback


def majority_vote_24(outputs):
    """Self-consistency: most frequent normalized answer among extractable samples (ties -> first seen).

    Never uses check_24 here (that would be best-of-k, not self-consistency).
    """
    keys = []
    for out in outputs:
        key = normalize_24_expr(extract_24_answer(out))
        if key is not None:          # failed extractions do not vote
            keys.append(key)
    if not keys:
        return None
    return Counter(keys).most_common(1)[0][0]


if __name__ == "__main__":
    print("--- check_24 ---")
    tests = [
        ("4 4 6 8", "(4 + 8) * (6 - 4)", True),
        ("4 4 6 8", "(4 + 8) * (6 - 4) = 24", True),
        ("1 4 8 8", "(8 / 4 + 1) * 8", True),
        ("3 3 8 8", "8 / (3 - 8 / 3)", True),
        ("4 4 6 8", "4 + 4 + 6 + 8", False),
        ("4 4 6 8", "(4 + 4 + 6 + 8) + 2", False),
        ("4 4 6 8", "6 * 4", False),
        ("2 2 6 6", "6 / (2 - 2) * 6", False),
        ("4 4 6 8", "hello", False),
    ]
    for puzzle, expr, expected in tests:
        got = check_24(puzzle, expr)
        print("OK  " if got == expected else "FAIL", puzzle, "|", expr, "->", got)

    print("--- extract_24_answer ---")
    tests = [
        ("Steps:\n4 + 8 = 12 (left: 4 6 12)\nAnswer: (6 - 4) * (4 + 8) = 24", "(6 - 4) * (4 + 8) = 24"),
        ("**Answer:** $(4 + 8) \\times (6 - 4) = 24$", "(4 + 8) * (6 - 4) = 24"),
        ("Answer: 4 + 4 + 6 + 8\nWait, 22.\nAnswer: (4 + 8) * (6 - 4) = 24", "(4 + 8) * (6 - 4) = 24"),
        ("Let's try 4 + 4 + 6 + 8 = 22. Not valid.", None),
        ("Answer:", None),
    ]
    for output, expected in tests:
        got = extract_24_answer(output)
        print("OK  " if got == expected else "FAIL", repr(output[:40]), "->", repr(got))

    print("--- score_24_output ---")
    print(score_24_output("4 4 6 8", "Steps: ...\nAnswer: (4 + 8) * (6 - 4) = 24"))  # correct
    print(score_24_output("4 4 6 8", "Answer: 4 + 4 + 6 + 8 = 22"))                  # wrong answer
    print(score_24_output("4 4 6 8", "I give up"))                                    # extraction failure

    print("--- normalize_24_expr ---")
    keys = {normalize_24_expr(e) for e in ["(4 + 8) * (6 - 4) = 24", "(6 - 4) * (8 + 4)", "(8+4)*(6-4)"]}
    print("OK  " if len(keys) == 1 else "FAIL", "equivalent expressions ->", keys)
    a, b = normalize_24_expr("(6 - 4)"), normalize_24_expr("(4 - 6)")
    print("OK  " if a != b else "FAIL", "subtraction order kept ->", a, "vs", b)
    a, b = normalize_24_expr("(4 + 4) + (6 + 8)"), normalize_24_expr("4 + (4 + (8 + 6))")
    print("OK  " if a == b else "FAIL", "associativity flattened ->", a)
    print("OK  " if normalize_24_expr(None) is None and normalize_24_expr(" = 24") is None else "FAIL",
          "None / empty -> None")

    print("--- majority_vote_24 ---")
    samples = [
        "Answer: 4 + 4 + 6 + 8 = 22",                 # wrong
        "Steps: ...\nAnswer: (4 + 8) * (6 - 4) = 24",  # correct
        "I give up",                                   # extraction failure, no vote
        "Answer: (6 - 4) * (8 + 4)",                   # same correct answer, rewritten
    ]
    winner = majority_vote_24(samples)
    ok = winner is not None and winner == normalize_24_expr("(4 + 8) * (6 - 4)") and check_24("4 4 6 8", winner)
    print("OK  " if ok else "FAIL", "2 equivalent correct beat 1 wrong + 1 failure ->", winner)
    winner = majority_vote_24(["no answer", "", "still nothing"])
    print("OK  " if winner is None else "FAIL", "all samples failed ->", winner)

