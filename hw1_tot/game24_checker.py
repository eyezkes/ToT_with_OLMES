# Eylül Keskin - 343078025
# Answer checker

import ast
import re
from collections import Counter
from typing import Optional

import sympy

# "Answer:" delimiter (after markdown "**" is removed); also matches "Final Answer:", "Correct Answer:"
_DELIM = re.compile(r"\banswer\s*:", re.IGNORECASE)
# "Input:" = start of a puzzle; the numbers follow on the same line (or the next one)
_INPUT = re.compile(r"\binput\s*:", re.IGNORECASE)
# lines that only open/close a LaTeX or code block: "$$", "\[", "\]", "```"
_BLOCK_LINE = re.compile(r"^\s*(\$\$|\\\[|\\\]|```\w*)\s*$")
# an expression has at least one operator between two numbers, e.g. "(4 + 8) * (6 - 4)"
_HAS_OP = re.compile(r"\d[\s()]*[-+*/×÷][\s()]*\d")


def _numbers(text: str) -> list:
    return sorted(re.findall(r"\d+", text))


def _cut_other_puzzle(output: str, puzzle: Optional[str]) -> str:
    """Cut the output at the first "Input:" that starts ANOTHER puzzle (the model invents a new
    few-shot example). An "Input:" that restates the same puzzle numbers is kept.
    Without a puzzle every "Input:" is a cut point (old behaviour)."""
    target = _numbers(puzzle) if puzzle else None
    for m in _INPUT.finditer(output):
        rest = output[m.end():].replace("*", "").lstrip(" \t").split("\n")
        line = rest[0] if rest[0].strip() else (rest[1] if len(rest) > 1 else "")
        if target is not None and _numbers(line) == target:
            continue  # "Input: <same puzzle>" restated: not a new puzzle
        return output[:m.start()]
    return output


def _clean_latex(expr: str) -> str:
    r"""Simple LaTeX / markdown cleanup: \times, \cdot, \div, \frac{a}{b}, \left, \right, $, \( \), \[ \], `."""
    expr = re.sub(r"\\[dt]?frac\s*\{([^{}]*)\}\s*\{([^{}]*)\}", r"(\1) / (\2)", expr)
    expr = expr.replace("\\times", "*").replace("\\cdot", "*").replace("\\div", "/")
    expr = expr.replace("\\left", "").replace("\\right", "")
    for tok in ("\\(", "\\)", "\\[", "\\]", "$", "`"):
        expr = expr.replace(tok, "")
    return expr.strip().rstrip(".,;:").strip()


def _answer_after(lines: list, i: int, start: int) -> str:
    r"""Expression text after the delimiter on line i. If that is empty, the next non-empty line that is
    not only a block marker, e.g. "Final Answer:" / "$$" / "(1 + 2) \times 8 = 24" / "$$"."""
    expr = _clean_latex(lines[i][start:])
    if not expr:
        nxt = [l for l in lines[i + 1:] if l.strip() and not _BLOCK_LINE.match(l)]
        expr = _clean_latex(nxt[0]) if nxt else ""
    return expr


def extract_24_answer(output: str, puzzle: Optional[str] = None) -> Optional[str]:
    r"""Deterministic extractor: return the expression of the LAST usable 'Answer:' line, or None.

    Rules:
    (1) text from an "Input:" that starts ANOTHER puzzle is cut off; "Input: <same puzzle>" restated by
        the model is kept (needs `puzzle`; without it every "Input:" is a cut point);
    (2) if nothing follows "Answer:" (e.g. "### Final Answer:"), the next non-empty line is used,
        skipping "$$" / "\[" / "```" block lines;
    (3) the last "Answer:" line wins; if it holds no expression (no operator between two numbers,
        e.g. a truncated "Answer: (5"), an earlier "Answer:" line with an expression is used instead
        (fallback); if no "Answer:" line holds an expression, the last non-empty answer text is
        returned (e.g. "40": a wrong answer, not an extraction failure).
    Tolerates markdown bold (**Answer**:) and simple LaTeX (\times, \div, \frac, $, \( \)).
    Returns None if there is no non-empty 'Answer:' (extraction failure, counted separately).
    """
    if not output:
        return None
    lines = _cut_other_puzzle(output, puzzle).replace("**", "").split("\n")
    last_text = None  # text of the LAST non-empty "Answer:", used if no answer holds an expression
    for i in range(len(lines) - 1, -1, -1):  # from the last line up -> LAST answer first
        matches = list(_DELIM.finditer(lines[i]))
        if not matches:
            continue
        expr = _answer_after(lines, i, matches[-1].end())
        if _HAS_OP.search(expr):
            return expr
        if expr and last_text is None:
            last_text = expr
    return last_text  # e.g. "Answer: 40" -> "40" (a wrong answer, not an extraction failure)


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
    expr = extract_24_answer(output, puzzle)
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


def majority_vote_24(outputs, puzzle=None):
    """Self-consistency: most frequent normalized answer among extractable samples (ties -> first seen).

    Never uses check_24 here (that would be best-of-k, not self-consistency).
    """
    keys = []
    for out in outputs:
        key = normalize_24_expr(extract_24_answer(out, puzzle))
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

    # (name, puzzle, output, expected); real failure shapes seen in the Part 1 outputs
    tests = [
        ("'Final Answer:' + '$$' block", "1 2 7 11",
         "Steps:\n1 + 2 = 3 (left: 3 7 11)\nAnswer: **(1 + 2) * (11 - 7) = 24**\n\n"
         "Final Answer:  \n$$\n(1 + 2) \\times (11 - 7) = 24\n$$",
         "(1 + 2) * (11 - 7) = 24"),
        ("'\\[' block + \\frac", "3 3 8 8",
         "### Final Answer:\n\\[\n\\frac{8}{3 - 8 / 3} = 24\n\\]",
         "(8) / (3 - 8 / 3) = 24"),
        ("restated 'Input: <same puzzle>' is kept", "6 7 8 9",
         "Steps:\n6 + 7 = 13 (left: 8 9 13)\nNot 24.\n**Correct Steps for Input: 6 7 8 9**\n"
         "9 - 7 = 2 (left: 2 6 8)\nAnswer: (9 - 7) * 8 + 6 = 22",
         "(9 - 7) * 8 + 6 = 22"),
        ("'Input: <other numbers>' after the answer is cut", "4 4 6 8",
         "Answer: (4 + 8) * (6 - 4) = 24\nInput: 1 2 3 4\nAnswer: (1 + 2 + 3) * 4 = 24",
         "(4 + 8) * (6 - 4) = 24"),
        ("other puzzle cut, no puzzle given (old rule)", None,
         "Answer: (4 + 8) * (6 - 4) = 24\nInput: 1 2 3 4\nAnswer: (1 + 2 + 3) * 4 = 24",
         "(4 + 8) * (6 - 4) = 24"),
        ("fallback: truncated last answer -> earlier Answer: line", "5 5 8 13",
         "Answer: (5 + 5) * (13 - 8) = 24\nThis path doesn't work.\n**Answer:**\n$$\n(5",
         "(5 + 5) * (13 - 8) = 24"),
        ("fallback: last 'Answer:' holds no expression", "4 4 6 8",
         "Answer: (4 + 8) * (6 - 4) = 24\nSo the answer: 24.", "(4 + 8) * (6 - 4) = 24"),
        ("no expression anywhere -> last answer text (wrong, not a failure)", "4 4 6 8",
         "Answer: 41\nAnswer: 40", "40"),
        ("only an empty 'Answer:' -> None", "4 4 6 8", "Steps:\n4 + 4 = 8 (left: 6 8 8)\nAnswer:\n$$", None),
    ]
    for name, puzzle, output, expected in tests:
        got = extract_24_answer(output, puzzle)
        print("OK  " if got == expected else "FAIL", name, "->", repr(got))
    out = "Steps:\n6 * 4 = 24 (left: 24)\nFinal Answer:\n$$\n6 \\times 4 = 24\n$$\nInput: 1 1 1 1"
    ok = score_24_output("4 6", out)["correct"] and majority_vote_24([out, out], "4 6") == normalize_24_expr("6 * 4")
    print("OK  " if ok else "FAIL", "score_24_output / majority_vote_24 pass the puzzle through")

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

