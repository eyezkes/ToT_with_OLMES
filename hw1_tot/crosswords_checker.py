# Student ID: 343078025
# Name: Eylül Keskin

# letter = correct cells / 25, word = correct words / 10, game = whole grid correct

import re
from collections import Counter

def extract_crossword_board(output: str):
    """Deterministic extractor: read the 5x5 grid after the LAST 'Output:' and return 25 cells, or None.

    Expected format (as in the ToT prompts):
        Output:
        R I L L E
        O L E I N
        ...
    Takes the first 5 non-empty lines after 'Output:', the first 5 letters (or '_') of each line
    (with or without spaces). Missing letters/rows are filled with '_'.
    """
    if not output:
        return None
    parts = re.split(r"output\s*:", output, flags=re.IGNORECASE)
    if len(parts) < 2:
        return None  # extraction failure: no 'Output:' section
    lines = [l for l in parts[-1].strip().split("\n") if l.strip()][:5]
    board = []
    for i in range(5):
        # "_" counts as an (empty) cell so partial ToT boards keep their positions
        letters = re.findall(r"[A-Za-z_]", lines[i])[:5] if i < len(lines) else []
        board += [c.upper() for c in letters] + ["_"] * (5 - len(letters))
    return board

def board_to_words(board):
    """25 cells (row by row) -> 10 words: h1..h5 (rows) then v1..v5 (columns)."""
    rows = ["".join(board[i * 5:(i + 1) * 5]) for i in range(5)]
    cols = ["".join(board[i::5]) for i in range(5)]
    return rows + cols #h0,h1,..v0,v1,..v4


def _normalize(board):
    """Uppercase every cell and make sure the board has 25 cells. Unknown cells can be '_'."""
    board = [c.upper() for c in board]
    assert len(board) == 25, "boards must have 25 cells"
    return board


def letter_score(pred_board, gold_board):
    """Fraction of the 25 cells that match the gold grid."""
    pred, gold = _normalize(pred_board), _normalize(gold_board)
    return sum(p == g for p, g in zip(pred, gold)) / 25 # num. of True / 25


def word_score(pred_board, gold_board):
    """Fraction of the 10 words (5 rows + 5 columns) that fully match the gold grid."""
    pred, gold = _normalize(pred_board), _normalize(gold_board)
    return sum(p == g for p, g in zip(board_to_words(pred), board_to_words(gold))) / 10


def game_score(pred_board, gold_board):
    """1.0 if the whole grid is correct, else 0.0."""
    return float(_normalize(pred_board) == _normalize(gold_board))


def score_crossword(pred_board, gold_board):
    """All three scores at once."""
    return {
        "letter": letter_score(pred_board, gold_board),
        "word": word_score(pred_board, gold_board),
        "game": game_score(pred_board, gold_board),
    }


def score_crossword_output(output: str, gold_board) -> dict:
    """Raw model output -> extracted board + extraction-failure flag + letter/word/game scores."""
    board = extract_crossword_board(output)
    if board is None:
        return {"extracted": None, "extract_fail": True, "letter": 0.0, "word": 0.0, "game": 0.0}
    return {"extracted": board, "extract_fail": False, **score_crossword(board, gold_board)}


# ---------- CoT-SC (self-consistency) ----------

def majority_vote_board(outputs):
    """Self-consistency: vote separately in each of the 25 cells (ties -> first seen).

    Failed extractions and '_' cells do not vote; a cell with no votes stays '_'.
    Never uses the gold grid. Returns None if no sample could be extracted.
    """
    boards = [b for b in (extract_crossword_board(o) for o in outputs) if b is not None]
    if not boards:
        return None
    voted = []
    for i in range(25):
        votes = [b[i] for b in boards if b[i] != "_"]
        voted.append(Counter(votes).most_common(1)[0][0] if votes else "_")
    return voted


if __name__ == "__main__":
    # Gold grid of test game 0: AGEND / MOTOR / ARTSY / SALLE / SLEER
    gold = list("AGENDMOTORARTSYSALLESLEER")

    print("--- scores ---")
    print(board_to_words(gold))                      # rows + columns
    print(score_crossword(gold, gold))               # perfect: 1.0 / 1.0 / 1.0
    one_wrong = gold.copy()
    one_wrong[0] = "X"                               # first cell wrong -> breaks h1 and v1
    print(score_crossword(one_wrong, gold))          # letter 0.96, word 0.8, game 0.0
    print(score_crossword(["_"] * 25, gold))         # all zeros

    print("--- extract_crossword_board ---")
    print(extract_crossword_board("Output:\nA G E N D\nM O T"))  # partial -> padded with '_'
    print(extract_crossword_board("I don't know"))                # no Output: -> None

    print("--- score_crossword_output ---")
    full = "Thoughts:\nh1. ...: AGEND\n\nOutput:\nA G E N D\nM O T O R\nARTSY\nS A L L E\nS L E E R"
    print(score_crossword_output(full, gold))                             # perfect, also accepts "ARTSY"
    print(score_crossword_output(full.replace("S L E E R", "S L E E X"), gold))  # one cell wrong
    print(score_crossword_output("I don't know", gold))                   # extraction failure

    print("--- majority_vote_board ---")
    grid = "Output:\nA G E N D\nM O T O R\nA R T S Y\nS A L L E\nS L E E R"
    samples = [
        grid.replace("A G E N D", "X G E N D"),  # typo in cell 0
        grid,                                     # correct
        grid,                                     # correct
        "Output:\nA G E N D\nM O T",              # partial grid, rest '_'
        "I don't know",                           # no grid, no vote
    ]
    voted = majority_vote_board(samples)
    ok = voted == gold
    print("OK  " if ok else "FAIL", "correct letter wins every cell ->", "".join(voted), score_crossword(voted, gold))
    voted = majority_vote_board(["no grid", "", "still nothing"])
    print("OK  " if voted is None else "FAIL", "all samples failed ->", voted)
