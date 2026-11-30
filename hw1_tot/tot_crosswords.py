# Student ID: 343078025
# Name: Eylül Keskin

"""Tree of Thoughts DFS for 5x5 Mini Crosswords (driver, design option (b)).

Follows the official ToT code (scripts/crosswords/search_crosswords-dfs.ipynb dfs() +
MiniCrosswordsEnv in src/tot/tasks/crosswords.py):
  propose (8 samples, confidences summed) -> try candidates in score order ->
  skip conflicting ones (status 2) -> evaluate every clue with >= 2 letters (1 sample each) ->
  prune if any clue is "impossible" -> recurse -> restore the board, next candidate.
  At most 3 counted candidates per state, at most 100 visited states per game.
All games run in parallel as explicit-stack state machines; one batched generate() per round.
The gold grid is never used inside the search (only for the final score / oracle analysis).

Colab example:
  python -m hw1_tot.tot_crosswords --model Qwen/Qwen3-1.7B --split validation --limit 5 \
      --output-dir runs/tot_crosswords
"""
import argparse
import re

from hw1_tot.crosswords_prompts import propose_prompt, value_prompt
from hw1_tot.tot_common import (
    TEMPERATURE,
    LLM,
    Run,
    add_common_args,
    load_llm,
    load_task_docs,
    parse_label,
    set_seed,
    write_olmes_outputs,
)

TASK_NAME = "mini_crosswords_tot"
GEN = {
    "propose": {"max_new_tokens": 256, "stop": ["\n\n"]},  # empty line = model starts explaining
    "value": {"max_new_tokens": 128, "stop": []},
}
N_PROPOSE = 8  # official: n=8 proposal samples per state
N_EVALUATE = 1  # official: 1 sample per clue
CONFIDENCE = {"certain": 1, "high": 0.5, "medium": 0.2, "low": 0.1}  # official
VALUE_LABELS = ["sure", "maybe", "impossible"]
# assistant-turn prefill (see tot_game24.PREFILL): value turn starts with the query line
# "<clue>: <letters>" (= the value_prompt input); propose turn starts with "<id>. " of the first
# Unfilled word (else first Changed word) in env.render() order, and is parsed as prefix + output
PREFILL = {"propose": "{first_id}. ", "value": "{clue}: {letters}\n"}
MAX_ENV_STEPS = 10  # official: a candidate is valid only if env.steps < 10 after it
PATTERN = r"^([hv][1-5])\. ([a-zA-Z]{5,5}) \((certain|high|medium|low)\).*$"  # official regex
STRICT_RE = re.compile(PATTERN)
# Format-tolerant variant (same content rules: exactly 5 letters + a confidence word). Allows leading
# non-word chars, any spacing after "h1.", and an optional clue text ending in ":" or " - " before the word,
# so the word is the LAST token before "(confidence)", e.g. "h1. A language: HINDI (certain)".
_CLUE = r"(?:.*(?::|\s[-–—]\s)\s*)?"
LENIENT_RE = re.compile(r"^\W*([hv][1-5])\.\s*" + _CLUE + r"([A-Za-z]{5})\s*\((certain|high|medium|low)\)",
                        re.IGNORECASE)
# Same shape with any word length: used only to tell length rejections from format rejections in the logs.
ANY_LEN_RE = re.compile(r"^\W*([hv][1-5])\.\s*" + _CLUE + r"([A-Za-z]+)\s*\((certain|high|medium|low)\)",
                        re.IGNORECASE)
ID_START_RE = re.compile(r"^\W*[hv][1-5]\.", re.IGNORECASE)


# ---------- environment (official MiniCrosswordsEnv, without gold rewards) ----------
def get_ans(board):
    """25 cells -> 10 words: h1..h5 (rows), v1..v5 (columns)."""
    ans = ["".join(board[i * 5:(i + 1) * 5]) for i in range(5)]
    ans += ["".join(board[i::5]) for i in range(5)]
    return ans


class CrosswordsEnv:
    def __init__(self, clues, board=None, status=None, steps=0):
        self.data = clues
        self.board = list(board) if board is not None else ["_"] * 25
        self.status = list(status) if status is not None else [0] * 10  # 0 unfilled, 1 filled, 2 changed
        self.steps = steps
        self.ans = get_ans(self.board)

    def render_board(self):
        s = "Current Board:\n"
        for i in range(5):
            s += "".join(self.board[i * 5:(i + 1) * 5]) + "\n"
        return s

    def render_ans(self, status=None):
        s = ""
        for i in range(5):
            if status is None or self.status[i] == status:
                s += "h" + str(i + 1) + ". " + self.data[i] + ": " + self.ans[i] + "\n"
        for i in range(5, 10):
            if status is None or self.status[i] == status:
                s += "v" + str(i - 5 + 1) + ". " + self.data[i] + ": " + self.ans[i] + "\n"
        return s

    def render(self, status=True):
        if status:
            return (self.render_board() + "\nUnfilled:\n" + self.render_ans(status=0) + "\nFilled:\n"
                    + self.render_ans(status=1) + "\nChanged:\n" + self.render_ans(status=2))
        return self.render_board() + "\n" + self.render_ans()

    def step(self, action):
        """Write e.g. 'h2. motor' into the board; words whose placed letters change get status 2."""
        self.steps += 1
        action = action.split("\n")[-1].split(". ")
        if len(action) != 2:
            return False
        pos, word = action
        if len(word) != 5:
            return False
        if pos.startswith("h"):
            idx = int(pos[1:]) - 1
            self.board[idx * 5:(idx + 1) * 5] = list(word.upper())
        elif pos.startswith("v"):
            idx = int(pos[1:]) - 1
            self.board[idx::5] = list(word.upper())
            idx += 5
        else:
            return False
        new_ans = get_ans(self.board)
        self.status = [
            2 if any(a != b and a != "_" for a, b in zip(old, new)) else st
            for st, old, new in zip(self.status, self.ans, new_ans)
        ]
        self.status[idx] = 1
        self.ans = new_ans
        return True

    def has_conflict(self):
        return any(s == 2 for s in self.status)

    def filled_words(self):
        return sum("_" not in a for a in self.ans)

    def eval_inputs(self):
        """Value-prompt inputs for every clue with at least two letters placed (official)."""
        out = []
        for i, (ans, clue) in enumerate(zip(self.ans, self.data)):
            if ans.count("_") >= 4:
                continue
            inp = f"{clue}: {' '.join(ans.lower())}"
            out.append({"word": i, "input": inp, "prefix": value_prefix(clue, ans)})
        return out


def propose_prefix(env):
    """'<id>. ' of the first Unfilled word, else the first Changed word (env.render() order: h1..h5, v1..v5);
    '' if neither exists."""
    for st in (0, 2):
        for i in range(10):
            if env.status[i] == st:
                return PREFILL["propose"].format(first_id=word_name(i))
    return ""


def value_prefix(clue, ans):
    """Same text as the value_prompt input, plus a newline."""
    return PREFILL["value"].format(clue=clue, letters=" ".join(ans.lower()))


def word_name(i):
    return ("h" if i < 5 else "v") + str(i % 5 + 1)


# ---------- proposals ----------
def _strip_markdown(line):
    """Drop '*' and '`' anywhere, and '_' used as emphasis (not between letters/digits)."""
    s = line.replace("*", "").replace("`", "")
    s = re.sub(r"(?<![A-Za-z0-9])_+|_+(?![A-Za-z0-9])", "", s)
    return s.strip()


def parse_proposal_line(line):
    """-> (proposal 'h1. apple', confidence, 'strict'|'lenient') or None.
    Strict = official regex. Lenient = format-tolerant only (markdown, list bullets, case, spacing, and a
    repeated clue before the word, e.g. 'h1. A language: **HINDI** (certain)'); the word must still be
    exactly 5 letters followed by a confidence word."""
    m = STRICT_RE.match(line)
    kind = "strict"
    if not m:
        m = LENIENT_RE.match(_strip_markdown(line))
        kind = "lenient"
    if not m:
        return None
    return m.group(1).lower() + ". " + m.group(2).lower(), m.group(3).lower(), kind


def reject_reason(line):
    """For a line parse_proposal_line rejected: 'length' (proposal shape, word not 5 letters), 'format'
    (starts like a proposal 'h1.' but does not match), or None (not a proposal line at all)."""
    s = _strip_markdown(line)
    if ANY_LEN_RE.match(s):
        return "length"
    if ID_START_RE.match(s):
        return "format"
    return None


def parse_proposals(outputs):
    """8 samples -> candidates sorted by summed confidence (ties keep first-seen order)."""
    scores, info = {}, {"strict": 0, "lenient": 0, "rejected_length": 0, "rejected_format": 0}
    for out in outputs:
        for line in (out or "").split("\n"):
            parsed = parse_proposal_line(line)
            if parsed is None:
                reason = reject_reason(line)
                if reason:
                    info["rejected_" + reason] += 1
                continue
            prop, conf, kind = parsed
            info[kind] += 1
            scores[prop] = scores.get(prop, 0) + CONFIDENCE.get(conf, 0)
    cands = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return [[a, s] for a, s in cands], info


# ---------- DFS as a resumable state machine ----------
def board_to_text(board):
    """Board -> 'Output:' + 5 rows of space-separated letters ('_' = empty cell)."""
    return "Output:\n" + "\n".join(" ".join(board[r * 5:(r + 1) * 5]) for r in range(5))


def _frame(node_id, depth, env):
    return {"node_id": node_id, "depth": depth, "board": env.board, "status": env.status,
            "steps": env.steps, "cands": None, "next": 0, "cnt": 0}


def init_game(doc):
    env = CrosswordsEnv(doc["clues"])
    return {"instance_id": str(doc["id"]), "clues": doc["clues"], "done": False, "next_node": 1,
            "stack": [_frame(0, 0, env)], "pending": None, "visited": [], "stop_reason": None}


def game_requests(game):
    """Calls this game needs now: one propose call or the evaluate calls of the pending state."""
    if game["done"]:
        return []
    iid = game["instance_id"]
    if game["pending"] is not None:
        p = game["pending"]
        return [{"call_type": "value", "instance_id": iid, "node_id": p["node_id"],
                 "user_text": value_prompt.format(input=e["input"]), "assistant_prefix": e["prefix"],
                 "n_samples": N_EVALUATE, **GEN["value"]} for e in p["eval_inputs"]]
    f = game["stack"][-1]
    env = CrosswordsEnv(game["clues"], f["board"], f["status"], f["steps"])
    return [{"call_type": "propose", "instance_id": iid, "node_id": f["node_id"],
             "user_text": propose_prompt.format(input=env.render()), "assistant_prefix": propose_prefix(env),
             "n_samples": N_PROPOSE, **GEN["propose"]}]


def _finish(game, reason):
    game["done"], game["stop_reason"] = True, reason


def _pop(game, cfg):
    game["stack"].pop()
    if cfg["no_backtrack"]:
        _finish(game, "dead_end")  # never return to an earlier state
    elif not game["stack"]:
        _finish(game, "exhausted")


def _run_until_blocked(game, cfg, records):
    """Advance the DFS until it needs the model (propose or evaluate) or ends."""
    iid = game["instance_id"]
    while not game["done"]:
        if len(game["visited"]) >= cfg["max_visited"]:
            _finish(game, "visit_limit")
            return
        if not game["stack"]:
            _finish(game, "exhausted")
            return
        f = game["stack"][-1]
        if f["cands"] is None:
            return  # needs a propose call
        if f["next"] >= len(f["cands"]):
            _pop(game, cfg)
            continue
        action, score = f["cands"][f["next"]]
        f["next"] += 1
        env = CrosswordsEnv(game["clues"], f["board"], f["status"], f["steps"])
        env.step(action)
        # allowed exception: skip a candidate that conflicts with placed letters
        if env.steps >= MAX_ENV_STEPS or env.has_conflict():
            records.append({"kind": "skip", "instance_id": iid, "parent_id": f["node_id"], "thought": action,
                            "score": score, "reason": "conflict" if env.has_conflict() else "max_steps"})
            continue
        f["cnt"] += 1
        if f["cnt"] > cfg["max_per_state"]:
            _pop(game, cfg)
            continue
        game["pending"] = {"node_id": game["next_node"], "parent_id": f["node_id"], "depth": f["depth"] + 1,
                           "action": action, "score": score, "board": env.board, "status": env.status,
                           "steps": env.steps, "eval_inputs": env.eval_inputs()}
        game["next_node"] += 1
        if game["pending"]["eval_inputs"]:
            return  # needs evaluate calls
        _finish_eval(game, [], cfg, records)


def _finish_eval(game, outputs, cfg, records):
    """Evaluator outputs for the pending state -> record visit, prune or push a new frame."""
    p = game["pending"]
    game["pending"] = None
    counts = {"sure": 0, "maybe": 0, "impossible": 0, "unknown": 0}
    evals = []
    for e, out in zip(p["eval_inputs"], outputs):
        lab = parse_label(out[0], VALUE_LABELS, prefer="last")
        counts[lab] += 1
        evals.append({"word": word_name(e["word"]), "input": e["input"], "output": out[0], "label": lab})
    env = CrosswordsEnv(game["clues"], p["board"], p["status"], p["steps"])
    pruned = cfg["prune"] and counts["impossible"] >= 1
    complete = env.filled_words() == 10  # branch ends when all 10 words are filled
    expand = not pruned and not complete
    game["visited"].append({"node_id": p["node_id"], "depth": p["depth"], "board": p["board"],
                            "filled": env.filled_words()})
    records.append({"kind": "state", "instance_id": game["instance_id"], "node_id": p["node_id"],
                    "parent_id": p["parent_id"], "depth": p["depth"], "thought": p["action"],
                    "proposal_score": p["score"], "board": "".join(p["board"]), "status": p["status"],
                    "eval_outputs": evals, "value": counts, "pruned": pruned, "complete": complete,
                    "kept": expand, "visit_index": len(game["visited"]) - 1})
    if expand:
        game["stack"].append(_frame(p["node_id"], p["depth"], env))
    elif cfg["no_backtrack"]:
        _finish(game, "pruned" if pruned else "complete")


def advance_game(game, outputs, cfg, records):
    """Feed this game's outputs (one per call from game_requests) and continue."""
    if game["done"]:
        return
    if game["pending"] is not None:
        _finish_eval(game, outputs, cfg, records)
    else:
        f = game["stack"][-1]
        prefix = propose_prefix(CrosswordsEnv(game["clues"], f["board"], f["status"], f["steps"]))
        # parse prefix + generated text so the first candidate line ("h1. " + "hindi (medium)") is kept
        f["cands"], info = parse_proposals([prefix + o for o in outputs[0]])
        records.append({"kind": "proposals", "instance_id": game["instance_id"], "node_id": f["node_id"],
                        "depth": f["depth"], "candidates": f["cands"], "parse_info": info,
                        "assistant_prefix": prefix, "raw_outputs": outputs[0]})
    _run_until_blocked(game, cfg, records)


def run_dfs(llm, run, docs, cfg, state=None):
    """All games' DFS in parallel; one generate() and one checkpoint per round."""
    if state is None:
        state = {"round": 0, "games": [init_game(d) for d in docs]}
        run.log_nodes([{"kind": "state", "instance_id": g["instance_id"], "node_id": 0, "parent_id": None,
                        "depth": 0, "thought": "", "board": "_" * 25, "kept": True} for g in state["games"]])
        run.checkpoint(state)
    while any(not g["done"] for g in state["games"]):
        calls, slices = [], []
        for g in state["games"]:
            reqs = game_requests(g)
            slices.append((g, len(calls), len(calls) + len(reqs)))
            calls.extend(reqs)
        outs = llm.generate(calls)
        records = []
        for g, a, b in slices:
            if a < b:
                advance_game(g, outs[a:b], cfg, records)
        run.log_nodes(records)
        state["round"] += 1
        run.checkpoint(state)
        active = sum(not g["done"] for g in state["games"])
        print(f"[tot_crosswords] round {state['round']}: {len(calls)} calls, {active} games active, "
              f"elapsed {run.elapsed():.0f}s", flush=True)
    return state


def collect_results(state, docs, scorer, run):
    """Output = FIRST visited state with the most filled words (no gold). Oracle = analysis only."""
    from hw1_tot.crosswords_checker import score_crossword

    per_instance = []
    for doc_id, (doc, game) in enumerate(zip(docs, state["games"])):
        visited = game["visited"]
        if visited:
            best = max(visited, key=lambda v: v["filled"])  # max() keeps the first maximum
            board = best["board"]
        else:
            board = ["_"] * 25
        text = board_to_text(board)
        metrics = dict(scorer(doc, [text]))
        # gold-based "best state" oracle (official paper's analysis), NOT the method's output
        oracle = {"letter": 0.0, "word": 0.0, "game": 0.0}
        for v in visited:
            sc = score_crossword(v["board"], doc["gold"])
            if sc["word"] > oracle["word"]:
                oracle = sc
        metrics.update({f"oracle_{k}": v for k, v in oracle.items()})
        metrics["num_visited"] = len(visited)
        metrics["max_filled_words"] = max((v["filled"] for v in visited), default=0)
        metrics["stop_reason"] = game["stop_reason"]
        s = run.stats.get(game["instance_id"], {})
        for k in ["calls", "cache_hits", "prompt_tokens", "output_tokens"]:
            metrics[f"cost_{k}"] = s.get(k, 0)
        per_instance.append({"doc_id": doc_id, "native_id": doc["id"], "metrics": metrics,
                             "final_text": text, "label": "".join(doc["gold"])})
    return per_instance


def build_config(args):
    return {
        "method": "tot_dfs", "task": "mini_crosswords", "model": args.model, "seed": args.seed,
        "split": args.split, "limit": args.limit, "dtype": args.dtype,
        "max_model_len": args.max_model_len, "gpu_memory_utilization": args.gpu_memory_utilization,
        "prune": not args.no_prune, "no_backtrack": args.no_backtrack,
        "max_per_state": 1 if args.no_backtrack else args.max_per_state, "max_visited": args.max_visited,
        "max_env_steps": MAX_ENV_STEPS, "n_propose": N_PROPOSE, "n_evaluate": N_EVALUATE,
        "temperature": TEMPERATURE, "generation": GEN, "confidence_map": CONFIDENCE,
        "prefill": PREFILL,
        "notes": {
            "prefill": "user message = unchanged official prompt; value calls: assistant turn starts with "
                       "'<clue>: <letters>\\n' (the query line), parsed on the generated text only; "
                       "propose calls: assistant turn starts with '<id>. ' of the first Unfilled word "
                       "(else first Changed word, env.render() order), parsed on prefix + generated text, "
                       "stop at '\\n\\n'; same for every model, Qwen3 with enable_thinking=False; "
                       "prompt_tokens include the prefix",
            "proposal_parsing": "official regex; format-tolerant fallback (markdown '*'/'`'/'_', list bullets, "
                                "case, spacing, repeated clue text ending in ':' or ' - ' before the word); "
                                "content rules unchanged (exactly 5 letters + confidence word) "
                                "(counts of strict/lenient/rejected_length/rejected_format in nodes.jsonl)",
            "label_parsing": "last non-empty line; else first line equal to a label; else LAST label word; else unknown",
            "conflict_skip": "candidates creating a status-2 (changed) word are skipped (allowed exception)",
            "visit_limit": "search stops when max_visited states are visited (official makes one more useless propose)",
            "output": "first visited state with the most filled words; oracle_* = gold-based best state (analysis only)",
        },
    }


def main(argv=None):
    parser = add_common_args(argparse.ArgumentParser(description=__doc__))
    parser.add_argument("--max-per-state", type=int, default=3)
    parser.add_argument("--max-visited", type=int, default=100)
    parser.add_argument("--no-prune", action="store_true")
    parser.add_argument("--no-backtrack", action="store_true")
    args = parser.parse_args(argv)

    set_seed(args.seed)
    config = build_config(args)
    run = Run(args.output_dir, config, resume=args.resume)

    from hw1_tot.crosswords_task import MiniCrosswords

    task, docs = load_task_docs(MiniCrosswords, "mini_crosswords", args.split, args.limit)
    backend, _ = load_llm(args.model, args.dtype, args.seed, args.max_model_len, args.gpu_memory_utilization)
    llm = LLM(backend, args.model, run, max_model_len=args.max_model_len)
    llm.rebuild_cache(run.calls_log.read())

    state = run_dfs(llm, run, docs, config, state=run.state)
    per_instance = collect_results(state, docs, task._process_results, run)
    metrics = write_olmes_outputs(args.output_dir, TASK_NAME, per_instance, config,
                                  run.cost_summary([d["id"] for d in docs]), primary_metric="word")
    print({k: round(v, 4) for k, v in metrics["metrics"].items()})
    print(metrics["cost"])


if __name__ == "__main__":
    main()
