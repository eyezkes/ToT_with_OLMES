# Student ID: 343078025
# Name: Eylül Keskin
# CENG467 HW1 - Part 4 extra analysis (CPU only, reads existing outputs, makes no model calls). Writes:
#   LOGS/Q12_Q19_pot_per_puzzle.txt        PoT update vs no update, puzzle by puzzle
#   LOGS/Q13_comparable_numbers.txt        average single CoT sample, any-correct, few-shot overlap (puzzle 999)
#   LOGS/Q14_game24_first_error_step.txt   all 4 methods: first problem (incl. dead-end step) and its step
#   LOGS/Q15_Q16_evaluator_and_search.txt  evaluator outputs cut at the token limit, label quality,
#                                          generator-vs-evaluator funnel, repeated crossword states
# It reuses the loaders, the step checker and the brute-force solver of analyze_part2.py. Brute force and
# the gold grid are used ONLY in this analysis, never in the search.
#
# Run from the olmes folder:  python3 hw1_tot/analyze_part4.py

import glob
import os
import sys
from collections import Counter, defaultdict
from math import comb

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from hw1_tot import analyze_part2 as p2  # noqa: E402
from hw1_tot.game24_checker import check_24, extract_24_answer, score_24_output  # noqa: E402
from hw1_tot.tot_common import parse_label  # noqa: E402

LOG_DIR = "LOGS"
MODELS, NAMES = p2.MODELS, p2.MODEL_NAMES
DEAD = "valid but dead-end step"
NO_STEPS = "no readable step lines"
FINAL_ONLY = "3 valid steps reach 24, only the final expression is wrong"
SHORT_CHAIN = "fewer than 3 steps before the answer, no error in them"


def pct(a, b):
    return f"{100 * a / b:.1f}%" if b else "n/a"


# ================================================================ Q14
def first_problem(puzzle, steps):
    """First problem in a list of parsed steps -> (step number or None, category, detail).
    Order inside one step: invalid number / wrong 'left' list, then arithmetic, then dead end. A step is a dead
    end if it is valid but brute force finds no way to 24 from the remaining numbers."""
    if not steps:
        return None, NO_STEPS, ""
    avail = Counter(p2.frac(x) for x in puzzle.split())
    for i, st in enumerate(steps, 1):
        errs, avail = p2.check_step(st, avail)
        if errs:
            errs.sort(key=lambda e: e[0] != p2.L_NUMBER)
            return i, errs[0][0], f"'{st['line'][:70]}': {errs[0][1]}"
        left = tuple(sorted(avail.elements()))
        if not p2._reach(left):
            return i, DEAD, f"'{st['line'][:70]}': no solution from {' '.join(str(x) for x in left)}"
    return None, (FINAL_ONLY if len(steps) == 3 else SHORT_CHAIN), ""


def tot_path(recs, text):
    """Nodes of the answer's path (or of the best kept path if there is no final answer), root excluded.
    Same choice as analyze_part2.tot_failures."""
    by_id = {n["node_id"]: n for n in recs}
    finals = [n for n in recs if n.get("kind") == "final" and n.get("kept")]
    if finals:
        leaf = next((n for n in finals if n["state"] == text), finals[0])
    else:
        kept = [n for n in recs if n.get("kind") in ("step", "root") and n.get("kept")]
        top = max((n["depth"] for n in kept), default=0)
        leaf = max((n for n in kept if n["depth"] == top), key=lambda n: n.get("value") or 0, default=None)
    path = []
    while leaf is not None:
        path.append(leaf)
        leaf = by_id.get(leaf.get("parent_id"))
    return [n for n in reversed(path) if n.get("depth", 0) > 0], bool(finals)


def q14_steps(runs, tot):
    L = ["Q14 (extra) - first problem in every failed Game of 24 output (TEST set), all 4 methods. AUTOMATIC labels.",
         "Adds the category 'valid but dead-end step' (brute force: 24 cannot be reached from the numbers left).",
         "Chain checked = first attempt (first 3 step lines before 'Answer:'). Only the FIRST problem is counted;",
         "in one step: wrong numbers / wrong 'left' list > arithmetic > dead end.",
         "CoT, CoT-SC: 3 seeds (CoT-SC: the sample that gave the vote winner). ToT b=5: 1 run, path of the submitted",
         "answer, or the best kept path if there is no final answer. IO writes no steps, so it has no step number.", ""]
    for model in MODELS:
        L.append(f"################ {NAMES[model]} ################")
        fails = p2.part1_failures(runs, model, "io")
        c = Counter(f["lab"]["primary"] for f in fails)
        L.append(f"=== IO: {len(fails)} failures (no steps; label of the final expression) ===")
        L.append("  " + "; ".join(f"{k}: {v} ({pct(v, len(fails))})" for k, v in c.most_common()))
        L.append("  (Here 'arithmetic error' = right numbers, claimed '= 24', but the value is not 24.)")
        L.append("")
        for method in ["cot", "cotsc", "tot_b5"]:
            items = []  # (id, puzzle, step, category, detail)
            if method == "tot_b5":
                run = tot[(model, "game24", "tot_b5")][0]
                nodes = p2.load_nodes(run)
                eval_note = Counter()
                for p in run["preds"]:
                    text = p["model_output"][0]["continuation"]
                    if score_24_output(p["label"], text)["correct"]:
                        continue
                    path, has_final = tot_path(nodes.get(str(p["native_id"]), []), text)
                    snodes = [n for n in path if n["kind"] == "step"]
                    steps, readable = [], True
                    for n in snodes:
                        s = p2.parse_steps(n["thought"])
                        if not s:
                            readable = False
                            break
                        steps.append(s[0])
                    step, cat, det = first_problem(p["label"], steps)
                    if step is None and not readable:
                        cat, step = "step line not readable", len(steps) + 1
                    elif step is None and not has_final and cat == FINAL_ONLY:
                        cat = "path reaches 24 but has no final answer"
                    if step is not None and step <= len(snodes):
                        labs = snodes[step - 1].get("eval_labels") or []
                        eval_note["'sure' in its 3 ratings" if "sure" in labs else "no 'sure' rating"] += 1
                        det += f" | evaluator {labs}"
                    items.append((p["native_id"], p["label"], step, cat, det))
            else:
                for f in p2.part1_failures(runs, model, method):
                    step, cat, det = first_problem(f["puzzle"], p2.parse_steps(f["text"]))
                    items.append((f"seed{f['seed']}/doc{f['doc']}", f["puzzle"], step, cat, det))
            title = {"cot": "CoT", "cotsc": "CoT-SC k=20", "tot_b5": "ToT b=5"}[method]
            n = len(items)
            L.append(f"=== {title}: {n} failures ===")
            by = Counter((s, cat) for _, _, s, cat, _ in items)
            for s in (1, 2, 3):
                tot_s = sum(v for (a, _), v in by.items() if a == s)
                L.append(f"  step {s}: {tot_s} ({pct(tot_s, n)})  " +
                         "; ".join(f"{cat}: {v}" for (a, cat), v in by.most_common() if a == s))
            for (a, cat), v in by.most_common():
                if a is None:
                    L.append(f"  no step problem - {cat}: {v} ({pct(v, n)})")
            if method == "tot_b5":
                L.append("  evaluator at the first bad step: " + "; ".join(f"{k}: {v}" for k, v in eval_note.items()))
            seen, ex = Counter(), []
            for it in items:  # first example of each (step, category) pair
                if it[2] is not None and not seen[(it[2], it[3])]:
                    ex.append(it)
                    seen[(it[2], it[3])] += 1
            L.append("  examples (first failure of each step/category pair):")
            for iid, puz, s, cat, det in ex[:6]:
                L.append(f"    [{iid}] puzzle {puz}: step {s}, {cat}: {det}")
            L.append("")
    p2.write(f"{LOG_DIR}/Q14_game24_first_error_step.txt", L)


# ================================================================ Q15 / Q16
def q15_q16(tot):
    L = ["Q15/Q16 - evaluator quality and search statistics (ToT runs, TEST set, seed 1234).", "",
         "A) Evaluator outputs that hit max_new_tokens ('cut'), per sample, real calls only (no cache hits).",
         "   no label = none of the label words is in the output -> 'unknown' (Game24: value 0; Crosswords: never prunes).",
         "   A cut output can still have a label if the label came first. This table does not show what label a",
         "   cut output would have given with a higher limit.", ""]
    for f in sorted(glob.glob(f"{p2.PART2}/*/*/calls.jsonl")):
        parts = f.replace(os.sep, "/").split("/")
        cw = "crosswords" in f
        labels = ["sure", "maybe", "impossible"] if cw else ["sure", "likely", "impossible"]
        stat = defaultdict(Counter)
        for r in p2.load_jsonl(f):
            if r["cache_hit"] or not r["call_type"].startswith("value"):
                continue
            for t, o in zip(r["sample_output_tokens"], r["outputs"]):
                s = stat[(r["call_type"], r["max_new_tokens"])]
                cut = t >= r["max_new_tokens"]
                unk = parse_label(o, labels, "last" if cw else "first") == "unknown"
                s["n"] += 1
                s["cut"] += cut
                s["unk"] += unk
                s["cut_unk"] += cut and unk
        for (ct, lim), s in sorted(stat.items()):
            ended = s["n"] - s["cut"]
            L.append(f"  {parts[-3]:5s}{parts[-2]:28s}{ct:11s} limit {lim:3d}: n={s['n']:5d}  cut {pct(s['cut'], s['n']):>6s}  "
                     f"no label {pct(s['unk'], s['n']):>6s} (cut: {s['cut_unk']}/{s['cut']}, "
                     f"ended normally: {s['unk'] - s['cut_unk']}/{ended})")
    L += ["", "B) Game24 b=5: value of a state compared with brute force on the state's own 'left' numbers (at most 4).",
          "   reachable = 24 can be reached. Also: pair ranking = P(random reachable state has a higher value than a",
          "   random unreachable state), ties count 1/2. 50% = no information.", ""]
    for model in MODELS:
        nodes = p2.load_nodes(tot[(model, "game24", "tot_b5")][0])
        vals, c, skipped = {True: [], False: []}, Counter(), 0
        for recs in nodes.values():
            for n in recs:
                if n.get("kind") != "step" or not n.get("eval_labels"):
                    continue
                r = p2.can_reach_24(n["current_numbers"])
                if r is None:
                    skipped += 1
                    continue
                labs = n["eval_labels"]
                vals[r].append(n["value"])
                c[(r, "n")] += 1
                c[(r, "sure")] += "sure" in labs
                c[(r, "imp3")] += all(x == "impossible" for x in labs)
                c[(r, "unk3")] += all(x == "unknown" for x in labs)
        cu = Counter(vals[False])
        wins = sum(sum(m for v, m in cu.items() if v < a) + 0.5 * cu.get(a, 0) for a in vals[True])
        pairs = len(vals[True]) * len(vals[False])
        L.append(f"  {NAMES[model]} (not parsable: {skipped})")
        for r in (True, False):
            n = c[(r, "n")]
            L.append(f"    {'reachable' if r else 'unreachable':12s} n={n:5d}: at least one 'sure' {pct(c[(r, 'sure')], n)}, "
                     f"all 3 'impossible' {pct(c[(r, 'imp3')], n)}, all 3 without label {pct(c[(r, 'unk3')], n)}")
        L.append(f"    pair ranking: {pct(wins, pairs)}")
    L += ["", "C) Game24 b=5 funnel: number of puzzles (of 100) that still have a correct partial solution.",
          "   Correct = all steps so far are valid for the REAL puzzle numbers and 24 can still be reached.",
          "   generated = among the children proposed from the kept states; kept = after the evaluator picks the best b.",
          "   A drop from kept (level i-1) to generated (level i) is a generator loss; generated -> kept is a selection loss.", ""]
    for model in MODELS:
        run = tot[(model, "game24", "tot_b5")][0]
        nodes = p2.load_nodes(run)
        gen, kept, solved = Counter(), Counter(), 0
        for p in run["preds"]:
            solved += score_24_output(p["label"], p["model_output"][0]["continuation"])["correct"]
            recs = nodes.get(str(p["native_id"]), [])
            by_id = {n["node_id"]: n for n in recs}
            g_lv, k_lv = set(), set()
            for n in recs:
                if n.get("kind") != "step":
                    continue
                chain, cur = [], n
                while cur is not None and cur.get("depth", 0) > 0:
                    chain.append(cur)
                    cur = by_id.get(cur.get("parent_id"))
                steps = [p2.parse_steps(x["thought"])[:1] for x in reversed(chain)]
                if not all(steps):
                    continue
                if first_problem(p["label"], [s[0] for s in steps])[0] is None:
                    g_lv.add(n["depth"])
                    if n["kept"]:
                        k_lv.add(n["depth"])
            for d in g_lv:
                gen[d] += 1
            for d in k_lv:
                kept[d] += 1
        L.append(f"  {NAMES[model]}: " + "; ".join(f"level {d}: generated {gen[d]}, kept {kept[d]}" for d in (1, 2, 3)) +
                 f"; correct submitted answers {solved}")
    L += ["", "D) Crosswords: pruning and visits that did not change the board.",
          "   no-change visit = the 'new' state has the same board as its parent (a word already on the board was",
          "   proposed again); these visits still use the 100-state budget and one depth step.", ""]
    for model in MODELS:
        for name in ("dfs", "nobacktrack"):
            nodes = p2.load_nodes(tot[(model, "mini_crosswords", f"tot_{name}")][0])
            v = same = pruned = 0
            for recs in nodes.values():
                boards = {n["node_id"]: n["board"] for n in recs if n.get("kind") == "state"}
                for n in recs:
                    if n.get("kind") == "state" and n.get("depth", 0) > 0:
                        v += 1
                        same += n["board"] == boards.get(n["parent_id"])
                        pruned += bool(n.get("pruned"))
            L.append(f"  {NAMES[model]:25s}{name:12s} visits {v:5d}, pruned {pruned:4d} ({pct(pruned, v)}), "
                     f"no-change visits {same:4d} ({pct(same, v)})")
    p2.write(f"{LOG_DIR}/Q15_Q16_evaluator_and_search.txt", L)


# ================================================================ Q13
def q13(runs, tot):
    L = ["Q13 - extra numbers for the comparison with the ToT paper (Game of 24, TEST set).",
         "avg single sample = mean correctness of every CoT sample in the k=20 runs (3 seeds x 20 x 100 = 6000),",
         "which is how the paper computes its CoT number. any-correct = at least 1 of the 20 samples is correct (oracle).", ""]
    for model in MODELS:
        ok = n = anyc = pz = 0
        for r in runs[(model, "game24", "cotsc")].values():
            for p in r["preds"]:
                res = [score_24_output(p["label"], r["prefix"] + o["continuation"])["correct"] for o in p["model_output"]]
                ok += sum(res)
                n += len(res)
                anyc += any(res)
                pz += 1
        L.append(f"{NAMES[model]}: avg single sample {pct(ok, n)} ({ok}/{n}); any-correct k=20 {pct(anyc, pz)} ({anyc}/{pz} puzzle-seed pairs)")
    L += ["", "Few-shot overlap: test puzzle 999 (4 9 10 13) is an example in the IO and CoT prompts and in value_last.",
          "Column 1: runs where 999 is solved; column 2: accuracy with / without puzzle 999 (pooled over seeds).", ""]
    for model in MODELS:
        groups = [(m, [(r["preds"], r["prefix"]) for _, r in sorted(runs[(model, "game24", m)].items())])
                  for m in ("io", "cot", "cotsc")]
        groups += [(f"tot_b{b}", [(tot[(model, "game24", f"tot_b{b}")][0]["preds"], "")]) for b in (1, 3, 5)]
        for name, rs in groups:
            s999 = a = n = a2 = n2 = 0
            for preds, _ in rs:
                for p in preds:
                    ok = p["metrics"]["acc"]
                    a += ok
                    n += 1
                    if int(p["native_id"]) == 999:
                        s999 += int(ok)
                    else:
                        a2 += ok
                        n2 += 1
            L.append(f"  {NAMES[model]:25s}{name:7s} solved in {s999}/{len(rs)} run(s); accuracy {pct(a, n)} -> {pct(a2, n2)}")
    p2.write(f"{LOG_DIR}/Q13_comparable_numbers.txt", L)


# ================================================================ Q12 / Q19
def q12_q19():
    res = {}
    for r in ("pot_update", "pot_noupdate"):
        f = glob.glob(f"workspace/part3/qwen/{r}/task-*-predictions.jsonl")[0]
        res[r] = {p["native_id"]: p for p in p2.load_jsonl(f)}
    L = ["Q12/Q19 - PoT with GRPO updates vs the same run without updates, puzzle by puzzle (Qwen3-1.7B, 20 puzzles).",
         "solved round = round in which a sample was correct ('-' = not solved in 4 rounds); same round-1 samples in both.", "",
         "native_id  puzzle        with updates  without updates"]
    both = up = no = neither = earlier = later = same = 0
    for i in sorted(res["pot_update"]):
        a, b = res["pot_update"][i], res["pot_noupdate"][i]
        ra, rb = a["metrics"]["solved_round"], b["metrics"]["solved_round"]
        L.append(f"{i:<11}{a['label']:<14}{str(ra or '-'):<14}{rb or '-'}")
        if ra and rb:
            both += 1
            earlier += ra < rb
            later += ra > rb
            same += ra == rb
        elif ra:
            up += 1
        elif rb:
            no += 1
        else:
            neither += 1
    d = up + no
    p = min(1.0, 2 * sum(comb(d, k) for k in range(0, min(up, no) + 1)) / 2 ** d) if d else 1.0
    L += ["", f"solved by both: {both} (updates earlier {earlier}, later {later}, same round {same})",
          f"solved only with updates: {up}; only without updates: {no}; by neither: {neither}",
          f"exact McNemar test on the {d} puzzles where the runs differ (two-sided): p = {p:.2f}"]
    p2.write(f"{LOG_DIR}/Q12_Q19_pot_per_puzzle.txt", L)


def main():
    os.makedirs(LOG_DIR, exist_ok=True)
    runs, _ = p2.load_part1()
    tot = p2.load_all_tot()
    q12_q19()
    q13(runs, tot)
    q14_steps(runs, tot)
    q15_q16(tot)


if __name__ == "__main__":
    main()
