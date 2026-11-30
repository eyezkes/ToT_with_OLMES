# Student ID: 343078025
# Name: Eylül Keskin
# CENG467 HW1 - Part 2 analysis (ToT): tables, plots and error analysis for Q8, Q14, Q15, Q17, Q18.
#
# Reads the ToT runs in workspace/part2/<model>/<run>/ (written by tot_game24.py / tot_crosswords.py:
# task-000-*-metrics.json, task-000-*-predictions.jsonl, nodes.jsonl) and the Part 1 OLMES runs
# (workspace/part1/, workspace/part1_tokmatch/ through analyze_part1.py). Writes:
#   LOGS/Q8_tot_results.txt                       ToT scores, oracle, search statistics and cost per model
#   LOGS/Q8_all_methods_cost.txt                  one table per benchmark with every method (score + cost)
#   FIGURES/Q8_game24_accuracy_vs_tokens.png      accuracy vs total tokens per instance (log x)
#   FIGURES/Q8_crosswords_accuracy_vs_tokens.png  word (left) and letter (right) accuracy vs tokens
#   FIGURES/Q17_game24_breadth_accuracy_vs_cost.png   b = 1, 3, 5: accuracy and oracle vs tokens
#   LOGS/Q17_ablations.txt                        breadth (b) and backtracking (DFS vs no-backtrack) ablations
#   LOGS/Q18_tot_vs_tokmatched_cotsc.txt          ToT vs token-matched CoT-SC (score and tokens)
#   LOGS/Q15_dfs_traces.txt                       readable DFS traces of 2 crossword games per model
#   LOGS/Q14_game24_failures.txt                  failed Game24 puzzles per method with automatic labels
#
# Conventions: tokens per instance = prompt + output tokens of every model call (a prompt counts once per
# generated sample, cache hits cost 0); Part 1 values = mean over seeds; elapsed = seconds for the whole
# run (all instances); Game24 scores are recomputed with the current game24_checker (same function as
# Game24._process_results). Missing runs are skipped with a message.
#
# Run from the olmes folder (no GPU, no OLMES import):  python3 hw1_tot/analyze_part2.py

import ast
import glob
import json
import math
import os
import re
import sys
from collections import Counter
from fractions import Fraction
from functools import lru_cache

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from hw1_tot import analyze_part1 as p1  # noqa: E402
from hw1_tot.crosswords_checker import board_to_words  # noqa: E402
from hw1_tot.game24_checker import (  # noqa: E402
    check_24, extract_24_answer, majority_vote_24, normalize_24_expr, score_24_output)

PART2 = "workspace/part2"
FIG_DIR, LOG_DIR = "FIGURES", "LOGS"
MODELS = p1.MODELS
MODEL_NAMES = p1.MODEL_NAMES
COLORS = {"olmo": "#257de0", "qwen": "#f47230"}  # categorical slots 1 (blue) and 2 (orange)
G24_RUNS = {1: "game24_tot_b1", 3: "game24_tot_b3", 5: "game24_tot_b5"}
CW_RUNS = {"dfs": "crosswords_tot_dfs", "nobacktrack": "crosswords_tot_nobacktrack"}
WORD_NAMES = [f"h{i}" for i in range(1, 6)] + [f"v{i}" for i in range(1, 6)]
EXAMPLE_SEED = 1234  # Part 1 seed whose outputs are shown as Q14 examples (counts use all seeds)
MESSAGES = []  # skipped runs, printed at the end


def skip(msg):
    MESSAGES.append(msg)
    print("SKIP:", msg)


def write(path, lines):
    text = "\n".join(lines).rstrip() + "\n"
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    print(f"\n===== {path}\n{text}")


def fmt_pct(x):
    return "  n/a" if x is None else f"{100 * x:5.1f}"


def fmt_num(x, nd=0):
    return "n/a" if x is None else f"{x:.{nd}f}"


def short(text, n=1500):
    """Long outputs: keep the head and the tail."""
    text = text or ""
    if len(text) <= n:
        return text
    return text[: n * 2 // 3] + f"\n   [... {len(text) - n} chars cut ...]\n" + text[-n // 3:]


def indent(text, pad="      | "):
    return "\n".join(pad + l for l in (text or "").split("\n"))


# ================================================================ loading
def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def load_tot_run(model, run):
    """-> dict(dir, metrics, cost, config, preds) or None (missing run)."""
    d = f"{PART2}/{model}/{run}"
    mfs = glob.glob(f"{d}/task-*-metrics.json")
    if not mfs:
        skip(f"{d}: no metrics file")
        return None
    m = json.load(open(mfs[0], encoding="utf-8"))
    pf = mfs[0].replace("metrics.json", "predictions.jsonl")
    if not os.path.exists(pf):
        skip(f"{d}: no predictions file")
        return None
    return {"dir": d, "metrics": m["metrics"], "cost": m.get("cost", {}), "config": m.get("tot_config", {}),
            "preds": load_jsonl(pf), "nodes_file": f"{d}/nodes.jsonl"}


def load_nodes(run):
    """nodes.jsonl grouped by instance id, file order kept (= search order of each instance)."""
    if run is None or not os.path.exists(run["nodes_file"]):
        return None
    if "nodes" not in run:
        by_inst = {}
        for rec in load_jsonl(run["nodes_file"]):
            by_inst.setdefault(str(rec["instance_id"]), []).append(rec)
        run["nodes"] = by_inst
    return run["nodes"]


def mean(values):
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


def tot_cost(run):
    """Per-instance cost from the predictions (cost_* metrics) + elapsed seconds of the whole run."""
    preds = run["preds"]
    c = {k: mean([p["metrics"].get(f"cost_{k}") for p in preds])
         for k in ["calls", "prompt_tokens", "output_tokens", "cache_hits"]}
    c["total_tokens"] = c["prompt_tokens"] + c["output_tokens"]
    c["elapsed"] = run["cost"].get("elapsed_seconds")
    return c


# ================================================================ Game24 ToT summary
def game24_summary(run):
    """acc (top-ranked answer), oracle (any of the b kept finals correct), share with no final answer."""
    nodes = load_nodes(run) or {}
    acc, oracle, no_final = [], [], []
    for p in run["preds"]:
        puzzle, text = p["label"], p["model_output"][0]["continuation"]
        acc.append(float(score_24_output(puzzle, text)["correct"]))
        finals = [n for n in nodes.get(str(p["native_id"]), []) if n.get("kind") == "final" and n.get("kept")]
        if nodes:
            oracle.append(float(any(check_24(puzzle, extract_24_answer(n["state"], puzzle)) for n in finals)))
        else:
            oracle.append(p["metrics"].get("oracle_any"))
        no_final.append(float(p["metrics"].get("num_final_candidates", 0) == 0))
    return {"acc": mean(acc), "oracle": mean(oracle), "no_final": mean(no_final), **tot_cost(run)}


def crosswords_summary(run):
    preds = run["preds"]
    keys = ["letter", "word", "game", "oracle_letter", "oracle_word", "oracle_game", "num_visited",
            "max_filled_words"]
    s = {k: mean([p["metrics"].get(k) for p in preds]) for k in keys}
    s["stop_reasons"] = dict(Counter(p["metrics"].get("stop_reason") for p in preds))
    return {**s, **tot_cost(run)}


def load_all_tot():
    tot = {}
    for model in MODELS:
        for b, run in G24_RUNS.items():
            r = load_tot_run(model, run)
            if r:
                tot[(model, "game24", f"tot_b{b}")] = (r, game24_summary(r))
        for name, run in CW_RUNS.items():
            r = load_tot_run(model, run)
            if r:
                tot[(model, "mini_crosswords", f"tot_{name}")] = (r, crosswords_summary(r))
    return tot


# ================================================================ Part 1 rows
def load_part1():
    runs = p1.load_runs()
    tokmatch = p1.load_tokmatch_runs()
    if not tokmatch:
        skip(f"{p1.ROOT_TOKMATCH}/: no token-matched CoT-SC runs (rows shown as 'not run')")
    rows = {}
    for (model, task, method), seeds in {**runs, **tokmatch}.items():
        r = p1.cost_row(model, task, method, seeds)
        if method == "cotsc_tokmatch":
            r["k"] = next(iter(seeds.values())).get("k")
        rows[(model, task, method)] = r
    return runs, rows


# ================================================================ Q8 tables
def q8_tot_results(tot):
    lines = ["Q8 - ToT results on the TEST sets (one run per setting, seed 1234), per model.",
             "Game24: acc = top-ranked final answer; oracle = any of the b kept final answers correct (analysis only);",
             "no_final = share of puzzles without a final answer (no kept state reached 'left: 24').",
             "Crosswords: output = first visited state with the most filled words; oracle_* = best visited state by",
             "word accuracy w.r.t. gold (analysis only); visited = visited states; max_filled = most filled words.",
             "Cost per instance: calls = real model calls (a call may generate several samples), prompt / output",
             "tokens (prompt counted per sample), cache = cache hits; elapsed = seconds for the whole run.", ""]
    for model in MODELS:
        lines.append(f"=== {MODEL_NAMES[model]} ===")
        lines.append("Game of 24 (100 puzzles)")
        lines.append(f"  {'setting':10s} {'acc%':>6s} {'oracle%':>8s} {'no_final%':>10s} {'calls':>7s} "
                     f"{'prompt_tok':>11s} {'output_tok':>11s} {'cache':>7s} {'elapsed_s':>10s}")
        for b in G24_RUNS:
            key = (model, "game24", f"tot_b{b}")
            if key not in tot:
                lines.append(f"  b={b:<8d} (run missing)")
                continue
            s = tot[key][1]
            lines.append(f"  b={b:<8d} {fmt_pct(s['acc']):>6s} {fmt_pct(s['oracle']):>8s} {fmt_pct(s['no_final']):>10s} "
                         f"{s['calls']:7.2f} {s['prompt_tokens']:11.0f} {s['output_tokens']:11.0f} "
                         f"{s['cache_hits']:7.2f} {fmt_num(s['elapsed']):>10s}")
        lines.append("Mini Crosswords (20 games)")
        lines.append(f"  {'setting':12s} {'letter%':>7s} {'word%':>6s} {'game%':>6s} {'or_let%':>7s} {'or_word%':>8s} "
                     f"{'or_game%':>8s} {'visited':>7s} {'max_fill':>8s} {'calls':>7s} {'prompt_tok':>10s} "
                     f"{'output_tok':>10s} {'cache':>7s} {'elapsed_s':>9s}")
        for name in CW_RUNS:
            key = (model, "mini_crosswords", f"tot_{name}")
            if key not in tot:
                lines.append(f"  {name:12s} (run missing)")
                continue
            s = tot[key][1]
            lines.append(f"  {name:12s} {fmt_pct(s['letter']):>7s} {fmt_pct(s['word']):>6s} {fmt_pct(s['game']):>6s} "
                         f"{fmt_pct(s['oracle_letter']):>7s} {fmt_pct(s['oracle_word']):>8s} {fmt_pct(s['oracle_game']):>8s} "
                         f"{s['num_visited']:7.1f} {s['max_filled_words']:8.1f} {s['calls']:7.2f} "
                         f"{s['prompt_tokens']:10.0f} {s['output_tokens']:10.0f} {s['cache_hits']:7.2f} "
                         f"{fmt_num(s['elapsed']):>9s}")
            lines.append(f"  {'':12s} stop reasons: {s['stop_reasons']}")
        lines.append("")
    write(f"{LOG_DIR}/Q8_tot_results.txt", lines)


def method_rows(task, part1_rows, tot, tokk):
    """All methods of one benchmark -> list of rows {model, label, score, letter, calls, prompt, output, elapsed}."""
    kmax = max(p1.KS[task])
    p1_methods = [("io", "IO"), ("cot", "CoT"), ("cotsc", f"CoT-SC k={kmax}"), ("cotsc_tokmatch", "CoT-SC tok-matched")]
    tot_methods = ([(f"tot_b{b}", f"ToT b={b}") for b in G24_RUNS] if task == "game24"
                   else [("tot_dfs", "ToT DFS"), ("tot_nobacktrack", "ToT no-backtrack")])
    rows = []
    for model in MODELS:
        for method, label in p1_methods:
            r = part1_rows.get((model, task, method))
            if method == "cotsc_tokmatch":
                k = (r or {}).get("k") or tokk.get(model, {}).get(task)
                label = f"CoT-SC tok-matched k={k}" if k else label
            if r is None:
                rows.append({"model": model, "method": method, "label": label, "missing": True})
                continue
            rows.append({"model": model, "method": method, "label": label, "score": r["main_score"],
                         "letter": r.get("letter_score"), "calls": r["calls_per_instance"],
                         "prompt": r["prompt_tokens_per_instance"], "output": r["output_tokens_per_instance"],
                         "elapsed": r["elapsed_s"], "source": "Part 1 (mean over seeds)"})
        for method, label in tot_methods:
            if (model, task, method) not in tot:
                rows.append({"model": model, "method": method, "label": label, "missing": True})
                continue
            s = tot[(model, task, method)][1]
            rows.append({"model": model, "method": method, "label": label,
                         "score": s["acc"] if task == "game24" else s["word"],
                         "letter": None if task == "game24" else s["letter"], "calls": s["calls"],
                         "prompt": s["prompt_tokens"], "output": s["output_tokens"], "elapsed": s["elapsed"],
                         "source": "Part 2 (seed 1234)"})
    for r in rows:
        if not r.get("missing"):
            r["total"] = r["prompt"] + r["output"]
    return rows


def q8_all_methods(part1_rows, tot, tokk):
    lines = ["Q8 - all methods, TEST sets. Part 1 (IO, CoT, CoT-SC) = mean over 3 seeds; ToT = one run (seed 1234).",
             "Cost per instance: calls (Part 1: one call = one sample; ToT: real model calls), prompt / output /",
             "total tokens (prompt counted per generated sample); elapsed = seconds for the whole run.", ""]
    tables = {}
    for task, title in [("game24", "Game of 24 (100 puzzles) - score = accuracy %"),
                        ("mini_crosswords", "Mini Crosswords (20 games) - letter % and word %")]:
        rows = method_rows(task, part1_rows, tot, tokk)
        tables[task] = rows
        lines.append(f"=== {title} ===")
        score_hdr = f"{'acc%':>6s}" if task == "game24" else f"{'letter%':>7s} {'word%':>6s}"
        lines.append(f"{'model':24s} {'method':26s} {score_hdr} {'calls':>7s} {'prompt_tok':>11s} "
                     f"{'output_tok':>11s} {'total_tok':>11s} {'elapsed_s':>10s}")
        for r in rows:
            if r.get("missing"):
                lines.append(f"{MODEL_NAMES[r['model']]:24s} {r['label']:26s} (not run)")
                continue
            sc = (f"{fmt_pct(r['score']):>6s}" if task == "game24"
                  else f"{fmt_pct(r['letter']):>7s} {fmt_pct(r['score']):>6s}")
            lines.append(f"{MODEL_NAMES[r['model']]:24s} {r['label']:26s} {sc} {r['calls']:7.2f} {r['prompt']:11.0f} "
                         f"{r['output']:11.0f} {r['total']:11.0f} {fmt_num(r['elapsed']):>10s}")
        lines.append("")
    write(f"{LOG_DIR}/Q8_all_methods_cost.txt", lines)
    return tables


# ================================================================ figures
MARKERS = {"io": "o", "cot": "s", "cotsc": "^", "cotsc_tokmatch": "v", "tot_b1": "P", "tot_b3": "X",
           "tot_b5": "D", "tot_dfs": "D", "tot_nobacktrack": "P"}
SHORT = {"io": "IO", "cot": "CoT", "cotsc": "CoT-SC", "cotsc_tokmatch": "CoT-SC tm", "tot_b1": "ToT b1",
         "tot_b3": "ToT b3", "tot_b5": "ToT b5", "tot_dfs": "ToT DFS", "tot_nobacktrack": "ToT no-bt"}


def _style(ax):
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    for side in ["left", "bottom"]:
        ax.spines[side].set_color("#9c9c9c")
    ax.tick_params(colors="#444444", labelsize=8)
    ax.grid(alpha=0.25, linewidth=0.6)


def _scatter(ax, rows, key, ylabel):
    pts = [r for r in rows if not r.get("missing") and r.get(key) is not None]
    yrange = max([100 * r[key] for r in pts] + [1])
    placed = []  # (log10 x, y, level) of labels already placed: nearby points get stacked labels (deterministic)
    for r in pts:
        x, y = r["total"], 100 * r[key]
        ax.scatter(x, y, s=55, marker=MARKERS[r["method"]], color=COLORS[r["model"]],
                   edgecolor="white", linewidth=1.5, zorder=3)
        lx = math.log10(x)
        taken = {lv for px, py, lv in placed if abs(lx - px) < 0.25 and abs(y - py) < 0.05 * yrange}
        level = next(lv for lv in range(len(placed) + 1) if lv not in taken)
        placed.append((lx, y, level))
        ax.annotate(SHORT[r["method"]], (x, y), xytext=(5, 4 + 9 * level), textcoords="offset points",
                    fontsize=7, color="#333333")
    ax.set_xscale("log")
    ax.set_xlabel("total tokens per instance (prompt + output, log scale)", fontsize=9)
    ax.set_ylabel(ylabel, fontsize=9)
    _style(ax)


def _legend(fig, rows):
    methods = []
    for r in rows:
        if r["method"] not in methods and not r.get("missing"):
            methods.append(r["method"])
    handles = [Line2D([], [], marker="o", linestyle="", color=COLORS[m], markersize=8, label=MODEL_NAMES[m])
               for m in MODELS]
    handles += [Line2D([], [], marker=MARKERS[m], linestyle="", color="#777777", markersize=7, label=SHORT[m])
                for m in methods]
    fig.legend(handles=handles, loc="lower center", ncol=min(len(handles), 6), fontsize=8, frameon=False)


def q8_figures(tables):
    rows = tables["game24"]
    fig, ax = plt.subplots(figsize=(7.5, 5))
    _scatter(ax, rows, "score", "accuracy (%)")
    ax.set_title("Q8: Game of 24 - accuracy vs tokens per instance", fontsize=11)
    _legend(fig, rows)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(f"{FIG_DIR}/Q8_game24_accuracy_vs_tokens.png", dpi=150)
    plt.close(fig)

    rows = tables["mini_crosswords"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    _scatter(axes[0], rows, "score", "word accuracy (%)")
    axes[0].set_title("word accuracy", fontsize=10)
    _scatter(axes[1], rows, "letter", "letter accuracy (%)")
    axes[1].set_title("letter accuracy", fontsize=10)
    fig.suptitle("Q8: Mini Crosswords - accuracy vs tokens per instance", fontsize=11)
    _legend(fig, rows)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(f"{FIG_DIR}/Q8_crosswords_accuracy_vs_tokens.png", dpi=150)
    plt.close(fig)
    print(f"wrote {FIG_DIR}/Q8_game24_accuracy_vs_tokens.png, {FIG_DIR}/Q8_crosswords_accuracy_vs_tokens.png")


def q17_figure(tot):
    fig, ax = plt.subplots(figsize=(7.5, 5))
    any_line = False
    for model in MODELS:
        pts = [(b, tot[(model, "game24", f"tot_b{b}")][1]) for b in G24_RUNS if (model, "game24", f"tot_b{b}") in tot]
        if not pts:
            continue
        any_line = True
        x = [s["total_tokens"] for _, s in pts]
        ax.plot(x, [100 * s["acc"] for _, s in pts], marker="o", linewidth=2, markersize=8, color=COLORS[model],
                label=f"{MODEL_NAMES[model]} accuracy (top answer)")
        ax.plot(x, [100 * s["oracle"] for _, s in pts], marker="s", linewidth=2, markersize=7, linestyle="--",
                color=COLORS[model], alpha=0.7, label=f"{MODEL_NAMES[model]} oracle (any of b)")
        for (b, s), xi in zip(pts, x):
            ax.annotate(f"b={b}", (xi, 100 * max(s["acc"], s["oracle"])), xytext=(4, 6),
                        textcoords="offset points", fontsize=8, color="#333333")
    if not any_line:
        plt.close(fig)
        skip("Q17 figure: no Game24 ToT runs")
        return
    ax.set_xlim(left=0)
    ax.set_xlabel("total tokens per instance (prompt + output)", fontsize=9)
    ax.set_ylabel("accuracy (%)", fontsize=9)
    ax.set_ylim(bottom=-0.5)
    ax.set_title("Q17: Game of 24 ToT breadth b = 1, 3, 5 - accuracy vs cost", fontsize=11)
    ax.legend(fontsize=8, frameon=False)
    _style(ax)
    fig.tight_layout()
    fig.savefig(f"{FIG_DIR}/Q17_game24_breadth_accuracy_vs_cost.png", dpi=150)
    plt.close(fig)
    print(f"wrote {FIG_DIR}/Q17_game24_breadth_accuracy_vs_cost.png")


# ================================================================ Q17 / Q18 text
def q17_ablations(tot):
    lines = ["Q17 - ablations (TEST sets, ToT, seed 1234). Tokens = prompt + output per instance.", "",
             "--- Breadth: Game of 24 BFS with b = 1, 3, 5 ---",
             f"{'model':24s} {'b':>2s} {'acc%':>6s} {'oracle%':>8s} {'no_final%':>10s} {'calls':>7s} "
             f"{'tokens':>9s} {'x b=1':>6s} {'elapsed_s':>10s}"]
    for model in MODELS:
        base = tot.get((model, "game24", "tot_b1"))
        for b in G24_RUNS:
            key = (model, "game24", f"tot_b{b}")
            if key not in tot:
                lines.append(f"{MODEL_NAMES[model]:24s} {b:2d} (run missing)")
                continue
            s = tot[key][1]
            rel = f"{s['total_tokens'] / base[1]['total_tokens']:6.2f}" if base else "   n/a"
            lines.append(f"{MODEL_NAMES[model]:24s} {b:2d} {fmt_pct(s['acc']):>6s} {fmt_pct(s['oracle']):>8s} "
                         f"{fmt_pct(s['no_final']):>10s} {s['calls']:7.2f} {s['total_tokens']:9.0f} {rel} "
                         f"{fmt_num(s['elapsed']):>10s}")
    lines += ["", "--- Backtracking: Mini Crosswords DFS (backtracking, max 3 candidates per state, 100 visited states)",
              "    vs no-backtrack (1 candidate per state, stop at the first pruned or dead-end state) ---",
              f"{'model':24s} {'setting':12s} {'letter%':>7s} {'word%':>6s} {'game%':>6s} {'or_word%':>8s} "
              f"{'visited':>7s} {'max_fill':>8s} {'calls':>7s} {'tokens':>9s} {'elapsed_s':>10s}"]
    for model in MODELS:
        for name in CW_RUNS:
            key = (model, "mini_crosswords", f"tot_{name}")
            if key not in tot:
                lines.append(f"{MODEL_NAMES[model]:24s} {name:12s} (run missing)")
                continue
            s = tot[key][1]
            lines.append(f"{MODEL_NAMES[model]:24s} {name:12s} {fmt_pct(s['letter']):>7s} {fmt_pct(s['word']):>6s} "
                         f"{fmt_pct(s['game']):>6s} {fmt_pct(s['oracle_word']):>8s} {s['num_visited']:7.1f} "
                         f"{s['max_filled_words']:8.1f} {s['calls']:7.2f} {s['total_tokens']:9.0f} "
                         f"{fmt_num(s['elapsed']):>10s}")
        a, b = tot.get((model, "mini_crosswords", "tot_dfs")), tot.get((model, "mini_crosswords", "tot_nobacktrack"))
        if a and b:
            lines.append(f"{'':24s} DFS / no-backtrack: tokens x{a[1]['total_tokens'] / b[1]['total_tokens']:.1f}, "
                         f"word {100 * (a[1]['word'] - b[1]['word']):+.1f} pts, "
                         f"letter {100 * (a[1]['letter'] - b[1]['letter']):+.1f} pts")
    write(f"{LOG_DIR}/Q17_ablations.txt", lines)


def q18_compare(tables, tokk):
    lines = ["Q18 - ToT vs CoT-SC with a token-matched k (LOGS/token_matched_k.json).",
             "ToT = Game24 BFS b=5 / Crosswords DFS (seed 1234); CoT-SC = mean over seeds. Tokens per instance.",
             f"token-matched k: {json.dumps(tokk) if tokk else 'LOGS/token_matched_k.json missing'}", ""]
    for task, tot_method, score_name in [("game24", "tot_b5", "acc%"), ("mini_crosswords", "tot_dfs", "word% / letter%")]:
        lines.append(f"=== {task} ({score_name}) ===")
        rows = {(r["model"], r["method"]): r for r in tables[task]}
        for model in MODELS:
            lines.append(f"--- {MODEL_NAMES[model]} ---")
            for method in [tot_method, "cotsc_tokmatch", "cotsc"]:
                r = rows.get((model, method))
                if r is None or r.get("missing"):
                    lines.append(f"  {(r or {}).get('label', method):28s} not run" +
                                 (" (run CoT-SC with this k to fill the row)" if method == "cotsc_tokmatch" else ""))
                    continue
                sc = (fmt_pct(r["score"]) if task == "game24"
                      else f"{fmt_pct(r['score'])} / {fmt_pct(r['letter'])}")
                lines.append(f"  {r['label']:28s} score {sc}   tokens {r['total']:9.0f}   calls {r['calls']:7.2f}")
            t, c = rows.get((model, tot_method)), rows.get((model, "cotsc_tokmatch"))
            if t and c and not t.get("missing") and not c.get("missing"):
                lines.append(f"  -> ToT - token-matched CoT-SC: {100 * (t['score'] - c['score']):+.1f} pts at "
                             f"{t['total'] / c['total']:.2f}x the tokens")
        lines.append("")
    write(f"{LOG_DIR}/Q18_tot_vs_tokmatched_cotsc.txt", lines)


# ================================================================ Q15 crossword DFS traces
def consistent(board, gold):
    """All placed letters agree with the gold grid."""
    return all(c == "_" or c == g for c, g in zip(board, gold))


def board_rows(board):
    return "/".join(board[i * 5:(i + 1) * 5] for i in range(5))


def letters_consistent(letters, gold_word):
    return all(c == "_" or c.upper() == g for c, g in zip(letters, gold_word))


def analyze_game(recs, gold):
    """Walk one game's node log -> (trace lines, statistics)."""
    gold = gold.upper()
    gold_words = dict(zip(WORD_NAMES, board_to_words(list(gold))))
    boards = {0: "_" * 25}
    has_correct = {}  # node id -> a correct candidate was proposed at this node
    st = Counter()
    lines, last_depth, skips = [], 0, []

    def flush_skips():
        if skips:
            lines.append(f"      skipped (conflict / step limit): {', '.join(skips)}")
            skips.clear()

    for rec in recs:
        kind = rec.get("kind")
        if kind == "skip":
            skips.append(rec["thought"])
            continue
        flush_skips()
        if kind == "proposals":
            board = boards.get(rec["node_id"], "_" * 25)
            cands = rec.get("candidates") or []
            right = [f"{a}" for a, _ in cands if a.split(". ")[1].upper() == gold_words.get(a.split(". ")[0])]
            shown = ", ".join(f"{a} ({s:g})" for a, s in cands[:6]) + (f", ... ({len(cands)} total)" if len(cands) > 6 else "")
            lines.append(f"  [propose @ node {rec['node_id']}, depth {rec['depth']}] candidates: {shown or 'NONE'}")
            open_slots = [w for w, g in gold_words.items()
                          if "_" in board_to_words(list(board))[WORD_NAMES.index(w)]]
            has_correct[rec["node_id"]] = bool(right)
            if consistent(board, gold) and open_slots:
                st["proposals_on_gold_board"] += 1
                if right:
                    lines.append(f"      correct candidates proposed: {', '.join(right)}")
                else:
                    st["generator_miss"] += 1
                    lines.append("      GENERATOR MISS: no candidate equals a gold word (board still consistent with gold)")
            elif not consistent(board, gold):
                lines.append("      (board already contains a wrong letter)")
        elif kind == "state" and rec.get("depth", 0) > 0:
            boards[rec["node_id"]] = rec["board"]
            depth = rec["depth"]
            if st["visited"] and depth <= last_depth:
                st["backtracks"] += 1
                lines.append(f"  << BACKTRACK: back to node {rec['parent_id']} (depth {depth - 1}), next candidate")
            last_depth = depth
            st["visited"] += 1
            name, word = rec["thought"].split(". ")
            ok = word.upper() == gold_words[name]
            cons = consistent(rec["board"], gold)
            parent_cons = consistent(boards.get(rec["parent_id"], "_" * 25), gold)
            lines.append(f"  visit {rec.get('visit_index', '?')}: node {rec['node_id']} (parent {rec['parent_id']}, "
                         f"depth {depth}) {rec['thought']}  [score {rec.get('proposal_score')}]  "
                         f"gold {name}={gold_words[name]} -> {'CORRECT' if ok else 'wrong'}; "
                         f"board consistent with gold: {'yes' if cons else 'no'}")
            lines.append(f"      board {board_rows(rec['board'])}")
            evals = rec.get("eval_outputs") or []
            detail = cons or parent_cons or rec.get("pruned")  # full evaluator detail only where it matters
            brief = []
            for e in evals:
                st["label_" + e["label"]] += 1
                gw = gold_words[e["word"]]
                letters = e["input"].rsplit(": ", 1)[-1].split(" ")
                fits = letters_consistent(letters, gw)
                flag = ""
                if e["label"] == "impossible" and fits:
                    flag = "   <- EVALUATOR ERROR: letters fit the gold word but rated impossible"
                    st["eval_false_impossible"] += 1
                elif e["label"] in ("sure", "maybe") and not fits:
                    flag = "   <- evaluator missed a wrong letter"
                    st["eval_false_ok"] += 1
                if detail or flag:
                    lines.append(f"      eval {e['word']} \"{e['input']}\" -> {e['label']} (gold {gw}){flag}")
                    if flag or e["label"] == "impossible" or (cons and e["label"] == "unknown"):
                        lines.append(f"           output: {' '.join((e.get('output') or '').split())[:110]}")
                else:
                    brief.append(f"{e['word']}={e['label']}")
            if brief:
                lines.append(f"      evals: {', '.join(brief)}")
            if rec.get("pruned"):
                st["pruned"] += 1
                bad = [e["word"] for e in rec.get("eval_outputs") or [] if e["label"] == "impossible"]
                if ok and cons:
                    verdict = "WRONG PRUNE: the new word is the gold word and the board is consistent with gold"
                    st["correct_word_pruned"] += 1
                elif ok:
                    verdict = "pruning correct: the new word is the gold word, but the board already has wrong letters"
                else:
                    verdict = "pruning correct: the new word is wrong"
                lines.append(f"      -> PRUNED (impossible: {', '.join(bad)}); {verdict}")
            elif rec.get("complete"):
                lines.append("      -> all 10 words filled (branch ends)")
            else:
                note = ""
                if not ok and parent_cons:  # first deviation from the gold path
                    if has_correct.get(rec["parent_id"]):
                        st["wrong_word_kept"] += 1
                        note = "   <- wrong word kept although a correct candidate was proposed (evaluator did not prune)"
                    else:
                        note = "   <- wrong word kept (no correct candidate proposed: generator)"
                lines.append(f"      -> kept, expand{note}")
    flush_skips()
    return lines, st


def bottleneck(st):
    gen = st["generator_miss"]
    ev = st["correct_word_pruned"] + st["wrong_word_kept"]
    if gen == 0 and ev == 0:
        return "neither clearly (search budget / output choice)"
    return "generator" if gen > ev else "evaluator"


def q15_traces(tot):
    lines = ["Q15 - DFS traces of Mini Crosswords games (ToT DFS, TEST set, seed 1234), from nodes.jsonl.",
             "Per step: proposed candidates (CORRECT = equals the gold word of that slot), the visited state, each",
             "evaluator call (clue with the current letters -> label; compared with the gold word), and whether the",
             "state was pruned, kept or ended. A BACKTRACK line marks a return to an earlier state.",
             "Bottleneck (auto): generator = on boards still consistent with gold no correct word was proposed;",
             "evaluator = a correct word was pruned, or (leaving a gold-consistent board) a wrong word was kept",
             "although a correct candidate had been proposed. Counted only where the search leaves the gold path,",
             "so later wrong words on an already wrong board are not blamed again. Evaluator details are printed",
             "for gold-consistent and pruned states; other states show only the labels. Counts / verdict = auto.", ""]
    for model in MODELS:
        key = (model, "mini_crosswords", "tot_dfs")
        if key not in tot:
            lines.append(f"=== {MODEL_NAMES[model]}: DFS run missing ===\n")
            continue
        run = tot[key][0]
        nodes = load_nodes(run)
        if nodes is None:
            skip(f"{run['dir']}: no nodes.jsonl (Q15)")
            continue
        games = []
        for p in run["preds"]:
            iid = str(p["native_id"])
            tl, st = analyze_game(nodes.get(iid, []), p["label"])
            games.append((iid, p, tl, st))
        # prefer games with backtracking, then games where a correct word was pruned, then ~20 visited states
        games.sort(key=lambda g: (g[3]["backtracks"] == 0, g[3]["correct_word_pruned"] == 0,
                                  abs(g[3]["visited"] - 12), int(g[0])))
        lines.append(f"=== {MODEL_NAMES[model]} ===")
        tot_st = Counter()
        for _, _, _, st in games:
            tot_st.update(st)
        lines.append(f"All {len(games)} games: visited {tot_st['visited']}, backtracks {tot_st['backtracks']}, "
                     f"pruned {tot_st['pruned']}, correct word pruned {tot_st['correct_word_pruned']}, wrong word kept "
                     f"{tot_st['wrong_word_kept']}, generator misses {tot_st['generator_miss']} / "
                     f"{tot_st['proposals_on_gold_board']} proposal steps on gold-consistent boards, evaluator calls: "
                     f"{tot_st['eval_false_impossible']} false 'impossible', {tot_st['eval_false_ok']} missed wrong letters")
        lines.append("Evaluator labels over all games: " + ", ".join(
            f"{k[6:]}: {v}" for k, v in sorted(tot_st.items()) if k.startswith("label_")))
        lines.append(f"Bottleneck over all games (auto): {bottleneck(tot_st)}")
        lines.append("")
        for iid, p, tl, st in games[:2]:
            m = p["metrics"]
            gold = p["label"]
            lines.append(f"--- game {iid} (gold {board_rows(gold)}) ---")
            lines.append(f"visited {st['visited']}, backtracks {st['backtracks']}, pruned {st['pruned']}, stop: "
                         f"{m.get('stop_reason')}; output {board_rows(m.get('extracted') or '_' * 25)} -> letter "
                         f"{100 * m['letter']:.0f}% word {100 * m['word']:.0f}%; oracle word {100 * m.get('oracle_word', 0):.0f}%")
            lines += tl
            lines.append(f"  SUMMARY game {iid}: correct word pruned {st['correct_word_pruned']}, wrong word kept "
                         f"{st['wrong_word_kept']}, generator misses {st['generator_miss']} / "
                         f"{st['proposals_on_gold_board']}, false 'impossible' {st['eval_false_impossible']}, "
                         f"missed wrong letters {st['eval_false_ok']}; labels " + ", ".join(
                             f"{k[6:]} {v}" for k, v in sorted(st.items()) if k.startswith("label_")) +
                         f" -> bottleneck (auto): {bottleneck(st)}")
            lines.append("")
    write(f"{LOG_DIR}/Q15_dfs_traces.txt", lines)


# ================================================================ Q14 Game24 failure labels
NUM = r"\d+(?:\.\d+)?"
STEP_RE = re.compile(rf"^({NUM})\s*([-+*/×÷xX])\s*({NUM})\s*=\s*(-?{NUM})")
ENUM_RE = re.compile(r"^\s*(?:[-*•]\s*)?(?:step\s*\d+\s*[:.)]\s*|\d+[.)]\s+)?", re.IGNORECASE)
LEFT_RE = re.compile(r"left\s*:\s*([^)]*)")
ANSWER_RE = re.compile(r"\banswer\s*:", re.IGNORECASE)
L_NO_ANSWER = "no final answer / formatting failure"
L_NUMBER = "invents/reuses a number"
L_ARITH = "arithmetic error"
L_EVAL = "evaluator error"
L_OTHER = "right numbers, expression is not 24"


def frac(s):
    try:
        return Fraction(s)
    except (ValueError, ZeroDivisionError, TypeError):
        return None


def apply_op(a, op, b):
    if op == "+":
        return a + b
    if op == "-":
        return a - b
    if op in "*×xX":
        return a * b
    if op in "/÷":
        return a / b if b != 0 else None
    return None


@lru_cache(maxsize=None)
def _reach(nums):
    if len(nums) == 1:
        return nums[0] == 24
    for i in range(len(nums)):
        for j in range(len(nums)):
            if i == j:
                continue
            rest = [nums[k] for k in range(len(nums)) if k not in (i, j)]
            for op in "+-*/":
                v = apply_op(nums[i], op, nums[j])
                if v is not None and _reach(tuple(sorted(rest + [v]))):
                    return True
    return False


def can_reach_24(numbers_text):
    """True / False if the numbers can reach 24 with + - * / (each used once); None if not parsable."""
    nums = [frac(x) for x in re.findall(NUM, numbers_text or "")]
    if not nums or any(n is None for n in nums) or len(nums) > 4:
        return None
    return _reach(tuple(sorted(nums)))


def parse_steps(text):
    """First attempt: at most 3 step lines 'a op b = c (left: ...)' before the first 'Answer:' line
    (markdown / numbering removed). A Game24 solution has exactly 3 steps; later step lines are a new attempt."""
    steps = []
    for line in (text or "").split("\n"):
        if ANSWER_RE.search(line.replace("**", "")):
            break
        s = ENUM_RE.sub("", line.replace("**", "").replace("`", ""), count=1).strip()
        m = STEP_RE.match(s)
        if not m:
            continue
        left = LEFT_RE.search(s)
        steps.append({"a": m.group(1), "op": m.group(2), "b": m.group(3), "c": m.group(4),
                      "left": re.findall(NUM, left.group(1)) if left else None, "line": s})
        if len(steps) == 3:
            break
    return steps


def check_step(step, avail):
    """One step against the available numbers -> (errors, numbers available afterwards)."""
    errs = []
    a, b, c = frac(step["a"]), frac(step["b"]), frac(step["c"])
    need = Counter([a, b])
    if any(avail[x] < n for x, n in need.items()):
        errs.append((L_NUMBER, f"uses {step['a']} {step['b']} but only "
                               f"{' '.join(f'{float(x):g}' for x in sorted(avail.elements()))} are available"))
    v = apply_op(a, step["op"], b)
    if v is None or c is None or abs(float(v) - float(c)) > 0.01:
        errs.append((L_ARITH, f"{step['a']} {step['op']} {step['b']} = {float(v) if v is not None else 'undefined':g}"
                              f" != {step['c']}" if v is not None else f"{step['a']} {step['op']} {step['b']} undefined"))
    after = avail - need
    after[c] += 1
    if step["left"] is not None:
        left = Counter(frac(x) for x in step["left"])
        if left != after and not any(e[0] == L_NUMBER for e in errs):
            errs.append((L_NUMBER, f"left list {' '.join(step['left'])} != remaining "
                                   f"{' '.join(f'{float(x):g}' for x in sorted(after.elements()))}"))
        after = left  # follow the model's own state, so one error is not counted again later
    return errs, after


def eval_expr(expr):
    def ev(node):
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return Fraction(str(node.value))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return -ev(node.operand)
        if isinstance(node, ast.BinOp):
            a, b = ev(node.left), ev(node.right)
            op = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/"}.get(type(node.op))
            r = apply_op(a, op, b) if op else None
            if r is None:
                raise ValueError
            return r
        raise ValueError
    try:
        return ev(ast.parse(expr.split("=")[0].replace("×", "*").replace("÷", "/").strip(), mode="eval").body)
    except (SyntaxError, ValueError, TypeError, ZeroDivisionError, RecursionError):
        return None


def final_expr_label(puzzle, expr):
    """Wrong final expression -> (label, detail)."""
    body = expr.split("=")[0]
    if sorted(re.findall(r"\d+", body)) != sorted(re.findall(r"\d+", puzzle)):
        return L_NUMBER, f"final expression uses {' '.join(sorted(re.findall(r'[0-9]+', body), key=int))}, puzzle is {puzzle}"
    v = eval_expr(expr)
    if v is None:
        return L_NO_ANSWER, f"final expression not parsable: {expr!r}"
    if "24" in expr.split("=", 1)[-1] and "=" in expr:
        return L_ARITH, f"final expression = {float(v):g}, claimed 24"
    return L_OTHER, f"final expression = {float(v):g}"


def label_output(puzzle, text, truncated=False):
    """IO / CoT output -> dict(primary, labels, first_error_step, details)."""
    expr = extract_24_answer(text, puzzle)
    steps = parse_steps(text)
    avail = Counter(frac(x) for x in puzzle.split())
    labels, first_step = [], None
    for i, st in enumerate(steps, 1):
        errs, avail = check_step(st, avail)
        for lab, det in errs:
            labels.append((lab, f"step {i}: {det}"))
        if errs and first_step is None:
            first_step = i
    if expr is None:
        primary = L_NO_ANSWER
        labels.insert(0, (L_NO_ANSWER, "no 'Answer:' expression" + (" (output hit max tokens)" if truncated else "")))
    else:
        lab, det = final_expr_label(puzzle, expr)
        labels.append((lab, det))
        primary = labels[0][0]
    return {"primary": primary, "labels": labels, "first_error_step": first_step, "n_steps": len(steps), "expr": expr}


def cot_step_bucket(lab):
    if lab["first_error_step"] is not None:
        return f"step {lab['first_error_step']}"
    if lab["n_steps"] == 0:
        return "no step lines"
    return "no step error (final answer / expression)"


def part1_failures(runs, model, method):
    """All failed puzzles of one Part 1 method (all seeds) -> list of dicts (seed, puzzle, text, label...)."""
    out = []
    for seed, r in sorted(runs.get((model, "game24", method), {}).items()):
        for p in r["preds"]:
            puzzle = p["label"]
            texts = [r["prefix"] + o["continuation"] for o in p["model_output"]]
            toks = [o.get("num_tokens", 0) for o in p["model_output"]]
            if method == "cotsc":
                winner = majority_vote_24(texts, puzzle)
                if check_24(puzzle, winner):
                    continue
                idx = next((i for i, t in enumerate(texts)
                            if normalize_24_expr(extract_24_answer(t, puzzle)) == winner), 0) if winner else 0
                votes = Counter(normalize_24_expr(extract_24_answer(t, puzzle)) for t in texts)
                extra = (f"vote winner {winner!r} ({votes.get(winner, 0)}/{len(texts)} votes); "
                         f"any sample correct: {any(score_24_output(puzzle, t)['correct'] for t in texts)}")
            else:
                if score_24_output(puzzle, texts[0])["correct"]:
                    continue
                idx, extra = 0, ""
            lab = label_output(puzzle, texts[idx], truncated=toks[idx] >= r["max_tokens"])
            out.append({"seed": seed, "puzzle": puzzle, "doc": p["doc_id"], "text": texts[idx], "lab": lab,
                        "extra": extra})
    return out


def tot_failures(run):
    """Failed puzzles of a Game24 ToT run -> kept path from the node log + automatic labels."""
    nodes = load_nodes(run)
    if nodes is None:
        skip(f"{run['dir']}: no nodes.jsonl (Q14 ToT)")
        return [], Counter()
    out, eval_stats = [], Counter()
    for p in run["preds"]:
        puzzle, text = p["label"], p["model_output"][0]["continuation"]
        recs = nodes.get(str(p["native_id"]), [])
        by_id = {n["node_id"]: n for n in recs}
        # evaluator check over every evaluated state of this puzzle
        for n in recs:
            if n.get("kind") == "step" and n.get("eval_labels"):
                reach = can_reach_24(n.get("current_numbers"))
                if reach is False and "sure" in n["eval_labels"]:
                    eval_stats["dead_end_rated_sure"] += 1
                if reach is True and all(l in ("impossible", "unknown") for l in n["eval_labels"]):
                    eval_stats["solvable_rated_impossible"] += 1
                eval_stats["evaluated_states"] += 1
            if n.get("kind") == "final" and n.get("eval_labels"):
                if check_24(puzzle, extract_24_answer(n["state"], puzzle)) and "impossible" in n["eval_labels"]:
                    eval_stats["correct_final_rated_impossible"] += 1
        if score_24_output(puzzle, text)["correct"]:
            continue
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
        path.reverse()
        labels, plines = [], []
        avail = Counter(frac(x) for x in puzzle.split())
        for n in path[1:]:
            reach = can_reach_24(n.get("current_numbers")) if n["kind"] == "step" else None
            note = []
            if n["kind"] == "step":
                steps = parse_steps(n["thought"])
                if steps:
                    errs, avail = check_step(steps[0], avail)
                    for lab, det in errs:
                        labels.append((lab, f"step {n['depth']}: {det}"))
                        note.append(lab)
                if reach is False and "sure" in (n.get("eval_labels") or []):
                    labels.append((L_EVAL, f"step {n['depth']}: dead end ({n['current_numbers']}) rated sure"))
                    note.append("dead end rated sure")
            else:
                expr = extract_24_answer(n["state"], puzzle)
                if expr is None:
                    labels.append((L_NO_ANSWER, "final step wrote no 'Answer:' expression"))
                else:
                    lab, det = final_expr_label(puzzle, expr)
                    labels.append((lab, det))
            plines.append(f"step {n['depth']} [{n['kind']}] {n['thought'].strip()[:200]!s}"
                          f"   | left: {n.get('current_numbers')} reachable: {reach}"
                          f" | eval {n.get('eval_labels')} value {n.get('value')}"
                          + (f"   <- {', '.join(note)}" if note else ""))
        if not finals:
            depth = path[-1]["depth"] if path else 0
            labels.append((L_NO_ANSWER, f"search never reached 24 (best kept path ends at step {depth}, left: "
                                        f"{path[-1].get('current_numbers') if path else puzzle})"))
        order = [L_NUMBER, L_ARITH, L_EVAL, L_NO_ANSWER, L_OTHER]
        primary = min((l for l, _ in labels), key=order.index) if labels else L_OTHER
        out.append({"seed": 1234, "puzzle": puzzle, "doc": p["doc_id"], "text": "\n".join(plines) or "(root only)",
                    "lab": {"primary": primary, "labels": labels, "first_error_step": None}, "extra":
                    f"{len(finals)} kept final answer(s)"})
    return out, eval_stats


def pick_examples(fails, n=3):
    """Deterministic: prefer failures with different primary labels, then document order (EXAMPLE_SEED)."""
    pool = [f for f in fails if f["seed"] == EXAMPLE_SEED] or fails
    chosen, seen = [], set()
    for f in pool:
        if f["lab"]["primary"] not in seen:
            chosen.append(f)
            seen.add(f["lab"]["primary"])
        if len(chosen) == n:
            return chosen
    for f in pool:
        if f not in chosen:
            chosen.append(f)
        if len(chosen) == n:
            break
    return chosen


def q14_failures(runs, tot):
    lines = ["Q14 - Game of 24 failures (TEST set). Labels are AUTOMATIC (auto) and only a starting point:",
             f"  '{L_NUMBER}'  = a step uses a number that is not available, or its 'left:' list is wrong",
             "                              (final expression: numbers differ from the puzzle);",
             f"  '{L_ARITH}'         = a op b != c inside a step (or the final expression is claimed = 24 but is not);",
             f"  '{L_NO_ANSWER}' = no 'Answer:' expression (ToT: the search never reached 24);",
             f"  '{L_EVAL}'          = ToT only: a kept state rated 'sure' is a dead end (checked by brute force),",
             "                              or a correct final answer was rated 'impossible';",
             f"  '{L_OTHER}' = no error found in the step lines, the expression uses the puzzle numbers but is not 24.",
             "Steps checked = the first attempt (first 3 step lines before 'Answer:'); for CoT the first error step",
             "(1, 2 or 3) is counted over all failures; 'no step error' = the error is only in the final expression.",
             "Counts: IO / CoT / CoT-SC over all 3 seeds (CoT-SC: the sample that produced the vote winner);",
             f"ToT b=5 over its single run. Examples from seed {EXAMPLE_SEED}. CoT-SC 'failed' = the voted answer is wrong.", ""]
    for model in MODELS:
        lines.append(f"################ {MODEL_NAMES[model]} ################")
        for method, title in [("io", "IO"), ("cot", "CoT"), ("cotsc", "CoT-SC (k=20)"), ("tot_b5", "ToT b=5")]:
            if method == "tot_b5":
                if (model, "game24", "tot_b5") not in tot:
                    lines.append(f"=== {title}: run missing ===\n")
                    continue
                fails, ev = tot_failures(tot[(model, "game24", "tot_b5")][0])
            else:
                if not runs.get((model, "game24", method)):
                    lines.append(f"=== {title}: run missing ===\n")
                    continue
                fails, ev = part1_failures(runs, model, method), None
            counts = Counter(f["lab"]["primary"] for f in fails)
            lines.append(f"=== {title}: {len(fails)} failures ===")
            lines.append("  primary label (auto): " + ", ".join(f"{k}: {v}" for k, v in counts.most_common()))
            if method == "cot":
                buckets = Counter(cot_step_bucket(f["lab"]) for f in fails)
                order = ["step 1", "step 2", "step 3", "no step error (final answer / expression)",
                         "no step lines"]
                lines.append("  CoT first error step (auto, all failures): " +
                             ", ".join(f"{b}: {buckets.get(b, 0)}" for b in order))
            if ev is not None:
                lines.append(f"  evaluator over all evaluated states ({ev['evaluated_states']}): dead end rated "
                             f"'sure' {ev['dead_end_rated_sure']}, solvable state with no sure/likely "
                             f"{ev['solvable_rated_impossible']}, correct final rated impossible "
                             f"{ev['correct_final_rated_impossible']}")
            for f in pick_examples(fails):
                lines.append(f"  --- seed {f['seed']} doc {f['doc']} puzzle {f['puzzle']}   "
                             f"label (auto): {f['lab']['primary']}" +
                             (f"   first error step: {cot_step_bucket(f['lab'])}" if method in ("cot", "cotsc") else ""))
                if f["extra"]:
                    lines.append(f"      {f['extra']}")
                for lab, det in f["lab"]["labels"][:6]:
                    lines.append(f"      auto: {lab} - {det}")
                lines.append("      " + ("kept path:" if method == "tot_b5" else "raw output:"))
                lines.append(indent(short(f["text"])))
            lines.append("")
    write(f"{LOG_DIR}/Q14_game24_failures.txt", lines)


# ================================================================ main
def main():
    os.makedirs(FIG_DIR, exist_ok=True)
    os.makedirs(LOG_DIR, exist_ok=True)
    tokk = {}
    if os.path.exists(f"{LOG_DIR}/token_matched_k.json"):
        tokk = json.load(open(f"{LOG_DIR}/token_matched_k.json", encoding="utf-8"))
    else:
        skip(f"{LOG_DIR}/token_matched_k.json missing (run compute_token_matched_k.py)")
    tot = load_all_tot()
    runs, part1_rows = load_part1()
    q8_tot_results(tot)
    tables = q8_all_methods(part1_rows, tot, tokk)
    q8_figures(tables)
    q17_figure(tot)
    q17_ablations(tot)
    q18_compare(tables, tokk)
    q15_traces(tot)
    q14_failures(runs, tot)
    if MESSAGES:
        print("\nSkipped:\n  " + "\n  ".join(MESSAGES))


if __name__ == "__main__":
    main()
