# Student ID: 343078025
# Name: Eylül Keskin
# CENG467 HW1 - Part 1 analysis: tables and plots for Q4, Q5, Q6 and the Part 1 rows of Q8.
#
# Reads the OLMES outputs in workspace/part1/<model>/seed<seed>/ (one OLMES call per model+seed, 6 tasks each)
# and writes:
#   FIGURES/Q4_game24_cotsc_acc_vs_k.png       accuracy vs k (mean +/- std over seeds), per model
#   FIGURES/Q4_crosswords_cotsc_vs_k.png       letter / word / game accuracy vs k, per model
#   LOGS/Q5_part1_results.txt                  mean +/- std over the 3 seeds for every setting
#   LOGS/Q6_extraction_failures.txt            extraction failures, split into truncation vs. true failures
#   LOGS/Q8_part1_cost.txt                     calls, prompt/output tokens per instance, elapsed time
#   LOGS/part1_summary.csv                     machine-readable summary (used later for the accuracy-vs-tokens plot)
#
# If present, the token-matched CoT-SC runs in workspace/part1_tokmatch/<model>/<task>_k<k>/ (Q18) are added
# as method "cotsc_tokmatch" to LOGS/Q8_part1_cost.txt and LOGS/part1_summary.csv only (not to the k-curves).
#
# Run from the olmes folder with a Python that has matplotlib (Colab's default python3 is fine):
#   python3 hw1_tot/analyze_part1.py
# It needs no GPU and no OLMES import.

import csv
import glob
import json
import os
import re
import statistics
import sys
from collections import defaultdict
from datetime import datetime

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from hw1_tot.crosswords_checker import extract_crossword_board  # noqa: E402
from hw1_tot.game24_checker import extract_24_answer  # noqa: E402

ROOT = "workspace/part1"
ROOT_TOKMATCH = "workspace/part1_tokmatch"
FIG_DIR, LOG_DIR = "FIGURES", "LOGS"
MODELS = ["olmo", "qwen"]
MODEL_NAMES = {"olmo": "OLMo-2-0425-1B-Instruct", "qwen": "Qwen3-1.7B"}
METHODS = ["io", "cot", "cotsc"]
KS = {"game24": [1, 5, 10, 20], "mini_crosswords": [1, 5, 10]}
SCORES = {"game24": ["acc"], "mini_crosswords": ["letter", "word", "game"]}


def mean_std(values):
    values = [v for v in values if v is not None]
    if not values:
        return None, None
    return statistics.mean(values), (statistics.stdev(values) if len(values) > 1 else 0.0)


def fmt(values, pct=True):
    m, s = mean_std(values)
    if m is None:
        return "n/a"
    k = 100 if pct else 1
    return f"{m * k:.1f} ± {s * k:.1f}" if pct else f"{m:.1f} ± {s:.1f}"


# ---------------------------------------------------------------- loading
def parse_time(line):
    m = re.search(r"(\d{4}-\d\d-\d\d)[: ](\d\d:\d\d:\d\d),(\d+)", line)
    return datetime.strptime(f"{m.group(1)} {m.group(2)}", "%Y-%m-%d %H:%M:%S") if m else None


def task_elapsed(group_dir):
    """Elapsed seconds per task index, from 'Processing task' -> 'Saving metrics' lines of run.log."""
    starts, ends = [], {}
    log = os.path.join(group_dir, "run.log")
    if not os.path.exists(log):
        return {}
    for line in open(log, encoding="utf-8", errors="ignore"):
        if "**** Processing task:" in line:
            starts.append(parse_time(line))
        m = re.search(r"Saving metrics in .*task-(\d+)-", line)
        if m:
            ends[int(m.group(1))] = parse_time(line)
    return {i: (ends[i] - s).total_seconds() for i, s in enumerate(starts) if i in ends and s and ends[i]}


def load_group(group):
    """One OLMES output folder -> list of (task, method, run dict), one per task-*-metrics.json."""
    out = []
    elapsed = task_elapsed(group)
    for mf in sorted(glob.glob(f"{group}/task-*-metrics.json")):
        m = json.load(open(mf, encoding="utf-8"))
        cfg = m["task_config"]
        alias = cfg.get("metadata", {}).get("alias", m["task_name"])
        task, method = alias.rsplit("_", 1)
        idx = int(re.search(r"task-(\d+)-", mf).group(1))
        pf = mf.replace("metrics.json", "predictions.jsonl")
        preds = [json.loads(l) for l in open(pf, encoding="utf-8")] if os.path.exists(pf) else []
        out.append((task, method, {
            "metrics": m["metrics"],
            "preds": preds,
            "max_tokens": cfg["generation_kwargs"]["max_gen_toks"],
            "prefix": cfg.get("context_kwargs", {}).get("assistant_prefix", ""),
            "elapsed": elapsed.get(idx),
        }))
    return out


def load_runs():
    """runs[(model, task, method)][seed] = dict(metrics, predictions, max_tokens, prefix, elapsed)."""
    runs = defaultdict(dict)
    for model in MODELS:
        for group in sorted(glob.glob(f"{ROOT}/{model}/seed*")):
            seed = int(group.rsplit("seed", 1)[1])
            for task, method, run in load_group(group):
                runs[(model, task, method)][seed] = run
    return runs


def load_tokmatch_runs():
    """Token-matched CoT-SC (Q18): workspace/part1_tokmatch/<model>/<task>_k<k>/ (OLMES output folder,
    optionally with seed*/ subfolders) -> runs[(model, task, "cotsc_tokmatch")][seed]."""
    runs = defaultdict(dict)
    for model in MODELS:
        for run_dir in sorted(glob.glob(f"{ROOT_TOKMATCH}/{model}/*_k*")):
            m = re.match(r"(.+)_k(\d+)$", os.path.basename(run_dir))
            if not m:
                continue
            groups = sorted(glob.glob(f"{run_dir}/seed*")) or [run_dir]
            for group in groups:
                seed = int(group.rsplit("seed", 1)[1]) if os.path.basename(group).startswith("seed") else 0
                for task, _, run in load_group(group):
                    run["k"] = int(m.group(2))
                    runs[(model, task, "cotsc_tokmatch")][seed] = run
    return runs


# ---------------------------------------------------------------- Q5 table
def q5_table(runs, out):
    lines = ["Q5 - Part 1 results on the TEST sets: mean ± std over seeds (in %).",
             "Game of 24: accuracy (100 puzzles). Crosswords: letter / word / game accuracy (20 games).",
             "CoT-SC: majority vote; smaller k = first k samples of the k=20 (Game24) / k=10 (Crosswords) run.", ""]
    for task in ["game24", "mini_crosswords"]:
        lines.append(f"=== {task} ===")
        for model in MODELS:
            lines.append(f"--- {MODEL_NAMES[model]} ---")
            for method in METHODS:
                seeds = runs.get((model, task, method), {})
                if not seeds:
                    continue
                cols = [f"{s}={fmt([r['metrics'].get(s) for r in seeds.values()])}" for s in SCORES[task]]
                lines.append(f"  {method.upper():6s} (seeds {sorted(seeds)}): " + "  ".join(cols))
                if method == "cotsc":
                    for k in KS[task]:
                        cols = [f"{s}={fmt([r['metrics'].get(f'{s}_k{k}') for r in seeds.values()])}"
                                for s in SCORES[task]]
                        lines.append(f"      k={k:<3d}: " + "  ".join(cols))
                    extra = "any_correct" if task == "game24" else "sample_word"
                    vals = [r["metrics"].get(extra) for r in seeds.values()]
                    if any(v is not None for v in vals):
                        lines.append(f"      {extra} (oracle / avg single sample): {fmt(vals)}")
        lines.append("")
    open(out, "w", encoding="utf-8").write("\n".join(lines))
    print("\n".join(lines))


# ---------------------------------------------------------------- Q4 plots
def q4_plots(runs):
    # Game of 24: accuracy vs k
    plt.figure(figsize=(6, 4))
    for model in MODELS:
        seeds = runs.get((model, "game24", "cotsc"), {})
        if not seeds:
            continue
        ks, means, stds = [], [], []
        for k in KS["game24"]:
            m, s = mean_std([r["metrics"].get(f"acc_k{k}") for r in seeds.values()])
            if m is not None:
                ks.append(k); means.append(100 * m); stds.append(100 * s)
        plt.errorbar(ks, means, yerr=stds, marker="o", capsize=4, label=MODEL_NAMES[model])
        cot = mean_std([r["metrics"].get("acc") for r in runs.get((model, "game24", "cot"), {}).values()])[0]
        if cot is not None:
            plt.axhline(100 * cot, linestyle="--", linewidth=1, alpha=0.6,
                        color=plt.gca().lines[-1].get_color(), label=f"{MODEL_NAMES[model]} CoT")
    plt.xscale("log"); plt.xticks(KS["game24"], [str(k) for k in KS["game24"]])
    plt.xlabel("k (number of CoT samples)"); plt.ylabel("accuracy (%)")
    plt.title("Q4: Game of 24, CoT-SC accuracy vs k (mean ± std, 3 seeds)")
    plt.legend(fontsize=8); plt.grid(alpha=0.3); plt.tight_layout()
    plt.savefig(f"{FIG_DIR}/Q4_game24_cotsc_acc_vs_k.png", dpi=150); plt.close()

    # Crosswords: letter / word / game vs k
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    for ax, score in zip(axes, SCORES["mini_crosswords"]):
        for model in MODELS:
            seeds = runs.get((model, "mini_crosswords", "cotsc"), {})
            if not seeds:
                continue
            ks, means, stds = [], [], []
            for k in KS["mini_crosswords"]:
                m, s = mean_std([r["metrics"].get(f"{score}_k{k}") for r in seeds.values()])
                if m is not None:
                    ks.append(k); means.append(100 * m); stds.append(100 * s)
            ax.errorbar(ks, means, yerr=stds, marker="o", capsize=4, label=MODEL_NAMES[model])
        ax.set_xticks(KS["mini_crosswords"]); ax.set_xlabel("k"); ax.set_ylabel(f"{score} accuracy (%)")
        ax.set_title(score); ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.suptitle("Q4: Mini Crosswords, CoT-SC (per-cell vote) vs k (mean ± std, 3 seeds)")
    fig.tight_layout(); fig.savefig(f"{FIG_DIR}/Q4_crosswords_cotsc_vs_k.png", dpi=150); plt.close(fig)


# ---------------------------------------------------------------- Q6 extraction failures
def extracted(task, prefix, text, label=None):
    full = prefix + text
    return extract_24_answer(full, label) if task == "game24" else extract_crossword_board(full)


def q6_failures(runs, out):
    lines = ["Q6 - Answer-extraction failures per single sample (every generated output), test sets.",
             "truncated = no answer extracted AND the output hit max_new_tokens (the model never wrote an answer);",
             "true failure = no answer extracted although the output ended normally (extractor/format problem).", ""]
    for (model, task, method), seeds in sorted(runs.items()):
        n = trunc = true_fail = 0
        for r in seeds.values():
            for p in r["preds"]:
                for o in p["model_output"]:
                    n += 1
                    if extracted(task, r["prefix"], o["continuation"], p.get("label")) is None:
                        if o.get("num_tokens", 0) >= r["max_tokens"]:
                            trunc += 1
                        else:
                            true_fail += 1
        if n:
            lines.append(f"{MODEL_NAMES[model]:24s} {task:16s} {method:6s} samples={n:5d}  "
                         f"truncated={trunc:5d} ({100 * trunc / n:5.1f}%)  "
                         f"true_failures={true_fail:4d} ({100 * true_fail / n:5.1f}%)")
    open(out, "w", encoding="utf-8").write("\n".join(lines))
    print("\n".join(lines))


# ---------------------------------------------------------------- Q8 cost (Part 1 rows)
def cost_row(model, task, method, seeds):
    """Mean over seeds of calls / prompt / output tokens per instance, elapsed seconds (whole run) and the
    main score (Game24: acc, Crosswords: word; letter_score = Crosswords letter accuracy).
    Also used by analyze_part2.py."""
    calls, ptok, otok, elapsed, score, letter = [], [], [], [], [], []
    for r in seeds.values():
        if not r["preds"]:
            continue
        outs = [o for p in r["preds"] for o in p["model_output"]]
        n_inst = len(r["preds"])
        calls.append(len(outs) / n_inst)
        ptok.append(sum(o.get("context_tokens", 0) for o in outs) / n_inst)
        otok.append(sum(o.get("num_tokens", 0) for o in outs) / n_inst)
        if r["elapsed"] is not None:
            elapsed.append(r["elapsed"])
        score.append(r["metrics"].get("acc" if task == "game24" else "word"))
        if task != "game24":
            letter.append(r["metrics"].get("letter"))
    return {"model": model, "task": task, "method": method,
            "calls_per_instance": mean_std(calls)[0], "prompt_tokens_per_instance": mean_std(ptok)[0],
            "output_tokens_per_instance": mean_std(otok)[0], "elapsed_s": mean_std(elapsed)[0],
            "main_score": mean_std(score)[0], "letter_score": mean_std(letter)[0]}


def q8_cost(runs, out, csv_out):
    lines = ["Q8 (Part 1 rows) - cost per instance, mean over seeds. One model call = one generated sample.",
             "prompt tokens = full prompt length of every call (even if vLLM reused a cached prefix).",
             "cotsc_tokmatch = CoT-SC with the token-matched k of Q18 (calls = k).", ""]
    rows = []
    for (model, task, method), seeds in sorted(runs.items()):
        row = cost_row(model, task, method, seeds)
        rows.append(row)
        lines.append(f"{MODEL_NAMES[model]:24s} {task:16s} {method:14s} calls={row['calls_per_instance']:.1f}  "
                     f"prompt_tok={row['prompt_tokens_per_instance']:.0f}  "
                     f"output_tok={row['output_tokens_per_instance']:.0f}  "
                     f"elapsed={row['elapsed_s'] or 0:.0f}s")
    open(out, "w", encoding="utf-8").write("\n".join(lines))
    print("\n".join(lines))
    with open(csv_out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    os.makedirs(FIG_DIR, exist_ok=True)
    os.makedirs(LOG_DIR, exist_ok=True)
    runs = load_runs()
    print("loaded:", {k: sorted(v) for k, v in sorted(runs.items())}, "\n")
    tokmatch = load_tokmatch_runs()
    if tokmatch:
        print("loaded token-matched CoT-SC:", {k: sorted(v) for k, v in sorted(tokmatch.items())}, "\n")
    else:
        print(f"no token-matched CoT-SC runs in {ROOT_TOKMATCH}/ (skipped)\n")
    q5_table(runs, f"{LOG_DIR}/Q5_part1_results.txt")
    print()
    q4_plots(runs)
    q6_failures(runs, f"{LOG_DIR}/Q6_extraction_failures.txt")
    print()
    q8_cost({**runs, **tokmatch}, f"{LOG_DIR}/Q8_part1_cost.txt", f"{LOG_DIR}/part1_summary.csv")
    print("\nwrote FIGURES/Q4_*.png and LOGS/Q5_*, Q6_*, Q8_part1_cost.txt, part1_summary.csv")
