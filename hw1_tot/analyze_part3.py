# CENG467 HW1 - Eylül Keskin - 343078025
# CENG467 HW1 - Part 3 analysis (Policy of Thoughts): Q9, Q11, Q12.
#
# Reads the PoT runs workspace/part3/qwen/pot_update and pot_noupdate (written by pot_game24.py) and, for the
# SAME puzzles (matched by native doc id), the Part 1 Qwen seed-1234 CoT and CoT-SC (k=20) runs
# (workspace/part1/qwen/seed1234) and the Part 2 Qwen ToT runs b = 1, 3, 5 (workspace/part2/qwen/game24_tot_b*).
# Writes:
#   LOGS/Q9_pot_settings.txt               PoT hyperparameters, paper values next to ours
#   LOGS/Q11_pot_vs_tot_cotsc.txt          accuracy + cost table per method on the PoT puzzles
#   FIGURES/Q11_pot_accuracy_vs_tokens.png accuracy vs generated tokens per instance, one point per method
#   LOGS/Q12_pot_examples.txt              instances whose later-round outputs changed after the GRPO updates
#
# All Game24 scores are recomputed with the current checker (same function as Game24._process_results).
# Run from the olmes folder (no GPU, no OLMES import):  python3 hw1_tot/analyze_part3.py

import glob
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from hw1_tot import analyze_part1 as p1  # noqa: E402
from hw1_tot.game24_checker import check_24, majority_vote_24, score_24_output  # noqa: E402

PART3 = "workspace/part3/qwen"
PART1_GROUP = "workspace/part1/qwen/seed1234"
PART2 = "workspace/part2/qwen"
FIG_DIR, LOG_DIR = "FIGURES", "LOGS"
MODEL_NAME = "Qwen3-1.7B"
TOT_BS = [1, 3, 5]
PREFIX = "Steps:\n"
MESSAGES = []


def skip(msg):
    MESSAGES.append(msg)
    print("SKIP:", msg)


def write(path, lines):
    text = "\n".join(lines).rstrip() + "\n"
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    print(f"\n===== {path}\n{text}")


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def mean(values):
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


def fmt(x, nd=0):
    return "n/a" if x is None else f"{x:,.{nd}f}"


def indent(text, pad="        | "):
    return "\n".join(pad + l for l in (text or "").split("\n"))


def short(text, n=900):
    text = text or ""
    return text if len(text) <= n else text[: n * 2 // 3] + f"\n[... {len(text) - n} chars cut ...]\n" + text[-n // 3:]


# ================================================================ loading
def load_pot(name):
    d = f"{PART3}/{name}"
    mfs = glob.glob(f"{d}/task-*-metrics.json")
    if not mfs:
        skip(f"{d}: no metrics file (run pot_game24.py first)")
        return None
    m = json.load(open(mfs[0], encoding="utf-8"))
    preds = load_jsonl(mfs[0].replace("metrics.json", "predictions.jsonl"))
    rounds = {}
    if os.path.exists(f"{d}/rounds.jsonl"):
        for r in load_jsonl(f"{d}/rounds.jsonl"):
            rounds.setdefault(str(r["instance_id"]), []).append(r)
    return {"dir": d, "metrics": m["metrics"], "cost": m.get("cost", {}), "config": m.get("tot_config", {}),
            "preds": {p["native_id"]: p for p in preds}, "rounds": rounds}


def pot_row(name, run, ids):
    preds = [run["preds"][i] for i in ids]
    acc = mean([float(score_24_output(p["label"], PREFIX + p["model_output"][0]["continuation"])["correct"])
                for p in preds])
    g = lambda k: mean([p["metrics"].get(f"cost_{k}") for p in preds])  # noqa: E731
    return {"method": name, "acc": acc, "acc_round1": mean([p["metrics"].get("acc_round1") for p in preds]),
            "calls": g("gen_calls"), "prompt_tokens": g("prompt_tokens"), "output_tokens": g("output_tokens"),
            "train_fwd": g("train_forward_passes"), "train_bwd": g("train_backward_passes"),
            "train_tokens": g("train_tokens"), "elapsed": g("elapsed_seconds"),
            "elapsed_note": "measured per instance (HF generate + training, L4)"}


def part1_rows(ids):
    """CoT and CoT-SC (k=20) of the Part 1 Qwen seed-1234 run, restricted to the PoT puzzles."""
    if not os.path.isdir(PART1_GROUP):
        skip(f"{PART1_GROUP}: missing")
        return []
    rows = []
    for task, method, run in p1.load_group(PART1_GROUP):
        if task != "game24" or method not in ("cot", "cotsc"):
            continue
        by_id = {p["native_id"]: p for p in run["preds"]}
        missing = [i for i in ids if i not in by_id]
        if missing:
            skip(f"Part 1 {method}: puzzles {missing} not in the run")
            continue
        preds = [by_id[i] for i in ids]
        accs, anys, calls, ptok, otok = [], [], [], [], []
        for p in preds:
            outs = [run["prefix"] + o["continuation"] for o in p["model_output"]]
            if method == "cot":
                accs.append(float(score_24_output(p["label"], outs[0])["correct"]))
            else:
                accs.append(float(check_24(p["label"], majority_vote_24(outs, p["label"]))))
                anys.append(float(any(score_24_output(p["label"], o)["correct"] for o in outs)))
            calls.append(len(outs))
            ptok.append(sum(o.get("context_tokens", 0) for o in p["model_output"]))
            otok.append(sum(o.get("num_tokens", 0) for o in p["model_output"]))
        n_run = len(run["preds"])
        el = run["elapsed"] / n_run if run["elapsed"] else None
        name = "CoT" if method == "cot" else f"CoT-SC k={len(preds[0]['model_output'])} (majority)"
        rows.append({"method": name, "acc": mean(accs), "calls": mean(calls), "prompt_tokens": mean(ptok),
                     "output_tokens": mean(otok), "train_fwd": 0, "train_bwd": 0, "train_tokens": 0,
                     "elapsed": el, "elapsed_note": f"run time / {n_run} puzzles (vLLM batch)"})
        if method == "cotsc":
            rows.append({**rows[-1], "method": f"CoT-SC k={len(preds[0]['model_output'])} any_correct (oracle)",
                         "acc": mean(anys)})
    return rows


def tot_rows(ids):
    rows = []
    for b in TOT_BS:
        d = f"{PART2}/game24_tot_b{b}"
        mfs = glob.glob(f"{d}/task-*-metrics.json")
        if not mfs:
            skip(f"{d}: no metrics file")
            continue
        m = json.load(open(mfs[0], encoding="utf-8"))
        by_id = {p["native_id"]: p for p in load_jsonl(mfs[0].replace("metrics.json", "predictions.jsonl"))}
        missing = [i for i in ids if i not in by_id]
        if missing:
            skip(f"ToT b={b}: puzzles {missing} not in the run")
            continue
        preds = [by_id[i] for i in ids]
        g = lambda k: mean([p["metrics"].get(f"cost_{k}") for p in preds])  # noqa: E731
        el = m.get("cost", {}).get("elapsed_seconds")
        rows.append({"method": f"ToT b={b}",
                     "acc": mean([float(score_24_output(p["label"], p["model_output"][0]["continuation"])["correct"])
                                  for p in preds]),
                     "calls": g("calls"), "prompt_tokens": g("prompt_tokens"), "output_tokens": g("output_tokens"),
                     "train_fwd": 0, "train_bwd": 0, "train_tokens": 0,
                     "elapsed": el / m["num_instances"] if el else None,
                     "elapsed_note": f"run time / {m['num_instances']} puzzles (vLLM batch)"})
    return rows


# ================================================================ Q9
def q9_settings(upd, noupd, ids):
    cfg = upd["config"] if upd else (noupd["config"] if noupd else {})
    g = cfg.get
    paper = [  # (setting, paper value, ours, note)
        ("model", "Qwen3-4B", g("model"), "smallest Qwen3 used in Parts 1-2 (fits an L4 with LoRA training)"),
        ("search over thoughts", "MCTS, 20 simulations x width 3", f"{g('rounds')} rounds of plain sampling",
         "see below"),
        ("group size G (samples per update)", "3", g("group_size"), "see below"),
        ("LoRA rank r", "8", g("lora_r"), ""),
        ("LoRA alpha / dropout / targets", "-", f"{g('lora_alpha')} / {g('lora_dropout')} / {g('lora_targets')}", ""),
        ("learning rate", "1e-4", g("lr"), "AdamW, weight decay 0, fresh per puzzle"),
        ("GRPO epochs per update", "3", g("epochs"), "one optimizer step per epoch (grad accumulation)"),
        ("clip epsilon", "0.3", g("clip"), ""),
        ("KL coefficient beta", "0.02", g("kl_beta"), "k3 estimator against the base model (adapter off)"),
        ("adapter lifetime", "one puzzle", "one puzzle", "fresh adapter + optimizer per puzzle, then unloaded"),
    ]
    lines = ["Q9 - Policy of Thoughts (PoT) settings for Game of 24 (pot_game24.py).", "",
             f"Model: {g('model')}  dtype={g('dtype')}  backend={g('backend')}",
             f"Puzzles: first {len(ids)} puzzles of the {g('split')} split (rows 900-...), native ids {ids}",
             f"Runs: {PART3}/pot_update (GRPO updates) and {PART3}/pot_noupdate (--no-update ablation, same seeds)",
             "",
             f"{'setting':36s} {'paper':32s} {'ours':36s} note", "-" * 130]
    for s, pv, ov, note in paper:
        lines.append(f"{s:36s} {str(pv):32s} {str(ov):36s} {note}")
    lines += [
        "",
        "Other settings (ours):",
        f"  prompt: Part 1 CoT 5-shot prompt as one user message, Qwen3 thinking off, assistant prefill 'Steps:\\n'",
        f"  sampling: temperature {g('temperature')} (every call), top_p {g('top_p')}, top_k {g('top_k')} (off), "
        f"max_new_tokens {g('max_new_tokens')}, stop {g('stop')}",
        f"  seeds: base seed {g('seed')}; round r of puzzle i samples with seed*1000 + i*10 + r (same in both runs)",
        f"  reward: 1.0 correct; 0.3 + 0.2*max(0, 1-|value-24|/24) if exactly the puzzle numbers are used; "
        f"0.1 other extracted answer; 0 no answer (checker extractor, no gold answer)",
        f"  advantage: (R - mean)/(std + 1e-4) in the group; std = 0 -> update skipped",
        f"  loss: token-level clipped GRPO + beta*KL, mean over completion tokens of the group; "
        f"grad-norm clip {g('max_grad_norm')}; micro-batch {g('micro_batch_size')} + gradient checkpointing",
        f"  stop rule: any sample with reward 1.0 -> submit the first one; else best sample of the last round",
        "",
        "Why our settings differ from the paper:",
        "  * Plain sampling rounds instead of MCTS: the HF backend (needed for LoRA gradients) has no vLLM",
        "    batching, so 20 MCTS simulations x width 3 per puzzle (plus the updates) would not fit the",
        "    Colab L4 budget for 20 puzzles. Plain rounds also keep the comparison clean: every round is the",
        "    exact Part 1 CoT sampler, so the only difference between pot_update and pot_noupdate (and CoT-SC)",
        "    is the test-time weight update, and round 1 is identical in both runs.",
        "  * G = 5 instead of 3: GRPO learns only from reward differences inside a group; with 3 samples of a",
        "    1.7B model the group often has all-equal rewards (std 0 -> no update). 5 samples give more",
        "    non-zero-variance groups and a less noisy advantage, still one batched generate call per round.",
        "  * Qwen3-1.7B instead of Qwen3-4B: the model used in Parts 1-2, so the numbers are comparable.",
        "",
        "KL note (paper, Appendix E.2 / Table 14): the paper lists a KL penalty beta = 0.02 and a separate",
        "  'fixed KL coefficient' of 0.005, described as a baseline constraint. It does not explain how the two",
        "  differ. Its reference model is synced every 10 steps. We used only beta = 0.02, against the base model.",
    ]
    if upd and noupd:
        lines += ["", "Run summary:"]
        for name, r in [("pot_update", upd), ("pot_noupdate", noupd)]:
            m = r["metrics"]
            lines.append(f"  {name:13s} acc={fmt(100 * m['acc'], 1)}%  acc_round1={fmt(100 * m['acc_round1'], 1)}%  "
                         f"mean_solved_round={fmt(m.get('mean_solved_round'), 2)}  "
                         f"updates/puzzle={fmt(r['cost'].get('avg_updates_per_instance'), 2)}  "
                         f"skipped(zero var)/puzzle={fmt(r['cost'].get('avg_skipped_updates_per_instance'), 2)}")
    write(f"{LOG_DIR}/Q9_pot_settings.txt", lines)


# ================================================================ Q11
def q11_table(rows, ids):
    lines = [f"Q11 - PoT vs ToT vs CoT / CoT-SC on the same {len(ids)} Game24 test puzzles ({MODEL_NAME}).",
             "acc = submitted answer correct (CoT-SC: majority vote; 'any_correct' = oracle, analysis only).",
             "tokens / calls / passes are per puzzle; one call = one generated sample; prompt tokens count the full",
             "prompt of every sample. train fwd/bwd = training forward / backward passes per sequence (PoT only:",
             "old + ref + policy forwards). elapsed = seconds per puzzle; Parts 1-2 ran batched in vLLM over all",
             "puzzles, PoT runs one puzzle at a time in HF transformers with training, so elapsed is NOT a fair",
             "speed comparison (tokens are).", "",
             f"{'method':38s} {'acc %':>6s} {'gen tok':>9s} {'prompt tok':>11s} {'calls':>7s} {'train fwd':>9s} "
             f"{'train bwd':>9s} {'train tok':>10s} {'elapsed s':>9s}", "-" * 118]
    for r in rows:
        lines.append(f"{r['method']:38s} {fmt(100 * r['acc'] if r['acc'] is not None else None, 1):>6s} "
                     f"{fmt(r['output_tokens']):>9s} {fmt(r['prompt_tokens']):>11s} {fmt(r['calls'], 1):>7s} "
                     f"{fmt(r['train_fwd'], 1):>9s} {fmt(r['train_bwd'], 1):>9s} {fmt(r['train_tokens']):>10s} "
                     f"{fmt(r['elapsed'], 1):>9s}")
    lines += ["", "elapsed notes:"] + [f"  {r['method']:38s} {r['elapsed_note']}" for r in rows]
    pots = [r for r in rows if r["method"].startswith("PoT")]
    if pots:
        lines += ["", "PoT round-1 accuracy (some of the G round-1 samples correct; equal in both PoT runs):"]
        lines += [f"  {r['method']:38s} {fmt(100 * r['acc_round1'], 1)}%" for r in pots]
    write(f"{LOG_DIR}/Q11_pot_vs_tot_cotsc.txt", lines)


def q11_plot(rows, n):
    plot_rows = [r for r in rows if r["acc"] is not None and r["output_tokens"] and "oracle" not in r["method"]]
    if not plot_rows:
        skip("Q11 plot: no rows")
        return
    style = {"CoT": ("#257de0", "o"), "ToT": ("#1a9e77", "s"), "PoT": ("#f47230", "D")}  # family colours
    legend = {"CoT": "CoT / CoT-SC (Part 1)", "ToT": "ToT BFS (Part 2)", "PoT": "PoT GRPO (Part 3)",
              "PoT-nu": "PoT no update (Part 3)"}
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    seen = set()
    for i, r in enumerate(plot_rows):
        fam = "PoT" if r["method"].startswith("PoT") else ("ToT" if r["method"].startswith("ToT") else "CoT")
        color, marker = style[fam]
        hollow = "no update" in r["method"]
        key = "PoT-nu" if hollow else fam
        ax.scatter(r["output_tokens"], 100 * r["acc"], s=70, marker=marker, zorder=3,
                   facecolors="white" if hollow else color, edgecolors=color, linewidths=2,
                   label=legend[key] if key not in seen else None)
        seen.add(key)
        name = r["method"].replace(" (majority)", "")
        name = "PoT no update" if hollow else ("PoT GRPO" if fam == "PoT" else name)
        # staggered labels: neighbouring points (similar cost / accuracy) do not overprint
        ax.annotate(name, (r["output_tokens"], 100 * r["acc"]), textcoords="offset points",
                    xytext=(7, 7 if i % 2 == 0 else -13), fontsize=8, color="#333333")
    top = max(100 * r["acc"] for r in plot_rows)
    ax.set_ylim(-3, min(100, top + 12))
    ax.set_xscale("log")
    ax.set_xlabel("generated (output) tokens per puzzle, log scale")
    ax.set_ylabel("accuracy (%)")
    ax.set_title(f"Q11: Game of 24, {MODEL_NAME}, same {n} test puzzles")
    ax.grid(alpha=0.3, which="both")
    ax.set_axisbelow(True)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    ax.legend(fontsize=8, frameon=False, loc="best")
    fig.tight_layout()
    fig.savefig(f"{FIG_DIR}/Q11_pot_accuracy_vs_tokens.png", dpi=150)
    plt.close(fig)
    print(f"wrote {FIG_DIR}/Q11_pot_accuracy_vs_tokens.png")


# ================================================================ Q12
def _exprs(rnd):
    return [o["extracted"] for o in rnd["outputs"]]


def _round_block(rnd, title, full_best=True):
    lines = [f"    {title}: round {rnd['round']}  rewards={[round(r, 3) for r in rnd['rewards']]}  "
             f"mean={rnd['reward_mean']:.3f}  update after it: {rnd['update']}"]
    for j, o in enumerate(rnd["outputs"]):
        lines.append(f"      sample {j}: reward={o['reward']:.3f}  correct={o['correct']}  "
                     f"answer={o['extracted']!r}  ({o['output_tokens']} tok, {o['ended_by']})")
    if full_best:
        best = max(range(len(rnd["outputs"])), key=lambda j: (rnd["outputs"][j]["reward"], -j))
        lines.append(f"      text of sample {best} (best of the round):")
        lines.append(indent(short(PREFIX + rnd["outputs"][best]["text"])))
    if rnd.get("epochs"):
        e = rnd["epochs"]
        lines.append(f"      GRPO: advantages={[round(a, 2) for a in rnd['advantages']]}  "
                     f"loss {e[0]['loss']:.4f} -> {e[-1]['loss']:.4f}  kl(last epoch)={e[-1]['kl']:.5f}  "
                     f"clip_frac(last)={e[-1]['clip_frac']:.3f}")
    return lines


def q12_examples(upd, noupd, ids, max_n=5):
    lines = ["Q12 - PoT examples: puzzles where the outputs after GRPO updates (round >= 2) differ from round 1.",
             "Preference: became correct after an update > best reward went up > any change of the answers.",
             "For contrast, the same puzzle in pot_noupdate (same seeds, no weight update): its round 1 is identical",
             "to pot_update's round 1, later rounds are plain extra samples of the base model.", ""]
    if not upd:
        write(f"{LOG_DIR}/Q12_pot_examples.txt", lines + ["pot_update missing."])
        return
    # sanity check: round 1 identical in both runs
    if noupd:
        same = sum(1 for i in ids if upd["rounds"].get(str(i)) and noupd["rounds"].get(str(i))
                   and [o["text"] for o in upd["rounds"][str(i)][0]["outputs"]]
                   == [o["text"] for o in noupd["rounds"][str(i)][0]["outputs"]])
        lines += [f"Sanity check: round-1 outputs identical in both runs for {same}/{len(ids)} puzzles.", ""]

    cands = []
    for i in ids:
        rs = upd["rounds"].get(str(i), [])
        if len(rs) < 2 or not any(r["update"] == "updated" for r in rs[:-1]):
            continue  # solved in round 1, or never updated
        first, last = rs[0], rs[-1]
        changed = any(_exprs(r) != _exprs(first) for r in rs[1:])
        if not changed:
            continue
        became_correct = any(o["correct"] for o in last["outputs"])
        gain = max(last["rewards"]) - max(first["rewards"])
        mean_gain = last["reward_mean"] - first["reward_mean"]
        cands.append(((became_correct, gain > 1e-9, mean_gain, gain), i))
    cands.sort(key=lambda c: c[0], reverse=True)
    chosen = [i for _, i in cands[:max_n]]
    if len(chosen) < 2:
        lines.append(f"Only {len(chosen)} puzzle(s) changed after an update (need >= 2): showing what exists.")
    lines.append(f"{len(cands)} candidate puzzles; showing {len(chosen)}: native ids {chosen}")

    for n, i in enumerate(chosen, 1):
        rs = upd["rounds"][str(i)]
        p = upd["preds"][i]
        lines += ["", "=" * 110,
                  f"Example {n}: puzzle {rs[0]['puzzle']}  (native id {i})  pot_update: solved_round="
                  f"{p['metrics'].get('solved_round')}  submitted acc={p['metrics'].get('acc')}", "-" * 110,
                  "  pot_update (GRPO after every unsolved round):"]
        lines += _round_block(rs[0], "ROUND 1")
        for mid in rs[1:-1]:
            lines.append(f"    round {mid['round']}: rewards={[round(r, 3) for r in mid['rewards']]}  "
                         f"answers={_exprs(mid)}  update: {mid['update']}")
        lines += _round_block(rs[-1], "LAST ROUND")
        if noupd and str(i) in noupd["rounds"]:
            nrs = noupd["rounds"][str(i)]
            pn = noupd["preds"].get(i, {}).get("metrics", {})
            lines += ["", f"  pot_noupdate (same seeds, no updates): solved_round={pn.get('solved_round')}  "
                          f"submitted acc={pn.get('acc')}"]
            for r in nrs:
                lines.append(f"    round {r['round']}: rewards={[round(x, 3) for x in r['rewards']]}  "
                             f"answers={_exprs(r)}")
            lines += _round_block(nrs[-1], "LAST ROUND (no update)", full_best=True)
    write(f"{LOG_DIR}/Q12_pot_examples.txt", lines)


# ================================================================ main
def main():
    os.makedirs(FIG_DIR, exist_ok=True)
    os.makedirs(LOG_DIR, exist_ok=True)
    upd, noupd = load_pot("pot_update"), load_pot("pot_noupdate")
    if not upd and not noupd:
        print("no PoT runs found; nothing to do")
        return
    ids = sorted(set(upd["preds"]) if upd else set(noupd["preds"]))
    if upd and noupd and set(upd["preds"]) != set(noupd["preds"]):
        ids = sorted(set(upd["preds"]) & set(noupd["preds"]))
        skip(f"pot_update and pot_noupdate cover different puzzles; using the {len(ids)} common ones")
    print(f"PoT puzzles (native ids): {ids}")

    rows = part1_rows(ids) + tot_rows(ids)
    if noupd:
        rows.append(pot_row(f"PoT no update (G={noupd['config'].get('group_size')} x "
                            f"{noupd['config'].get('rounds')} rounds)", noupd, ids))
    if upd:
        rows.append(pot_row(f"PoT GRPO (G={upd['config'].get('group_size')} x {upd['config'].get('rounds')} "
                            f"rounds)", upd, ids))
    q9_settings(upd, noupd, ids)
    q11_table(rows, ids)
    q11_plot(rows, len(ids))
    q12_examples(upd, noupd, ids)
    if MESSAGES:
        print("\nskipped:\n  " + "\n  ".join(MESSAGES))


if __name__ == "__main__":
    main()
