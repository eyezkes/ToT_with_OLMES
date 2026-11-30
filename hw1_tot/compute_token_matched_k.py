# Student ID: 343078025
# Name: Eylül Keskin
# CENG467 HW1 - Q18: token-matched k for CoT-SC.
#
# k = round(ToT tokens per instance / tokens per CoT sample), at least 1, where
#   tokens per CoT sample   = mean over the 3 seeds and all instances of (context_tokens + num_tokens)
#                             of the CoT runs (alias "<task>_cot") in workspace/part1/<model>/seed*/
#   ToT tokens per instance = (prompt + output tokens of every real model call) / number of instances
#                             of workspace/part2/<model>/game24_tot_b5 and crosswords_tot_dfs
#                             (summed from calls.jsonl; cache hits cost 0; checked against metrics.json)
# Prompt tokens are counted for every sample (an n-sample call counts its prompt n times), the same rule
# as OLMES's context_tokens per CoT sample, so both sides count tokens the same way.
#
# Writes LOGS/Q18_token_matched_k.txt and LOGS/token_matched_k.json.
# Run from the olmes folder (no GPU, no OLMES import):  python3 hw1_tot/compute_token_matched_k.py

import glob
import json
import math
import os
import re

PART1, PART2, LOG_DIR = "workspace/part1", "workspace/part2", "LOGS"
MODELS = ["olmo", "qwen"]
MODEL_NAMES = {"olmo": "OLMo-2-0425-1B-Instruct", "qwen": "Qwen3-1.7B"}
TOT_RUNS = {"game24": "game24_tot_b5", "mini_crosswords": "crosswords_tot_dfs"}


def cot_tokens_per_sample(model, task):
    """-> (mean tokens per CoT sample, per-seed means, number of samples)."""
    per_seed, all_tokens = {}, []
    for mf in sorted(glob.glob(f"{PART1}/{model}/seed*/task-*-metrics.json")):
        m = json.load(open(mf, encoding="utf-8"))
        if m["task_config"].get("metadata", {}).get("alias") != f"{task}_cot":
            continue
        tokens = []
        with open(mf.replace("metrics.json", "predictions.jsonl"), encoding="utf-8") as f:
            for line in f:
                for o in json.loads(line)["model_output"]:
                    tokens.append(int(o.get("context_tokens", 0)) + int(o.get("num_tokens", 0)))
        per_seed[re.search(r"seed(\d+)", mf.replace("\\", "/")).group(1)] = sum(tokens) / len(tokens)
        all_tokens += tokens
    if not all_tokens:
        return None, {}, 0
    return sum(all_tokens) / len(all_tokens), per_seed, len(all_tokens)


def tot_tokens_per_instance(model, task):
    """-> dict with prompt/output tokens per instance from calls.jsonl (None if the run is missing)."""
    run_dir = f"{PART2}/{model}/{TOT_RUNS[task]}"
    metrics_files = glob.glob(f"{run_dir}/task-*-metrics.json")
    calls_file = f"{run_dir}/calls.jsonl"
    if not metrics_files or not os.path.exists(calls_file):
        return None
    metrics = json.load(open(metrics_files[0], encoding="utf-8"))
    n = metrics["num_instances"]
    prompt = output = calls = 0
    with open(calls_file, encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            prompt += rec["prompt_tokens"]  # 0 for cache hits
            output += rec["output_tokens"]
            calls += not rec["cache_hit"]
    cost = metrics.get("cost", {})
    return {
        "run": TOT_RUNS[task], "instances": n, "calls": calls / n,
        "prompt": prompt / n, "output": output / n, "total": (prompt + output) / n,
        "matches_metrics_json": abs(prompt / n - cost.get("avg_prompt_tokens_per_instance", -1)) < 1e-6
        and abs(output / n - cost.get("avg_output_tokens_per_instance", -1)) < 1e-6,
    }


def round_half_up(x):
    return int(math.floor(x + 0.5))


def main():
    os.makedirs(LOG_DIR, exist_ok=True)
    result = {}
    lines = [
        "Q18 - token-matched k for CoT-SC",
        "k = max(1, round(ToT tokens per instance / tokens per CoT sample))   (round half up)",
        "  tokens per CoT sample   = mean over 3 seeds and all instances of (context_tokens + num_tokens) "
        "of the CoT runs",
        "  ToT tokens per instance = (prompt + output tokens of all model calls) / instances "
        "(game24_tot_b5, crosswords_tot_dfs; cache hits = 0)",
        "Prompt tokens count once per generated sample on both sides.",
        "",
    ]
    for model in MODELS:
        for task in TOT_RUNS:
            cot, per_seed, n_samples = cot_tokens_per_sample(model, task)
            tot = tot_tokens_per_instance(model, task)
            if cot is None or tot is None:
                msg = f"{MODEL_NAMES[model]:24s} {task:16s} SKIPPED (missing " \
                      f"{'CoT runs' if cot is None else TOT_RUNS[task]})"
                print(msg)
                lines.append(msg)
                continue
            ratio = tot["total"] / cot
            k = max(1, round_half_up(ratio))
            result.setdefault(model, {})[task] = k
            seeds = ", ".join(f"seed{s}={v:.1f}" for s, v in sorted(per_seed.items()))
            lines += [
                f"{MODEL_NAMES[model]} / {task}",
                f"  CoT tokens per sample   = {cot:.1f}   ({n_samples} samples; {seeds})",
                f"  ToT ({tot['run']}): prompt {tot['prompt']:.1f} + output {tot['output']:.1f} "
                f"= {tot['total']:.1f} tokens per instance  ({tot['calls']:.2f} calls per instance, "
                f"{tot['instances']} instances; equals metrics.json cost: {tot['matches_metrics_json']})",
                f"  k = max(1, round({tot['total']:.1f} / {cot:.1f})) = max(1, round({ratio:.2f})) = {k}",
                "",
            ]
    text = "\n".join(lines)
    open(f"{LOG_DIR}/Q18_token_matched_k.txt", "w", encoding="utf-8").write(text + "\n")
    with open(f"{LOG_DIR}/token_matched_k.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(text)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
