# Student ID: 343078025
# Name: Eylül Keskin

"""Tree of Thoughts BFS for Game of 24 (driver, design option (b)).

Follows the official ToT code (src/tot/methods/bfs.py + src/tot/tasks/game24.py):
  steps 1-3: propose next steps (1 sample) -> value each new state (3 samples) -> keep best b
  step 4:    states at "left: 24" write the final "Answer:" line (CoT prompt + "Steps:" prefix)
             -> judge with value_last_step_prompt (3 samples) -> keep best b
The model does all reasoning; Python only parses formats. Scoring uses Game24._process_results.

Colab example:
  python -m hw1_tot.tot_game24 --model Qwen/Qwen3-1.7B --b 5 --split validation --limit 5 \
      --output-dir runs/tot_game24_b5
"""
import argparse

from hw1_tot.game24_prompts import cot_prompt, propose_prompt, value_last_step_prompt, value_prompt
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

TASK_NAME = "game24_tot"
# fixed generation settings per call type (written into metrics.json)
GEN = {
    "propose": {"max_new_tokens": 256, "stop": ["\nInput:"]},
    "value": {"max_new_tokens": 128, "stop": []},
    "final": {"max_new_tokens": 128, "stop": ["\nInput:"]},
    "value_last": {"max_new_tokens": 64, "stop": ["\nInput:"]},
}
N_PROPOSE = 1  # official: 1 propose sample per state
N_EVALUATE = 3  # official n_evaluate_sample
VALUE_MAP = {"sure": 20, "likely": 1, "impossible": 0.001}  # official; "unknown" -> 0
VALUE_LABELS = ["sure", "likely", "impossible"]
NUM_STEPS = 4  # 3 propose steps + final answer step
# assistant-turn prefill: the user message is the unchanged official prompt; the assistant turn
# starts with the query block of the few-shot pattern so small chat models continue the pattern
PREFILL = {
    "propose": "Input: {current_numbers}\nPossible next steps:\n",
    "value": "{current_numbers}\n",
    "final": "Steps:\n{state}",  # unchanged final-answer prefix (CoT prompt)
    "value_last": "Input: {puzzle}\nAnswer: {answer_expression}\nJudge:\n",
}


# ---------- pure helpers (unit-tested) ----------
def get_current_numbers(y, puzzle):
    """Numbers after the last 'left: ' of the last step line (root: the puzzle)."""
    if not y.strip():
        return puzzle.strip()
    last_line = y.strip().split("\n")[-1]
    return last_line.split("left: ")[-1].split(")")[0].strip()


def parse_proposals(text, max_children):
    """Proposal output -> list of step lines. Format filter only (no arithmetic checks):
    keep non-empty lines containing 'left:', drop duplicates, cap at max_children."""
    lines, seen, info = [], set(), {"raw_lines": 0, "no_left": 0, "duplicates": 0, "capped": 0}
    for line in (text or "").split("\n"):
        line = line.strip()
        if not line:
            continue
        info["raw_lines"] += 1
        if "left:" not in line:
            info["no_left"] += 1
            continue
        if line in seen:
            info["duplicates"] += 1
            continue
        seen.add(line)
        lines.append(line)
    info["capped"] = max(0, len(lines) - max_children)
    return lines[:max_children], info


def propose_prefix(current_numbers):
    return PREFILL["propose"].format(current_numbers=current_numbers)


def value_prefix(current_numbers):
    return PREFILL["value"].format(current_numbers=current_numbers)


def value_last_prefix(puzzle, answer_expression):
    return PREFILL["value_last"].format(puzzle=puzzle, answer_expression=answer_expression)


def score_value_outputs(outputs):
    """3 evaluator samples -> (labels, summed value)."""
    labels = [parse_label(o, VALUE_LABELS, prefer="first") for o in outputs]
    return labels, sum(VALUE_MAP.get(lab, 0) for lab in labels)


def official_zero_rule(y):
    """Official value_outputs_unwrap: 4 step lines without an answer -> value 0."""
    return len(y.strip().split("\n")) == 4 and "answer" not in y.lower()


def select_best(states, b):
    """Greedy selection: best b by value, stable (ties keep generation order)."""
    order = sorted(range(len(states)), key=lambda i: -states[i]["value"])
    return [states[i] for i in order[:b]]


def answer_expression(text):
    """Expression after the last 'Answer:' (format parsing only), or None."""
    from hw1_tot.game24_checker import extract_24_answer

    return extract_24_answer(text)


# ---------- search ----------
def _new_node(inst, parent, depth, thought, y, kind):
    node = {"node_id": inst["next_node"], "parent_id": parent["node_id"] if parent else None,
            "depth": depth, "thought": thought, "y": y, "kind": kind, "value": None}
    inst["next_node"] += 1
    return node


def _node_record(iid, node, step, kept, puzzle):
    return {
        "instance_id": iid, "node_id": node["node_id"], "parent_id": node["parent_id"],
        "depth": node["depth"], "step": step, "kind": node["kind"], "thought": node["thought"],
        "state": node["y"], "current_numbers": get_current_numbers(node["y"], puzzle) if node["kind"] != "final" else None,
        "eval_outputs": node.get("eval_outputs"), "eval_labels": node.get("eval_labels"),
        "value": node["value"], "value_note": node.get("value_note"), "kept": kept,
        "proposal_info": node.get("proposal_info"),
    }


def init_state(docs):
    state = {"step_done": 0, "instances": {}}
    for doc in docs:
        inst = {"puzzle": doc["puzzle"], "next_node": 0, "frontier": [], "finals": []}
        root = _new_node(inst, None, 0, "", "", "root")
        root["value"] = 0
        inst["frontier"] = [root]
        state["instances"][str(doc["id"])] = inst
    return state


def _propose_step(llm, run, state, step, b, max_children):
    """Steps 1-3: propose (one batch) -> value (one batch) -> select b per instance."""
    calls = []
    for iid, inst in state["instances"].items():
        for node in inst["frontier"]:
            nums = get_current_numbers(node["y"], inst["puzzle"])
            if nums == "24":
                continue  # already at 24: carried to the final step, no new thought
            calls.append({"call_type": "propose", "instance_id": iid, "node_id": node["node_id"],
                          "user_text": propose_prompt.format(input=nums), "assistant_prefix": propose_prefix(nums),
                          "n_samples": N_PROPOSE, **GEN["propose"]})
    outs = llm.generate(calls)
    proposals = {(c["instance_id"], c["node_id"]): o[0] for c, o in zip(calls, outs)}

    # children in generation order (parent order, then line order)
    candidates = {}
    for iid, inst in state["instances"].items():
        cands = []
        for node in inst["frontier"]:
            if (iid, node["node_id"]) not in proposals:
                node["carried"] = True
                cands.append(node)  # reached 24 early: keeps its value
                continue
            lines, info = parse_proposals(proposals[(iid, node["node_id"])], max_children)
            for line in lines:
                child = _new_node(inst, node, step, line, node["y"] + line + "\n", "step")
                child["proposal_info"] = info
                cands.append(child)
        candidates[iid] = cands

    # value calls: all new states of all instances in one batch
    calls, targets = [], []
    for iid, inst in state["instances"].items():
        for node in candidates[iid]:
            if node.get("carried"):
                continue
            if official_zero_rule(node["y"]):
                node["value"], node["value_note"] = 0, "official_zero_rule"
                continue
            nums = get_current_numbers(node["y"], inst["puzzle"])
            calls.append({"call_type": "value", "instance_id": iid, "node_id": node["node_id"],
                          "user_text": value_prompt.format(input=nums), "assistant_prefix": value_prefix(nums),
                          "n_samples": N_EVALUATE, **GEN["value"]})
            targets.append(node)
    for node, o in zip(targets, llm.generate(calls)):
        node["eval_outputs"] = o
        node["eval_labels"], node["value"] = score_value_outputs(o)

    records = []
    for iid, inst in state["instances"].items():
        kept = select_best(candidates[iid], b)
        kept_ids = {n["node_id"] for n in kept}
        for node in candidates[iid]:
            if not node.get("carried"):
                records.append(_node_record(iid, node, step, node["node_id"] in kept_ids, inst["puzzle"]))
        inst["frontier"] = kept
    run.log_nodes(records)


def _final_step(llm, run, state, b):
    """Step 4: states at 'left: 24' write the Answer line; judge it; keep best b."""
    calls, parents = [], []
    for iid, inst in state["instances"].items():
        for node in inst["frontier"]:
            if get_current_numbers(node["y"], inst["puzzle"]) != "24":
                continue  # never reached 24: no final answer
            calls.append({"call_type": "final", "instance_id": iid, "node_id": node["node_id"],
                          "user_text": cot_prompt.format(input=inst["puzzle"]),
                          "assistant_prefix": PREFILL["final"].format(state=node["y"]),
                          "n_samples": 1, **GEN["final"]})
            parents.append((iid, node))
    finals = {iid: [] for iid in state["instances"]}
    for (iid, parent), o in zip(parents, llm.generate(calls)):
        inst = state["instances"][iid]
        gen = o[0]
        child = _new_node(inst, parent, NUM_STEPS, gen, parent["y"] + gen, "final")
        finals[iid].append(child)

    calls, targets = [], []
    for iid, nodes in finals.items():
        for node in nodes:
            expr = answer_expression(node["thought"])
            if official_zero_rule(node["y"]) or expr is None:
                node["value"], node["value_note"] = 0, "no_answer_line"  # official: no answer -> 0
                continue
            node["answer_expr"] = expr
            calls.append({"call_type": "value_last", "instance_id": iid, "node_id": node["node_id"],
                          "user_text": value_last_step_prompt.format(input=state["instances"][iid]["puzzle"], answer=expr),
                          "assistant_prefix": value_last_prefix(state["instances"][iid]["puzzle"], expr),
                          "n_samples": N_EVALUATE, **GEN["value_last"]})
            targets.append(node)
    for node, o in zip(targets, llm.generate(calls)):
        node["eval_outputs"] = o
        node["eval_labels"], node["value"] = score_value_outputs(o)

    records = []
    for iid, inst in state["instances"].items():
        kept = select_best(finals[iid], b)
        kept_ids = {n["node_id"] for n in kept}
        for node in finals[iid]:
            records.append(_node_record(iid, node, NUM_STEPS, node["node_id"] in kept_ids, inst["puzzle"]))
        inst["finals"] = kept
        inst["frontier"] = []
    run.log_nodes(records)


def run_bfs(llm, run, docs, b, max_children, state=None):
    """Runs (or resumes) the BFS for all docs; checkpoint after every step."""
    if state is None:
        state = init_state(docs)
        run.log_nodes([_node_record(iid, inst["frontier"][0], 0, True, inst["puzzle"])
                       for iid, inst in state["instances"].items()])
        run.checkpoint(state)
    for step in range(state["step_done"] + 1, NUM_STEPS + 1):
        if step < NUM_STEPS:
            _propose_step(llm, run, state, step, b, max_children)
        else:
            _final_step(llm, run, state, b)
        state["step_done"] = step
        run.checkpoint(state)
        print(f"[tot_game24] step {step}/{NUM_STEPS} done, elapsed {run.elapsed():.0f}s", flush=True)
    return state


def collect_results(state, docs, scorer, run):
    """Final answer = top-ranked final candidate; scored with Game24._process_results."""
    from hw1_tot.game24_checker import check_24

    per_instance = []
    for doc_id, doc in enumerate(docs):
        iid = str(doc["id"])
        inst = state["instances"][iid]
        finals = inst["finals"]
        text = finals[0]["y"] if finals else ""  # no candidate -> extraction failure
        metrics = dict(scorer(doc, [text]))
        # analysis only (uses the checker): did ANY of the b final candidates solve it?
        metrics["oracle_any"] = float(any(check_24(doc["puzzle"], answer_expression(f["y"])) for f in finals))
        metrics["num_final_candidates"] = len(finals)
        s = run.stats.get(iid, {})
        for k in ["calls", "cache_hits", "prompt_tokens", "output_tokens"]:
            metrics[f"cost_{k}"] = s.get(k, 0)
        per_instance.append({"doc_id": doc_id, "native_id": doc["id"], "metrics": metrics,
                             "final_text": text, "label": doc["puzzle"]})
    return per_instance


def build_config(args):
    return {
        "method": "tot_bfs", "task": "game24", "model": args.model, "seed": args.seed,
        "split": args.split, "limit": args.limit, "dtype": args.dtype,
        "max_model_len": args.max_model_len, "gpu_memory_utilization": args.gpu_memory_utilization,
        "b": args.b, "max_children": args.max_children, "n_propose": N_PROPOSE, "n_evaluate": N_EVALUATE,
        "temperature": TEMPERATURE, "generation": GEN, "value_map": VALUE_MAP,
        "prefill": PREFILL,
        "notes": {
            "prefill": "user message = unchanged official prompt; assistant turn starts with the 'prefill' "
                       "template (query block of the few-shot pattern); same for every model, Qwen3 with "
                       "enable_thinking=False (prefix follows the empty think block); parsing sees only "
                       "the generated text; prompt_tokens include the prefix",
            "proposal_filter": "non-empty lines containing 'left:', deduplicated, capped at max_children (cost control)",
            "label_parsing": "first line equal to a label, else LAST label word in text, else unknown (=0)",
            "early_24": "a state already at 'left: 24' before step 4 is carried unchanged to step 4",
            "no_answer": "final text without an 'Answer:' expression gets value 0 (official 4-line rule)",
            "final_answer": "top-ranked final candidate; oracle_any = any of the b final candidates is correct (analysis only)",
        },
    }


def main(argv=None):
    parser = add_common_args(argparse.ArgumentParser(description=__doc__))
    parser.add_argument("--b", type=int, choices=[1, 3, 5], default=5)
    parser.add_argument("--max-children", type=int, default=10)
    args = parser.parse_args(argv)

    set_seed(args.seed)
    config = build_config(args)
    run = Run(args.output_dir, config, resume=args.resume)

    from hw1_tot.game24_task import Game24

    task, docs = load_task_docs(Game24, "game24", args.split, args.limit)
    backend, _ = load_llm(args.model, args.dtype, args.seed, args.max_model_len, args.gpu_memory_utilization)
    llm = LLM(backend, args.model, run, max_model_len=args.max_model_len)
    llm.rebuild_cache(run.calls_log.read())

    state = run_bfs(llm, run, docs, args.b, args.max_children, state=run.state)
    per_instance = collect_results(state, docs, task._process_results, run)
    metrics = write_olmes_outputs(args.output_dir, TASK_NAME, per_instance, config,
                                  run.cost_summary([d["id"] for d in docs]), primary_metric="acc")
    print({k: round(v, 4) for k, v in metrics["metrics"].items()})
    print(metrics["cost"])


if __name__ == "__main__":
    main()
