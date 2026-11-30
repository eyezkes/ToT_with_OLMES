# Student ID: 343078025
# Name: Eylül Keskin

"""Shared infrastructure for the ToT drivers (tot_game24.py, tot_crosswords.py).

- load_llm():  OLMES vLLM backend (oe_eval.utilities.model_utils.load_model)
- LLM:         chat formatting, batched generate(), prompt cache, per-call token log
- Run:         output folder, calls.jsonl / nodes.jsonl, checkpoint + --resume
- write_olmes_outputs(): predictions.jsonl / metrics.json in OLMES's format
"""
import argparse
import datetime
import hashlib
import json
import os
import random
import time

TEMPERATURE = 0.7  # fixed for EVERY call (proposals and evaluators)


# ---------- CLI ----------
def add_common_args(parser: argparse.ArgumentParser):
    parser.add_argument("--model", required=True)
    parser.add_argument("--split", choices=["validation", "test"], default="validation")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dtype", default="float16")  # T4 has no bfloat16
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    return parser


def set_seed(seed):
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch

        torch.manual_seed(seed)
    except ImportError:
        pass


# ---------- model ----------
def load_llm(model, dtype="float16", seed=1234, max_model_len=4096, gpu_memory_utilization=0.85):
    """Load the model with the OLMES vLLM backend (same path as run_eval.py)."""
    from oe_eval.utilities.model_utils import load_model

    model_load_config = {
        "model": model,
        "model_path": None,
        "model_type": "vllm",
        "dtype": dtype,
        "seed": seed,  # vLLM engine seed
        "max_model_len": max_model_len,  # lm_eval VLLM: do not also pass max_length
        "gpu_memory_utilization": gpu_memory_utilization,
        "batch_size": "auto",  # one vLLM batch per generation-kwargs group
    }
    return load_model(model_load_config), model_load_config


def _key_hash(call_type, prompt, n_samples):
    """Cache key = (call_type, full prompt string, n_samples), hashed to keep logs small."""
    raw = json.dumps([call_type, prompt, n_samples], ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


class LLM:
    """Wraps an OLMES model object (anything with .tokenizer and .generate_until_verbose)."""

    def __init__(self, backend, model_name, run, max_model_len=None):
        self.backend = backend
        self.tokenizer = backend.tokenizer
        self.model_name = model_name
        self.run = run  # Run object (call log + per-instance stats)
        self.max_model_len = max_model_len
        self.cache = {}  # key hash -> list of continuations
        self.batch_id = 0

    # ----- chat formatting -----
    def format_prompt(self, user_text, assistant_prefix=""):
        """One user message -> chat string (+ optional assistant prefix the model continues)."""
        messages = [{"role": "user", "content": user_text}]
        kwargs = {"tokenize": False, "add_generation_prompt": True}
        if "qwen3" in self.model_name.lower():
            kwargs["enable_thinking"] = False  # thinking mode off
        return self.tokenizer.apply_chat_template(messages, **kwargs) + (assistant_prefix or "")

    # ----- generation -----
    def generate(self, calls):
        """calls: list of dicts {call_type, instance_id, node_id, user_text, assistant_prefix,
        n_samples, max_new_tokens, stop}. Returns a list (one per call) of n_samples strings.
        All non-cached calls are sent to the model in ONE generate_until_verbose() call."""
        from oe_eval.components.requests import GenerateUntilRequest

        if not calls:
            return []
        self.batch_id += 1
        prompts, keys = [], []
        first_owner = {}  # key -> index of the call that really runs it
        for i, c in enumerate(calls):
            prompt = self.format_prompt(c["user_text"], c.get("assistant_prefix", ""))
            key = _key_hash(c["call_type"], prompt, c["n_samples"])
            prompts.append(prompt)
            keys.append(key)
            if key not in self.cache and key not in first_owner:
                first_owner[key] = i  # later duplicates in this batch become cache hits

        requests, owners = [], []
        for key, i in first_owner.items():
            c = calls[i]
            gen_kwargs = {"do_sample": True, "temperature": TEMPERATURE, "max_gen_toks": c["max_new_tokens"]}
            for _ in range(c["n_samples"]):
                requests.append(
                    GenerateUntilRequest(
                        context=prompts[i], stop_sequences=list(c["stop"]), generation_kwargs=dict(gen_kwargs)
                    )
                )
                owners.append(i)

        t0 = time.time()
        raw = self.backend.generate_until_verbose(requests, disable_tqdm=True) if requests else []
        gen_seconds = time.time() - t0

        per_call = {}  # call index -> list of raw sample dicts
        for i, r in zip(owners, raw):
            per_call.setdefault(i, []).append(r)

        results, records = [], []
        for i, c in enumerate(calls):
            key = keys[i]
            rec = {
                "batch_id": self.batch_id,
                "call_type": c["call_type"],
                "instance_id": c["instance_id"],
                "node_id": c.get("node_id"),
                "n_samples": c["n_samples"],
                "max_new_tokens": c["max_new_tokens"],
                "key": key,
            }
            if i in per_call:  # real model call
                samples = per_call[i]
                outs = [s["continuation"] for s in samples]
                self.cache[key] = outs
                ptoks = sum(int(s.get("context_tokens", 0)) for s in samples)  # FULL prompt, per sample
                otoks = sum(int(s.get("num_tokens", 0)) for s in samples)
                rec.update(cache_hit=False, prompt_tokens=ptoks, output_tokens=otoks,
                           sample_output_tokens=[int(s.get("num_tokens", 0)) for s in samples])
                if self.max_model_len and samples and \
                        int(samples[0].get("context_tokens", 0)) > self.max_model_len - c["max_new_tokens"]:
                    rec["prompt_truncated"] = True  # OLMES cuts the context from the left
            else:  # stored result for an identical prompt
                outs = list(self.cache[key])
                rec.update(cache_hit=True, prompt_tokens=0, output_tokens=0)
            rec["outputs"] = outs
            results.append(outs)
            records.append(rec)
            self.run.add_call_stats(rec)
        self.run.calls_log.write_many(records)
        self.run.batches.append({"batch_id": self.batch_id, "n_calls": len(calls),
                                 "n_requests": len(requests), "seconds": round(gen_seconds, 3)})
        return results

    def rebuild_cache(self, call_records):
        """On --resume: refill the cache from calls.jsonl (outputs are logged per call)."""
        for rec in call_records:
            if not rec.get("cache_hit"):
                self.cache[rec["key"]] = rec["outputs"]
            self.batch_id = max(self.batch_id, rec.get("batch_id", 0))


# ---------- logs / checkpoint ----------
class JsonlLog:
    def __init__(self, path):
        self.path = path
        self.n = 0
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                self.n = sum(1 for _ in f)

    def write_many(self, records):
        if not records:
            return
        with open(self.path, "a", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        self.n += len(records)

    def write(self, record):
        self.write_many([record])

    def read(self):
        if not os.path.exists(self.path):
            return []
        with open(self.path, encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]

    def truncate(self, n):
        """Drop lines written after the last checkpoint (lost / repeated round)."""
        rows = self.read()[:n]
        with open(self.path, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        self.n = len(rows)


def _empty_stats():
    return {"calls": 0, "cache_hits": 0, "samples": 0, "prompt_tokens": 0, "output_tokens": 0}


class Run:
    """One run folder: config, calls.jsonl, nodes.jsonl, checkpoint.json (+ final OLMES files)."""

    def __init__(self, output_dir, config, resume=False):
        os.makedirs(output_dir, exist_ok=True)
        self.output_dir = output_dir
        self.config = config
        self.ckpt_path = os.path.join(output_dir, "checkpoint.json")
        self.calls_log = JsonlLog(os.path.join(output_dir, "calls.jsonl"))
        self.nodes_log = JsonlLog(os.path.join(output_dir, "nodes.jsonl"))
        self.stats = {}  # instance_id -> running totals
        self.batches = []
        self.state = None  # driver search state restored from the checkpoint
        self._elapsed_before = 0.0
        self._t_start = time.time()

        if os.path.exists(self.ckpt_path):
            if not resume:
                raise RuntimeError(f"{self.ckpt_path} exists: use --resume or another --output-dir")
            with open(self.ckpt_path, encoding="utf-8") as f:
                ckpt = json.load(f)
            if ckpt["config"] != config:
                diff = {k: (ckpt["config"].get(k), config.get(k)) for k in set(ckpt["config"]) | set(config)
                        if ckpt["config"].get(k) != config.get(k)}
                raise RuntimeError(f"--resume with a different config: {diff}")
            self.calls_log.truncate(ckpt["log_lines"]["calls"])
            self.nodes_log.truncate(ckpt["log_lines"]["nodes"])
            self.stats = ckpt["stats"]
            self.batches = ckpt["batches"]
            self._elapsed_before = ckpt["elapsed_seconds"]
            self.state = ckpt["state"]
        else:
            if self.calls_log.n or self.nodes_log.n:
                raise RuntimeError(f"{output_dir} has logs but no checkpoint: use another --output-dir")

    def elapsed(self):
        return self._elapsed_before + (time.time() - self._t_start)

    def add_call_stats(self, rec):
        s = self.stats.setdefault(str(rec["instance_id"]), _empty_stats())
        if rec["cache_hit"]:
            s["cache_hits"] += 1
        else:
            s["calls"] += 1
            s["samples"] += rec["n_samples"]
        s["prompt_tokens"] += rec["prompt_tokens"]
        s["output_tokens"] += rec["output_tokens"]

    def log_nodes(self, records):
        self.nodes_log.write_many(records)

    def checkpoint(self, state):
        """Atomic json write of the driver state + bookkeeping."""
        ckpt = {
            "config": self.config,
            "state": state,
            "stats": self.stats,
            "batches": self.batches,
            "elapsed_seconds": self.elapsed(),
            "log_lines": {"calls": self.calls_log.n, "nodes": self.nodes_log.n},
            "saved_at": datetime.datetime.now().isoformat(),
        }
        tmp = self.ckpt_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(ckpt, f, ensure_ascii=False)
        os.replace(tmp, self.ckpt_path)
        self.state = state

    def cost_summary(self, instance_ids):
        n = max(len(instance_ids), 1)
        per = [self.stats.get(str(i), _empty_stats()) for i in instance_ids]
        tot = {k: sum(p[k] for p in per) for k in _empty_stats()}
        return {
            "avg_calls_per_instance": tot["calls"] / n,
            "avg_samples_per_instance": tot["samples"] / n,
            "avg_prompt_tokens_per_instance": tot["prompt_tokens"] / n,
            "avg_output_tokens_per_instance": tot["output_tokens"] / n,
            "total_calls": tot["calls"],
            "total_samples": tot["samples"],
            "total_prompt_tokens": tot["prompt_tokens"],
            "total_output_tokens": tot["output_tokens"],
            "cache_hits": tot["cache_hits"],
            "num_batches": len(self.batches),
            "elapsed_seconds": self.elapsed(),
        }


# ---------- OLMES data + scoring ----------
def load_task_docs(task_cls, task_name, split, limit=None):
    """Same docs as an OLMES run (incl. OLMES's seeded subsample when --limit is used)."""
    task = task_cls(task_name=task_name, task_config={"split": split})
    task.download()
    docs = task.get_eval_docs(limit=limit, random_subsample_seed=1234)  # OLMES default seed
    return task, list(docs)


def task_file_name(output_dir, task_idx, task_name, file_name):
    # same naming as oe_eval.utils.task_file_name
    return os.path.join(output_dir, f"task-{task_idx:03d}-{task_name}-{file_name}")


def write_olmes_outputs(output_dir, task_name, per_instance, run_config, cost, primary_metric, task_idx=0):
    """per_instance: list of {doc_id, native_id, metrics, final_text, label}.
    Writes task-000-<name>-predictions.jsonl and task-000-<name>-metrics.json like run_eval.py."""
    predictions = [
        {
            "doc_id": p["doc_id"],
            "native_id": p["native_id"],
            "metrics": p["metrics"],
            "model_output": [{"continuation": p["final_text"]}],
            "label": p["label"],
        }
        for p in per_instance
    ]
    # mean over docs of every numeric metric present in all docs (as GenericMetric does)
    agg = {}
    if predictions:
        for k, v in predictions[0]["metrics"].items():
            if isinstance(v, (int, float, bool)) and all(
                isinstance(p["metrics"].get(k), (int, float, bool)) for p in predictions
            ):
                agg[k] = sum(float(p["metrics"][k]) for p in predictions) / len(predictions)
    if primary_metric in agg:
        agg["primary_score"] = agg[primary_metric]
    metrics = {
        "task_name": task_name,
        "task_idx": task_idx,
        "num_instances": len(predictions),
        "processing_time": cost.get("elapsed_seconds"),
        "current_date": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S UTC%z"),
        "metrics": agg,
        "cost": cost,
        "tot_config": run_config,
    }
    pred_file = task_file_name(output_dir, task_idx, task_name, "predictions.jsonl")
    with open(pred_file, "w", encoding="utf-8") as f:
        for p in predictions:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    metrics_file = task_file_name(output_dir, task_idx, task_name, "metrics.json")
    with open(metrics_file, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    return metrics


# ---------- evaluator label parsing ----------
def _clean_line(line):
    return line.strip().strip("*`#.:!\"' ").lower()


def parse_label(text, labels, prefer="first"):
    """Evaluator output -> one label.
    prefer='first': first line equal to a label (Game24 rule);
    prefer='last':  last non-empty line (official crosswords rule), then the Game24 rule.
    Fallback: the label word that appears LAST in the text (closest to the official
    last-line rule); else 'unknown'."""
    import re

    lines = [_clean_line(l) for l in (text or "").split("\n")]
    if prefer == "last":
        non_empty = [l for l in lines if l]
        if non_empty and non_empty[-1] in labels:
            return non_empty[-1]
    for l in lines:
        if l in labels:
            return l
    best, best_pos = "unknown", -1
    low = (text or "").lower()
    for lab in labels:
        for m in re.finditer(r"\b" + re.escape(lab) + r"\b", low):
            if m.start() > best_pos:
                best, best_pos = lab, m.start()
    return best
