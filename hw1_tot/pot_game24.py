# CENG467 HW1 - Eylül Keskin - 343078025

"""Policy of Thoughts (PoT) for Game of 24: test-time GRPO on a fresh LoRA adapter per puzzle.

Per instance (puzzle):
  1. fresh LoRA adapter (r=8, alpha=16, dropout 0, q/k/v/o_proj) + fresh AdamW
  2. for round r = 1..R:
       sample G completions of the Part 1 CoT prompt in one batch (temperature 0.7)
       reward each completion with reward_24 (checker-based, no gold answer)
       any reward == 1.0 -> stop, submit the first correct completion
       else (r < R and not --no-update): GRPO update of the adapter for E epochs
  3. no success -> submit the highest-reward completion of the LAST round (ties: first)
  4. the adapter is thrown away (peft unload) before the next instance

Reuses from Parts 1-2: data loading and Game24._process_results (game24_task.py), cot_prompt
(game24_prompts.py), the checker (game24_checker.py), the chat-template / prefill handling, the
calls.jsonl log, the checkpoint/--resume logic and the OLMES-format output writer (tot_common.py).
Backend: HF transformers + peft (LoRA training needs gradients, so no vLLM).

Colab example:
  python -m hw1_tot.pot_game24 --model Qwen/Qwen3-1.7B --split test --limit 20 \
      --output-dir workspace/part3/qwen/pot_update
"""
import argparse
import json
import math
import os
import re
import time

from hw1_tot.game24_checker import _clean_expr, check_24, extract_24_answer
from hw1_tot.game24_prompts import cot_prompt
from hw1_tot.tot_common import TEMPERATURE, JsonlLog, Run, set_seed, task_file_name, write_olmes_outputs

TASK_NAME = "game24_pot"
PREFIX = "Steps:\n"  # assistant prefill, identical to the Part 1 CoT run
STOP = "\nInput:"  # Part 1 stop sequence (model starts inventing a new few-shot example)
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj"]
ADV_EPS = 1e-4  # advantage = (R - mean) / (std + eps)


# ================================================================ reward (pure, unit-tested)
_SAFE_EXPR = re.compile(r"^[\d\s+\-*/().]+$")  # only numbers, + - * / and brackets reach sympy


def expr_value(expr):
    """Numeric value of an arithmetic expression, or None (unparsable, division by zero, unsafe text)."""
    import sympy

    expr = _clean_expr(expr or "")
    if not expr or len(expr) > 200 or not _SAFE_EXPR.match(expr) or "**" in expr:
        return None
    try:
        val = sympy.sympify(expr, rational=True)  # exact fractions, like check_24
        if not val.is_number or not val.is_finite:  # e.g. zoo for 6 / (2 - 2)
            return None
        val = float(val)
    except Exception:
        return None
    return val if math.isfinite(val) else None


def reward_details(puzzle, output):
    """Model output (without the prefill) -> dict(reward, extracted, correct, value, numbers_ok).

    1.0                                      expression is correct (check_24)
    0.3 + 0.2 * max(0, 1 - |value-24|/24)    expression uses exactly the puzzle numbers but is not 24
                                             (value 0 / unparsable -> 0.3)
    0.1                                      something was extracted but with other numbers
    0.0                                      nothing extracted
    The prefill "Steps:\\n" is re-added before extraction, exactly as Game24._process_results does."""
    expr = extract_24_answer(PREFIX + (output or ""), puzzle)
    d = {"extracted": expr, "correct": False, "value": None, "numbers_ok": False, "reward": 0.0}
    if expr is None:
        return d
    if check_24(puzzle, expr):
        d.update(correct=True, numbers_ok=True, value=24.0, reward=1.0)
        return d
    if sorted(re.findall(r"\d+", _clean_expr(expr))) == sorted(re.findall(r"\d+", puzzle)):
        val = expr_value(expr)
        closeness = 0.0 if val is None else max(0.0, 1.0 - abs(val - 24.0) / 24.0)
        d.update(numbers_ok=True, value=val, reward=0.3 + 0.2 * closeness)
        return d
    d["reward"] = 0.1
    return d


def reward_24(puzzle, output):
    return reward_details(puzzle, output)["reward"]


def select_submission(rewards):
    """Index of the first reward == 1.0, else of the highest reward (ties: first)."""
    for i, r in enumerate(rewards):
        if r == 1.0:
            return i
    return max(range(len(rewards)), key=lambda i: (rewards[i], -i))


# ================================================================ GRPO pieces (pure, unit-tested)
def group_advantages(rewards, eps=ADV_EPS):
    """Group-relative advantages A = (R - mean) / (std + eps); std = sample std (unbiased, as in TRL).
    Returns (advantages list, mean, std)."""
    import torch

    r = torch.tensor(rewards, dtype=torch.float32)
    mean = r.mean()
    std = r.std() if len(rewards) > 1 else torch.tensor(0.0)
    adv = (r - mean) / (std + eps)
    return adv.tolist(), float(mean), float(std)


def build_batch(prompt_ids, completions, pad_id):
    """Shared prompt + G completions -> right-padded tensors.
    Returns input_ids (B, P+C), attention_mask (B, P+C) and comp_mask (B, C), where comp_mask[b, j] = 1
    iff input_ids[b, P+j] is a real completion token (prompt tokens and padding are excluded)."""
    import torch

    P = len(prompt_ids)
    C = max(len(c) for c in completions)
    B = len(completions)
    input_ids = torch.full((B, P + C), pad_id, dtype=torch.long)
    attn = torch.zeros((B, P + C), dtype=torch.long)
    comp_mask = torch.zeros((B, C), dtype=torch.float32)
    for b, c in enumerate(completions):
        input_ids[b, :P] = torch.tensor(prompt_ids, dtype=torch.long)
        input_ids[b, P:P + len(c)] = torch.tensor(c, dtype=torch.long)
        attn[b, :P + len(c)] = 1
        comp_mask[b, :len(c)] = 1.0
    return input_ids, attn, comp_mask


def completion_logprobs(kept_logits, input_ids, prompt_len):
    """kept_logits = logits of positions P-1 .. T-1 (shape (B, T-P+1, V), from logits_to_keep=T-P+1).
    Position t predicts token t+1, so kept_logits[:, :-1] predicts input_ids[:, P:].
    Returns per-token log-probs of the completion tokens, shape (B, T-P), in float32."""
    import torch

    logits = kept_logits[:, :-1, :].float()
    targets = input_ids[:, prompt_len:]
    picked = torch.gather(logits, -1, targets.unsqueeze(-1)).squeeze(-1)
    return picked - torch.logsumexp(logits, dim=-1)


def grpo_token_loss(new_lp, old_lp, ref_lp, adv, comp_mask, clip, beta, norm_tokens):
    """Clipped GRPO objective with a k3 KL penalty, token level.
    per token:  -min(ratio * A, clip(ratio, 1-clip, 1+clip) * A) + beta * (exp(ref-new) - (ref-new) - 1)
    Returned loss = sum over completion tokens (mask) / norm_tokens. With norm_tokens = number of completion
    tokens of the WHOLE group, summing the micro-batch losses gives the exact group token mean.
    Returns (loss, stats dict of sums for logging)."""
    import torch

    # log-ratios are masked BEFORE exp: padded positions give ratio 1 / KL 0 instead of a possible inf * 0 = nan
    ratio = torch.exp((new_lp - old_lp) * comp_mask)
    a = adv.unsqueeze(-1)  # (B, 1): one advantage per sequence, broadcast over its tokens
    unclipped = ratio * a
    clipped = torch.clamp(ratio, 1.0 - clip, 1.0 + clip) * a
    pg = -torch.minimum(unclipped, clipped)
    log_r = (ref_lp - new_lp) * comp_mask
    kl = torch.exp(log_r) - log_r - 1.0  # k3 estimator, >= 0
    per_tok = pg + beta * kl
    loss = (per_tok * comp_mask).sum() / norm_tokens
    with torch.no_grad():
        stats = {
            "pg_sum": float((pg * comp_mask).sum()),
            "kl_sum": float((kl * comp_mask).sum()),
            # tokens where the clipped branch is selected (its gradient is cut)
            "clipped_tokens": float(((clipped < unclipped).float() * comp_mask).sum()),
            "tokens": float(comp_mask.sum()),
        }
    return loss, stats


def trim_completion(ids, eos_ids, decode, stop=STOP):
    """Generated ids (padded after the end) -> (kept ids, ended_by).
    - stop string in the text before the first EOS/pad: keep the shortest prefix whose text contains it
      (the stop tokens are kept: they were sampled by the policy)
    - else EOS/pad found: keep up to and including that EOS token (a real end of the turn)
    - else: max_new_tokens reached
    `decode` maps a list of ids to text (skip special tokens)."""
    end = next((k for k, t in enumerate(ids) if t in eos_ids), None)
    body = list(ids[:end]) if end is not None else list(ids)
    if stop in decode(body):
        lo, hi = 1, len(body)  # smallest k with stop in decode(body[:k]) (monotone in k)
        while lo < hi:
            mid = (lo + hi) // 2
            if stop in decode(body[:mid]):
                hi = mid
            else:
                lo = mid + 1
        return body[:lo], "stop"
    if end is not None:
        return body + [ids[end]], "eos"
    return body, "length"


def cut_text(text, stop=STOP):
    """Text the checker sees: everything before the stop string (as vLLM / OLMES return it)."""
    return text.split(stop)[0]


def round_seed(seed, instance_idx, rnd):
    """Sampling seed of round rnd of instance instance_idx (same with and without --no-update)."""
    return seed * 1000 + instance_idx * 10 + rnd


# ================================================================ model side
def format_prompt(tokenizer, model_name, puzzle):
    """Same string as the Part 1 CoT request: one user message (whole few-shot CoT prompt), Qwen3 thinking
    off, assistant prefill "Steps:\\n". For Qwen3 the template itself writes the empty think block, so this
    equals the Part 1 prefix '<think>\\n\\n</think>\\n\\nSteps:\\n'."""
    messages = [{"role": "user", "content": cot_prompt.format(input=puzzle)}]
    kwargs = {"tokenize": False, "add_generation_prompt": True}
    if "qwen3" in model_name.lower():
        kwargs["enable_thinking"] = False
    return tokenizer.apply_chat_template(messages, **kwargs) + PREFIX


def load_model(model_name, dtype):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_name, dtype=getattr(torch, dtype), device_map={"": 0} if torch.cuda.is_available() else None)
    model.config.use_cache = False  # training; generate() passes use_cache=True explicitly
    # recompute activations in backward: needed for 768-token completions on a 24 GB L4
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    return model, tok


def eos_token_ids(model, tok):
    ids = model.generation_config.eos_token_id
    ids = set(ids if isinstance(ids, (list, tuple)) else [ids])
    ids.update(t for t in [tok.eos_token_id, tok.pad_token_id] if t is not None)
    return ids


def seed_all(s):
    import torch

    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


def sample_group(model, tok, prompt_ids, args, eos_ids):
    """G samples of the same prompt in ONE generate() call. Returns a list of dicts
    {ids, text, ended_by, output_tokens}."""
    import torch

    device = next(model.parameters()).device
    inp = torch.tensor([prompt_ids] * args.group_size, dtype=torch.long, device=device)
    model.eval()
    with torch.no_grad():
        out = model.generate(
            input_ids=inp, attention_mask=torch.ones_like(inp),
            do_sample=True, temperature=TEMPERATURE,
            top_p=1.0, top_k=0,  # pure temperature sampling, as the vLLM SamplingParams of Parts 1-2
            max_new_tokens=args.max_new_tokens, stop_strings=[STOP], tokenizer=tok,
            pad_token_id=tok.pad_token_id, use_cache=True)
    gen = out[:, len(prompt_ids):].tolist()

    def decode(ids):
        return tok.decode(ids, skip_special_tokens=True)

    samples = []
    for ids in gen:
        kept, ended_by = trim_completion(ids, eos_ids, decode)
        samples.append({"ids": kept, "text": cut_text(decode(kept)), "ended_by": ended_by,
                        "output_tokens": len(kept)})
    return samples


def _forward_logprobs(model, input_ids, attn, prompt_len):
    out = model(input_ids=input_ids, attention_mask=attn, use_cache=False,
                logits_to_keep=input_ids.shape[1] - prompt_len + 1)
    return completion_logprobs(out.logits, input_ids, prompt_len)


def grpo_update(model, optimizer, prompt_ids, completions, rewards, args, pad_id):
    """One GRPO update (E epochs) of the current LoRA adapter on one group.
    Returns an info dict (status, advantages, per-epoch stats, pass / token counts)."""
    import torch

    adv, mean, std = group_advantages(rewards)
    info = {"status": "updated", "advantages": adv, "reward_mean": mean, "reward_std": std,
            "train_forward_passes": 0, "train_backward_passes": 0, "train_tokens": 0,
            "optimizer_steps": 0, "epochs": []}
    if std < 1e-6:  # float32 std of identical rewards is ~1e-8, not exactly 0
        info["status"] = "skipped_zero_variance"
        return info

    device = next(model.parameters()).device
    P = len(prompt_ids)
    mbs = args.micro_batch_size
    chunks = [list(range(i, min(i + mbs, len(completions)))) for i in range(0, len(completions), mbs)]
    batches = []
    for idx in chunks:
        ids, attn, cmask = build_batch(prompt_ids, [completions[i] for i in idx], pad_id)
        batches.append({"idx": idx, "ids": ids.to(device), "attn": attn.to(device), "cmask": cmask.to(device),
                        "adv": torch.tensor([adv[i] for i in idx], dtype=torch.float32, device=device),
                        "seq_tokens": int(attn.sum())})
    norm_tokens = float(sum(len(c) for c in completions))  # completion tokens of the whole group

    # old policy (current adapter) and reference (base model, adapter disabled): one no-grad pass each
    model.eval()
    with torch.no_grad():
        for b in batches:
            b["old"] = _forward_logprobs(model, b["ids"], b["attn"], P)
            with model.disable_adapter():
                b["ref"] = _forward_logprobs(model, b["ids"], b["attn"], P)
            n = len(b["idx"])
            info["train_forward_passes"] += 2 * n  # counted per sequence
            info["train_tokens"] += 2 * b["seq_tokens"]

    params = [p for p in model.parameters() if p.requires_grad]
    model.train()  # dropout is 0 everywhere; train mode switches gradient checkpointing on
    for epoch in range(args.epochs):
        optimizer.zero_grad(set_to_none=True)
        tot = {"loss": 0.0, "pg_sum": 0.0, "kl_sum": 0.0, "clipped_tokens": 0.0, "tokens": 0.0}
        for b in batches:  # gradient accumulation over micro-batches
            new = _forward_logprobs(model, b["ids"], b["attn"], P)
            loss, st = grpo_token_loss(new, b["old"], b["ref"], b["adv"], b["cmask"],
                                       args.clip, args.kl_beta, norm_tokens)
            loss.backward()
            n = len(b["idx"])
            info["train_forward_passes"] += n
            info["train_backward_passes"] += n
            info["train_tokens"] += b["seq_tokens"]
            tot["loss"] += float(loss)
            for k in ["pg_sum", "kl_sum", "clipped_tokens", "tokens"]:
                tot[k] += st[k]
        grad_norm = torch.nn.utils.clip_grad_norm_(params, args.max_grad_norm)
        optimizer.step()
        info["optimizer_steps"] += 1
        info["epochs"].append({"epoch": epoch + 1, "loss": tot["loss"], "pg": tot["pg_sum"] / tot["tokens"],
                               "kl": tot["kl_sum"] / tot["tokens"],
                               "clip_frac": tot["clipped_tokens"] / tot["tokens"],
                               "grad_norm": float(grad_norm)})
    optimizer.zero_grad(set_to_none=True)
    model.eval()
    return info


def new_adapter(base_model, args, init_seed):
    """Fresh LoRA adapter (B = 0, so the adapted model starts identical to the base model) + fresh AdamW."""
    import torch
    from peft import LoraConfig, get_peft_model

    seed_all(init_seed)  # reproducible A init
    cfg = LoraConfig(r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=0.0,
                     target_modules=LORA_TARGETS, bias="none", task_type="CAUSAL_LM")
    model = get_peft_model(base_model, cfg)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    return model, opt


# ================================================================ one instance
def run_instance(base_model, tok, args, doc, idx, eos_ids, run, rounds_log):
    """PoT on one puzzle. Returns (result dict for the checkpoint, base model with the adapter removed)."""
    t0 = time.time()
    puzzle = doc["puzzle"]
    prompt_ids = tok(format_prompt(tok, args.model, puzzle), add_special_tokens=False)["input_ids"]
    model, opt = new_adapter(base_model, args, round_seed(args.seed, idx, 0))
    cost = {"gen_calls": 0, "prompt_tokens": 0, "output_tokens": 0, "train_forward_passes": 0,
            "train_backward_passes": 0, "train_tokens": 0, "optimizer_steps": 0, "updates": 0,
            "skipped_updates": 0}
    solved_round, final, acc_round1, last = None, None, 0.0, None

    for rnd in range(1, args.rounds + 1):
        s = round_seed(args.seed, idx, rnd)
        seed_all(s)
        tg = time.time()
        samples = sample_group(model, tok, prompt_ids, args, eos_ids)
        gen_seconds = time.time() - tg
        for smp in samples:
            smp.update(reward_details(puzzle, smp["text"]))
        rewards = [smp["reward"] for smp in samples]

        # calls.jsonl: one row per generated sample (same fields as the ToT driver + PoT fields)
        run.batches.append({"batch_id": len(run.batches) + 1, "n_calls": len(samples), "n_requests": len(samples),
                            "seconds": round(gen_seconds, 3)})
        records = []
        for j, smp in enumerate(samples):
            rec = {"batch_id": len(run.batches), "call_type": "pot_sample", "instance_id": str(doc["id"]),
                   "node_id": None, "round": rnd, "sample_idx": j, "seed": s, "n_samples": 1,
                   "max_new_tokens": args.max_new_tokens, "cache_hit": False,
                   "prompt_tokens": len(prompt_ids), "output_tokens": smp["output_tokens"],
                   "sample_output_tokens": [smp["output_tokens"]], "ended_by": smp["ended_by"],
                   "reward": smp["reward"], "extracted": smp["extracted"], "correct": smp["correct"],
                   "adapter_updates_before": cost["updates"], "outputs": [smp["text"]]}
            run.add_call_stats(rec)
            records.append(rec)
        run.calls_log.write_many(records)
        cost["gen_calls"] += len(samples)
        cost["prompt_tokens"] += len(prompt_ids) * len(samples)  # full prompt counted per sample
        cost["output_tokens"] += sum(smp["output_tokens"] for smp in samples)

        solved = any(r == 1.0 for r in rewards)
        if rnd == 1:
            acc_round1 = float(solved)
        upd = {"status": "none"}
        if solved:
            upd["status"] = "solved"
        elif rnd < args.rounds and not args.no_update:
            upd = grpo_update(model, opt, prompt_ids, [smp["ids"] for smp in samples], rewards, args,
                              tok.pad_token_id)
            for k in ["train_forward_passes", "train_backward_passes", "train_tokens", "optimizer_steps"]:
                cost[k] += upd[k]
            if upd["status"] == "updated":
                cost["updates"] += 1
            else:
                cost["skipped_updates"] += 1
        elif rnd < args.rounds:
            upd["status"] = "no_update_flag"
        else:
            upd["status"] = "last_round"

        mean = sum(rewards) / len(rewards)
        std = (sum((r - mean) ** 2 for r in rewards) / (len(rewards) - 1)) ** 0.5 if len(rewards) > 1 else 0.0
        rounds_log.write({
            "instance_id": str(doc["id"]), "puzzle": puzzle, "round": rnd, "seed": s, "rewards": rewards,
            "reward_mean": mean, "reward_std": std, "update": upd["status"],
            "advantages": upd.get("advantages"), "epochs": upd.get("epochs"),
            "gen_seconds": round(gen_seconds, 3),
            "outputs": [{"text": smp["text"], "reward": smp["reward"], "extracted": smp["extracted"],
                         "correct": smp["correct"], "value": smp["value"], "ended_by": smp["ended_by"],
                         "output_tokens": smp["output_tokens"]} for smp in samples],
        })
        last = samples
        print(f"[pot_game24] inst {idx} ({puzzle}) round {rnd}: rewards={[round(r, 3) for r in rewards]} "
              f"update={upd['status']}", flush=True)
        if solved:
            solved_round = rnd
            final = samples[select_submission(rewards)]
            break

    if final is None:  # no round succeeded: best candidate of the last round
        final = last[select_submission([smp["reward"] for smp in last])]

    base_model = model.unload()  # remove the LoRA layers (no merge): adapter thrown away
    if hasattr(base_model, "peft_config"):
        del base_model.peft_config  # left behind by peft; the next get_peft_model would see a "PEFT model"
    del opt
    import torch

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    cost["elapsed_seconds"] = time.time() - t0
    result = {"final_text": final["text"], "final_reward": final["reward"], "solved_round": solved_round,
              "acc_round1": acc_round1, "rounds_run": rnd, "cost": cost}
    return result, base_model


# ================================================================ driver
def build_config(args):
    return {
        "method": "pot_grpo_lora", "task": "game24", "model": args.model, "seed": args.seed,
        "split": args.split, "limit": args.limit, "dtype": args.dtype, "backend": "hf_transformers+peft",
        "group_size": args.group_size, "rounds": args.rounds, "epochs": args.epochs, "lr": args.lr,
        "lora_r": args.lora_r, "lora_alpha": args.lora_alpha, "lora_dropout": 0.0, "lora_targets": LORA_TARGETS,
        "clip": args.clip, "kl_beta": args.kl_beta, "max_grad_norm": args.max_grad_norm,
        "micro_batch_size": args.micro_batch_size, "max_new_tokens": args.max_new_tokens,
        "no_update": args.no_update, "temperature": TEMPERATURE, "top_p": 1.0, "top_k": 0,
        "stop": [STOP], "prefill": PREFIX, "prompt": "cot_prompt (Part 1 CoT, 5-shot)",
        "optimizer": "AdamW(weight_decay=0), fresh per instance", "adv_eps": ADV_EPS,
        "notes": {
            "docs": "first --limit puzzles of the split (doc ids 0..limit-1), not OLMES's random subsample",
            "seeds": "adapter init seed = seed*1000 + i*10; round r sampling seed = seed*1000 + i*10 + r "
                     "(i = doc index); identical with and without --no-update",
            "reward": "1.0 correct; 0.3 + 0.2*max(0, 1-|v-24|/24) if the puzzle numbers are used exactly once; "
                      "0.1 any other extracted answer; 0.0 no answer. Checker extractor on 'Steps:\\n' + output.",
            "loss": "token-level clipped GRPO + beta * k3 KL to the base model, mean over the completion "
                    "tokens of the whole group (prompt and padding masked); one optimizer step per epoch",
            "advantage": "(R - mean) / (std + 1e-4), unbiased group std; std == 0 -> update skipped",
            "passes": "train_forward_passes = old + ref + policy forwards, counted per sequence; recomputation "
                      "inside gradient checkpointing is not counted; train_tokens = prompt+completion tokens "
                      "of those forwards",
            "submission": "first correct sample; else highest-reward sample of the last round (ties: first)",
        },
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True)
    parser.add_argument("--split", choices=["validation", "test"], default="test")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--group-size", type=int, default=5)
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--lora-r", type=int, default=8)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--clip", type=float, default=0.3)
    parser.add_argument("--kl-beta", type=float, default=0.02)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--micro-batch-size", type=int, default=1)
    parser.add_argument("--max-new-tokens", type=int, default=768)
    parser.add_argument("--no-update", action="store_true", help="ablation: rounds of plain sampling, no GRPO")
    args = parser.parse_args(argv)

    set_seed(args.seed)
    config = build_config(args)
    run = Run(args.output_dir, config, resume=args.resume)
    rounds_log = JsonlLog(os.path.join(args.output_dir, "rounds.jsonl"))
    state = run.state or {"done": {}, "rounds_lines": 0}
    if run.state is None and rounds_log.n:
        raise RuntimeError(f"{args.output_dir} has rounds.jsonl but no checkpoint: use another --output-dir")
    rounds_log.truncate(state["rounds_lines"])  # drop rows of an interrupted instance

    from hw1_tot.game24_task import Game24

    # Part 1 CoT task config: same prefix re-added by _process_results -> same score as Parts 1-2
    task = Game24(task_name="game24", task_config={
        "split": args.split, "context_kwargs": {"method": "cot", "assistant_prefix": PREFIX}})
    task.download()
    docs = list(task.get_eval_docs())  # full split, ordered by doc id
    if args.limit is not None:
        docs = docs[:args.limit]

    todo = [(i, d) for i, d in enumerate(docs) if str(d["id"]) not in state["done"]]
    print(f"[pot_game24] {len(docs)} puzzles, {len(docs) - len(todo)} already done", flush=True)
    if todo:
        base_model, tok = load_model(args.model, args.dtype)
        eos_ids = eos_token_ids(base_model, tok)
        for i, doc in todo:
            iid = str(doc["id"])
            run.stats.pop(iid, None)  # partial stats of an interrupted instance
            result, base_model = run_instance(base_model, tok, args, doc, i, eos_ids, run, rounds_log)
            state["done"][iid] = result
            state["rounds_lines"] = rounds_log.n
            run.checkpoint(state)
            c = result["cost"]
            print(f"[pot_game24] inst {i} done: prompt_tokens/sample={c['prompt_tokens'] // max(c['gen_calls'], 1)} "
                  f"solved_round={result['solved_round']} "
                  f"final_reward={result['final_reward']:.3f} gen_calls={c['gen_calls']} "
                  f"updates={c['updates']} {c['elapsed_seconds']:.0f}s (total {run.elapsed():.0f}s)", flush=True)

    # ---- OLMES-format outputs (scored with Game24._process_results, as Parts 1-2)
    per_instance = []
    for doc_id, doc in enumerate(docs):
        res = state["done"][str(doc["id"])]
        metrics = dict(task._process_results(doc, [res["final_text"]]))
        metrics["acc_round1"] = res["acc_round1"]
        metrics["solved"] = float(res["solved_round"] is not None)
        metrics["solved_round"] = res["solved_round"]  # None if unsolved (not averaged)
        metrics["rounds_run"] = res["rounds_run"]
        metrics["final_reward"] = res["final_reward"]
        for k, v in res["cost"].items():
            metrics[f"cost_{k}"] = v
        per_instance.append({"doc_id": doc_id, "native_id": doc["id"], "metrics": metrics,
                             "final_text": res["final_text"], "label": doc["puzzle"]})
    cost = run.cost_summary([d["id"] for d in docs])
    n = max(len(docs), 1)
    for k in ["train_forward_passes", "train_backward_passes", "train_tokens", "optimizer_steps", "updates",
              "skipped_updates"]:
        cost[f"avg_{k}_per_instance"] = sum(state["done"][str(d["id"])]["cost"][k] for d in docs) / n
    metrics = write_olmes_outputs(args.output_dir, TASK_NAME, per_instance, config, cost, primary_metric="acc")

    # extra aggregate: mean solved round over solved instances only
    solved = [p["metrics"]["solved_round"] for p in per_instance if p["metrics"]["solved_round"] is not None]
    metrics["metrics"]["mean_solved_round"] = sum(solved) / len(solved) if solved else None
    metrics["metrics"]["num_solved"] = len(solved)
    with open(task_file_name(args.output_dir, 0, TASK_NAME, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in metrics["metrics"].items()})
    print(metrics["cost"])


if __name__ == "__main__":
    main()
