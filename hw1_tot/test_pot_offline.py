# CENG467 HW1 - Eylül Keskin - 343078025

"""CPU-only unit tests for pot_game24.py (no model download, no GPU, no peft):
reward_24, submission choice, group advantages, batch / completion masks, log-prob alignment, the
clipped GRPO + k3 KL loss on toy tensors, completion trimming, and one full grpo_update() on a tiny
fake model with a toy "adapter". Needs torch + sympy.

Run from the repo root:  python -m unittest hw1_tot.test_pot_offline -v
"""
import contextlib
import math
import unittest

import torch

from hw1_tot import pot_game24 as pot


class TestReward(unittest.TestCase):
    P = "4 4 6 8"

    def test_correct(self):
        out = "4 + 8 = 12 (left: 4 6 12)\n6 - 4 = 2 (left: 2 12)\n2 * 12 = 24 (left: 24)\n" \
              "Answer: (6 - 4) * (4 + 8) = 24"
        self.assertEqual(pot.reward_24(self.P, out), 1.0)

    def test_right_numbers_close_value(self):
        # 4 + 4 + 6 + 8 = 22 -> 0.3 + 0.2 * (1 - 2/24)
        r = pot.reward_24(self.P, "Answer: 4 + 4 + 6 + 8 = 22")
        self.assertAlmostEqual(r, 0.3 + 0.2 * (1 - 2 / 24))

    def test_right_numbers_far_value(self):
        self.assertAlmostEqual(pot.reward_24(self.P, "Answer: 4 * 4 * 6 * 8"), 0.3)  # 768: closeness 0

    def test_right_numbers_fraction(self):
        # 8 / 3 + 3 * 8 = 26.67 (exact fraction via sympy)
        r = pot.reward_24("3 3 8 8", "Answer: 8 / 3 + 3 * 8")
        self.assertAlmostEqual(r, 0.3 + 0.2 * (1 - (80 / 3 - 24) / 24))
        self.assertEqual(pot.reward_24("3 3 8 8", "Answer: 8 / (3 - 8 / 3) = 24"), 1.0)

    def test_right_numbers_division_by_zero(self):
        d = pot.reward_details(self.P, "Answer: 6 / (4 - 4) * 8")
        self.assertIsNone(d["value"])
        self.assertAlmostEqual(d["reward"], 0.3)

    def test_wrong_numbers(self):
        self.assertAlmostEqual(pot.reward_24(self.P, "Answer: 6 * 4 = 24"), 0.1)
        self.assertAlmostEqual(pot.reward_24(self.P, "Answer: 40"), 0.1)  # extracted, but not an expression

    def test_nothing_extracted(self):
        self.assertEqual(pot.reward_24(self.P, ""), 0.0)
        self.assertEqual(pot.reward_24(self.P, "4 + 8 = 12 (left: 4 6 12)\nI give up"), 0.0)

    def test_other_puzzle_after_stop_is_ignored(self):
        out = "Answer: (4 + 8) * (6 - 4) = 24\nInput: 1 2 3 4\nAnswer: (1 + 2 + 3) * 4 = 24"
        self.assertEqual(pot.reward_24(self.P, out), 1.0)
        out = "Answer: 4 + 4 + 6 + 8 = 22\nInput: 1 2 3 4\nAnswer: (1 + 2 + 3) * 4 = 24"
        self.assertLess(pot.reward_24(self.P, out), 1.0)

    def test_latex_and_unicode(self):
        self.assertEqual(pot.reward_24(self.P, "**Answer:** $(4 + 8) \\times (6 - 4) = 24$"), 1.0)
        self.assertAlmostEqual(pot.reward_24(self.P, "Answer: 4 × 4 + 6 + 8"), 0.3 + 0.2 * (1 - 6 / 24))

    def test_unsafe_text_not_evaluated(self):
        self.assertIsNone(pot.expr_value("4 ** 4 ** 6 ** 8"))
        self.assertIsNone(pot.expr_value("__import__('os')"))
        self.assertIsNone(pot.expr_value(None))

    def test_range(self):
        outs = ["Answer: 4 + 4 + 6 + 8", "Answer: 6 * 4", "nope", "Answer: (6 - 4) * (4 + 8)",
                "Answer: 8 * 6 - 4 * 4", "Answer: 8 * (6 - 4) + 4 + 4"]
        for o in outs:
            r = pot.reward_24(self.P, o)
            self.assertTrue(r == 1.0 or 0.0 <= r <= 0.5, (o, r))

    def test_reward_matches_checker_correctness(self):
        # reward == 1.0 exactly when Game24._process_results would score the output as correct
        from hw1_tot.game24_checker import score_24_output

        outs = ["Answer: (6 - 4) * (4 + 8) = 24", "Answer: 4 + 4 + 6 + 8", "", "Answer: 6 * 4"]
        for o in outs:
            self.assertEqual(pot.reward_24(self.P, o) == 1.0, score_24_output(self.P, "Steps:\n" + o)["correct"])


class TestSelection(unittest.TestCase):
    def test_first_correct(self):
        self.assertEqual(pot.select_submission([0.1, 1.0, 0.4, 1.0]), 1)

    def test_highest_first_on_ties(self):
        self.assertEqual(pot.select_submission([0.1, 0.45, 0.3, 0.45]), 1)
        self.assertEqual(pot.select_submission([0.0, 0.0]), 0)


class TestAdvantages(unittest.TestCase):
    def test_values(self):
        adv, mean, std = pot.group_advantages([1.0, 0.0, 0.0, 0.0, 0.0])
        self.assertAlmostEqual(mean, 0.2)
        self.assertAlmostEqual(std, math.sqrt(0.2), places=6)  # unbiased std
        self.assertAlmostEqual(adv[0], 0.8 / (math.sqrt(0.2) + 1e-4), places=4)
        self.assertAlmostEqual(sum(adv), 0.0, places=5)

    def test_zero_variance(self):
        adv, _, std = pot.group_advantages([0.1, 0.1, 0.1])
        self.assertEqual(std, 0.0)
        self.assertTrue(all(a == 0.0 for a in adv))


class TestMasks(unittest.TestCase):
    def test_build_batch(self):
        ids, attn, cmask = pot.build_batch([1, 2, 3], [[4, 5], [6]], pad_id=0)
        self.assertEqual(ids.tolist(), [[1, 2, 3, 4, 5], [1, 2, 3, 6, 0]])
        self.assertEqual(attn.tolist(), [[1, 1, 1, 1, 1], [1, 1, 1, 1, 0]])
        self.assertEqual(cmask.tolist(), [[1, 1], [1, 0]])  # prompt and padding excluded

    def test_completion_logprobs_alignment(self):
        torch.manual_seed(0)
        B, T, V, P = 2, 6, 11, 3
        ids = torch.randint(0, V, (B, T))
        full = torch.randn(B, T, V)
        kept = full[:, P - 1:, :]  # what logits_to_keep = T - P + 1 returns
        lp = pot.completion_logprobs(kept, ids, P)
        self.assertEqual(lp.shape, (B, T - P))
        ref = torch.log_softmax(full, -1)
        for b in range(B):
            for j in range(T - P):
                # token at position P+j is predicted by the logits at position P+j-1
                self.assertAlmostEqual(float(lp[b, j]), float(ref[b, P + j - 1, ids[b, P + j]]), places=5)


class TestLoss(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.mask = torch.tensor([[1.0, 1.0, 1.0], [1.0, 0.0, 0.0]])
        self.adv = torch.tensor([1.0, -0.5])
        self.old = torch.randn(2, 3)

    def test_on_policy_no_kl(self):
        new = self.old.clone().requires_grad_(True)
        loss, st = pot.grpo_token_loss(new, self.old, self.old, self.adv, self.mask, 0.3, 0.0, norm_tokens=4.0)
        # ratio = 1 -> per token -A; mean over the 4 completion tokens: -(3*1 + 1*(-0.5)) / 4
        self.assertAlmostEqual(float(loss), -(3 * 1.0 - 0.5) / 4, places=6)
        self.assertEqual(st["tokens"], 4.0)
        self.assertEqual(st["clipped_tokens"], 0.0)

    def test_masked_positions_get_no_gradient(self):
        new = (self.old + 0.1 * torch.randn(2, 3)).requires_grad_(True)
        ref = self.old + 0.2
        loss, _ = pot.grpo_token_loss(new, self.old, ref, self.adv, self.mask, 0.3, 0.02, norm_tokens=4.0)
        loss.backward()
        self.assertTrue(torch.all(new.grad[1, 1:] == 0))  # padding
        self.assertTrue(torch.all(new.grad[0] != 0))
        self.assertTrue(new.grad[1, 0] != 0)

    def test_padding_values_do_not_matter(self):
        new = self.old + 0.1
        l1, _ = pot.grpo_token_loss(new, self.old, self.old, self.adv, self.mask, 0.3, 0.02, 4.0)
        new2, old2 = new.clone(), self.old.clone()
        new2[1, 1:] = 50.0  # garbage at padded positions
        old2[1, 1:] = -50.0
        l2, _ = pot.grpo_token_loss(new2, old2, self.old, self.adv, self.mask, 0.3, 0.02, 4.0)
        self.assertAlmostEqual(float(l1), float(l2), places=6)

    def test_clipping(self):
        mask = torch.ones(2, 1)
        old = torch.zeros(2, 1)
        new = torch.full((2, 1), math.log(2.0), requires_grad=True)  # ratio = 2
        adv = torch.tensor([1.0, -1.0])
        loss, st = pot.grpo_token_loss(new, old, new.detach(), adv, mask, 0.3, 0.0, norm_tokens=2.0)
        # A > 0: min(2A, 1.3A) = 1.3 (clipped, no gradient); A < 0: min(-2, -1.3) = -2 (unclipped)
        self.assertAlmostEqual(float(loss), (-1.3 + 2.0) / 2, places=5)
        loss.backward()
        self.assertEqual(float(new.grad[0, 0]), 0.0)
        self.assertNotEqual(float(new.grad[1, 0]), 0.0)
        self.assertEqual(st["clipped_tokens"], 1.0)

    def test_k3_kl(self):
        mask = torch.ones(1, 2)
        new = torch.tensor([[-1.0, -2.0]])
        ref = torch.tensor([[-1.5, -2.0]])
        loss, st = pot.grpo_token_loss(new, new, ref, torch.zeros(1), mask, 0.3, 1.0, norm_tokens=2.0)
        d = -0.5  # ref - new on token 0; token 1 has KL 0
        self.assertAlmostEqual(float(loss), (math.exp(d) - d - 1) / 2, places=6)
        self.assertGreater(st["kl_sum"], 0.0)

    def test_micro_batches_sum_to_full_batch(self):
        torch.manual_seed(1)
        B, C = 3, 4
        new, old, ref = torch.randn(B, C), torch.randn(B, C), torch.randn(B, C)
        mask = torch.tensor([[1, 1, 1, 1], [1, 1, 0, 0], [1, 0, 0, 0]], dtype=torch.float32)
        adv = torch.tensor([0.7, -1.2, 0.5])
        n = float(mask.sum())
        full, _ = pot.grpo_token_loss(new, old, ref, adv, mask, 0.3, 0.02, n)
        parts = sum(float(pot.grpo_token_loss(new[s], old[s], ref[s], adv[s], mask[s], 0.3, 0.02, n)[0])
                    for s in [slice(0, 1), slice(1, 3)])
        self.assertAlmostEqual(float(full), parts, places=5)


class TestTrim(unittest.TestCase):
    VOCAB = {1: "2 + 2", 2: "\n", 3: "Input", 4: ":", 5: " 1 2", 7: "Answer: x"}
    EOS = {9, 0}  # 9 = <|im_end|>, 0 = pad / <|endoftext|>

    def decode(self, ids):
        return "".join(self.VOCAB.get(t, "") for t in ids)

    def test_stop_string(self):
        kept, how = pot.trim_completion([1, 2, 7, 2, 3, 4, 5, 0, 0], self.EOS, self.decode)
        self.assertEqual((kept, how), ([1, 2, 7, 2, 3, 4], "stop"))  # shortest prefix holding "\nInput:"
        self.assertEqual(pot.cut_text(self.decode(kept)), "2 + 2\nAnswer: x")

    def test_eos(self):
        kept, how = pot.trim_completion([1, 2, 7, 9, 0, 0], self.EOS, self.decode)
        self.assertEqual((kept, how), ([1, 2, 7, 9], "eos"))  # EOS kept: the policy sampled it

    def test_length(self):
        kept, how = pot.trim_completion([1, 2, 7, 2, 1], self.EOS, self.decode)
        self.assertEqual((kept, how), ([1, 2, 7, 2, 1], "length"))


class TestSeedsAndPrompt(unittest.TestCase):
    def test_seeds_unique(self):
        seeds = {pot.round_seed(1234, i, r) for i in range(100) for r in range(0, 5)}
        self.assertEqual(len(seeds), 100 * 5)
        self.assertEqual(pot.round_seed(1234, 3, 1), 1234 * 1000 + 31)

    def test_format_prompt(self):
        class Tok:
            def apply_chat_template(self, messages, **kw):
                self.kw = kw
                return "<user>" + messages[0]["content"] + "<assistant><think>\n\n</think>\n\n"

        tok = Tok()
        s = pot.format_prompt(tok, "Qwen/Qwen3-1.7B", "1 2 3 4")
        self.assertTrue(s.endswith("Input: 1 2 3 4\n<assistant><think>\n\n</think>\n\nSteps:\n"))
        self.assertIs(tok.kw["enable_thinking"], False)
        self.assertTrue(s.startswith("<user>Use numbers and basic arithmetic"))


# ---------------------------------------------------------------- full update on a toy model
class ToyLM(torch.nn.Module):
    """Tiny causal "LM": logits = base(emb) + delta(emb); delta plays the LoRA adapter (zero at start,
    the only trainable part), disable_adapter() switches it off like peft does."""

    def __init__(self, V=8, D=6):
        super().__init__()
        self.emb = torch.nn.Embedding(V, D)
        self.base = torch.nn.Linear(D, V)
        self.delta = torch.nn.Linear(D, V, bias=False)
        torch.nn.init.zeros_(self.delta.weight)
        for p in list(self.emb.parameters()) + list(self.base.parameters()):
            p.requires_grad_(False)
        self.adapter_on = True
        self.calls = 0

    @contextlib.contextmanager
    def disable_adapter(self):
        self.adapter_on = False
        try:
            yield
        finally:
            self.adapter_on = True

    def forward(self, input_ids, attention_mask=None, use_cache=False, logits_to_keep=0):
        self.calls += input_ids.shape[0]
        h = self.emb(input_ids)
        logits = self.base(h) + (self.delta(h) if self.adapter_on else 0.0)
        if logits_to_keep:
            logits = logits[:, -logits_to_keep:, :]
        return type("Out", (), {"logits": logits})()


class Args:
    epochs, clip, kl_beta, max_grad_norm, micro_batch_size = 3, 0.3, 0.02, 1.0, 2


class TestGrpoUpdate(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.model = ToyLM()
        self.opt = torch.optim.AdamW([self.model.delta.weight], lr=0.05, weight_decay=0.0)
        self.prompt = [1, 2, 3]
        self.comps = [[4, 4, 5], [6, 7], [6], [7, 7, 7]]

    def seq_logprob(self, comp):
        ids, attn, _ = pot.build_batch(self.prompt, [comp], 0)
        with torch.no_grad():
            return float(pot._forward_logprobs(self.model, ids, attn, len(self.prompt)).sum())

    def test_update_moves_policy_and_counts_passes(self):
        before = self.seq_logprob(self.comps[0])
        self.model.calls = 0
        info = pot.grpo_update(self.model, self.opt, self.prompt, self.comps, [1.0, 0.1, 0.0, 0.3], Args, 0)
        G, E = len(self.comps), Args.epochs
        self.assertEqual(info["status"], "updated")
        self.assertEqual(info["train_forward_passes"], 2 * G + E * G)  # old + ref + policy, per sequence
        self.assertEqual(info["train_backward_passes"], E * G)
        self.assertEqual(self.model.calls, 2 * G + E * G)
        self.assertEqual(info["optimizer_steps"], E)
        self.assertEqual(info["train_tokens"], (2 + E) * sum(len(self.prompt) + len(c) for c in self.comps))
        self.assertAlmostEqual(info["epochs"][0]["kl"], 0.0, places=6)  # adapter starts at zero = reference
        self.assertGreater(self.seq_logprob(self.comps[0]), before)  # best completion became more likely
        self.assertFalse(self.model.training)

    def test_zero_variance_skips(self):
        w = self.model.delta.weight.clone()
        self.model.calls = 0
        info = pot.grpo_update(self.model, self.opt, self.prompt, self.comps, [0.1] * 4, Args, 0)
        self.assertEqual(info["status"], "skipped_zero_variance")
        self.assertEqual(info["train_forward_passes"] + info["train_backward_passes"], 0)
        self.assertEqual(self.model.calls, 0)
        self.assertTrue(torch.equal(w, self.model.delta.weight))


if __name__ == "__main__":
    unittest.main()
