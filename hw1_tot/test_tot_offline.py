# Student ID: 343078025
# Name: Eylül Keskin

"""Offline unit tests for the ToT drivers (no GPU, no vLLM): a fake OLMES backend returns
scripted outputs. Run from the repo root:  python -m unittest hw1_tot.test_tot_offline -v
Optional: set TOT_REPO=<clone of princeton-nlp/tree-of-thought-llm> to also compare the
crosswords env against the official MiniCrosswordsEnv."""
import json
import os
import re
import shutil
import sys
import tempfile
import types
import unittest

from hw1_tot import tot_crosswords as cw
from hw1_tot import tot_game24 as g24
from hw1_tot.crosswords_checker import extract_crossword_board, score_crossword_output
from hw1_tot.game24_checker import score_24_output
from hw1_tot.tot_common import LLM, Run, parse_label, write_olmes_outputs


# ---------- fake model ----------
class FakeTokenizer:
    def __init__(self):
        self.last_kwargs = None

    def apply_chat_template(self, messages, **kwargs):
        self.last_kwargs = kwargs
        return "<user>" + messages[0]["content"] + "<assistant>"


class FakeBackend:
    """Mimics VLLM_Verbose.generate_until_verbose: one dict per request."""

    def __init__(self, responder, crash_after=None):
        self.tokenizer = FakeTokenizer()
        self.responder = responder
        self.n_generate = 0  # number of generate_until_verbose calls (= batches)
        self.n_requests = 0
        self.crash_after = crash_after
        self.seen_kwargs = []

    def generate_until_verbose(self, requests, disable_tqdm=False):
        if self.crash_after is not None and self.n_generate >= self.crash_after:
            raise RuntimeError("simulated Colab disconnect")
        self.n_generate += 1
        self.n_requests += len(requests)
        out = []
        for r in requests:
            self.seen_kwargs.append((r.generation_kwargs, tuple(r.stop_sequences)))
            user, prefix = r.context[len("<user>"):].split("<assistant>", 1)
            text = self.responder(user, prefix)
            out.append({"continuation": text, "num_tokens": len(text.split()),
                        "context_tokens": len(r.context.split())})
        return out


def make_run(tmp, config=None, resume=False):
    return Run(tmp, config or {"test": True}, resume=resume)


# ---------- Game24 fake responder ----------
PROPOSALS_24 = {
    "4 4 6 8": "4 + 8 = 12 (left: 4 6 12)\n4 * 4 = 16 (left: 6 8 16)\nThis line has no format\n"
               "4 + 8 = 12 (left: 4 6 12)\n6 - 4 = 2 (left: 2 4 8)",
    "4 6 12": "6 - 4 = 2 (left: 2 12)\n4 + 6 = 10 (left: 10 12)",
    "6 8 16": "16 + 8 = 24 (left: 6 24)",
    "2 4 8": "2 * 4 = 8 (left: 8 8)",
    "2 12": "2 * 12 = 24 (left: 24)\n12 / 2 = 6 (left: 6)",
    "10 12": "10 + 12 = 22 (left: 22)",
    "6 24": "24 / 6 = 4 (left: 4)",
    "8 8": "8 + 8 = 16 (left: 16)",
    "1 1 1 1": "1 + 1 = 2 (left: 1 1 2)",
    "1 1 2": "1 + 1 = 2 (left: 2 2)",
    "2 2": "2 + 2 = 4 (left: 4)",
}
VALUES_24 = {"4 6 12": "sure", "6 8 16": "likely", "2 4 8": "likely", "2 12": "sure", "10 12": "impossible",
             "6 24": "likely", "8 8": "impossible", "24": "sure", "6": "impossible", "22": "impossible",
             "4": "impossible", "16": "impossible", "1 1 2": "impossible", "2 2": "impossible"}


def responder_24(user, prefix):
    if "Possible next steps:" in user:
        nums = re.findall(r"Input: (.*)\nPossible next steps:", user)[-1]
        assert prefix == f"Input: {nums}\nPossible next steps:\n", repr(prefix)  # query block prefilled
        return PROPOSALS_24.get(nums, "")
    if user.startswith("Evaluate if given numbers can reach 24"):
        nums = user.strip().split("\n")[-1]
        assert prefix == nums + "\n", repr(prefix)
        return "some reasoning\n" + VALUES_24.get(nums, "??")
    if user.endswith("Judge:"):
        puzzle, answer = re.findall(r"Input: (.*)\nAnswer: (.*)\nJudge:$", user)[-1]
        assert prefix == f"Input: {puzzle}\nAnswer: {answer}\nJudge:\n", repr(prefix)
        return "sure"
    if prefix.startswith("Steps:"):
        return "Answer: (6 - 4) * (4 + 8) = 24"
    raise AssertionError("unexpected prompt: " + user[:80])


def scorer_24(doc, responses):
    """Same single-response branch as Game24._process_results (task class needs full OLMES deps)."""
    r = score_24_output(doc["puzzle"], responses[0])
    return {"acc": float(r["correct"]), "extract_fail": float(r["extract_fail"]), "extracted": r["extracted"]}


def scorer_cw(doc, responses):
    r = score_crossword_output(responses[0], doc["gold"])
    return {"letter": r["letter"], "word": r["word"], "game": r["game"], "extract_fail": float(r["extract_fail"])}


class TestGame24Parsing(unittest.TestCase):
    def test_current_numbers(self):
        self.assertEqual(g24.get_current_numbers("", "4 4 6 8"), "4 4 6 8")
        y = "4 + 8 = 12 (left: 4 6 12)\n6 - 4 = 2 (left: 2 12)\n"
        self.assertEqual(g24.get_current_numbers(y, "4 4 6 8"), "2 12")
        self.assertEqual(g24.get_current_numbers("2 * 12 = 24 (left: 24)\n", "x"), "24")

    def test_proposal_parsing(self):
        lines, info = g24.parse_proposals(PROPOSALS_24["4 4 6 8"], max_children=10)
        self.assertEqual(lines, ["4 + 8 = 12 (left: 4 6 12)", "4 * 4 = 16 (left: 6 8 16)", "6 - 4 = 2 (left: 2 4 8)"])
        self.assertEqual(info["no_left"], 1)
        self.assertEqual(info["duplicates"], 1)
        # no arithmetic check: a wrong step is still a child
        lines, _ = g24.parse_proposals("4 + 8 = 99 (left: 4 6 99)", 10)
        self.assertEqual(lines, ["4 + 8 = 99 (left: 4 6 99)"])
        lines, info = g24.parse_proposals(PROPOSALS_24["4 4 6 8"], max_children=2)
        self.assertEqual(len(lines), 2)
        self.assertEqual(info["capped"], 1)

    def test_label_parsing_and_value(self):
        self.assertEqual(parse_label("sure", g24.VALUE_LABELS), "sure")
        self.assertEqual(parse_label("10 + 14 = 24\nSure\nlikely", g24.VALUE_LABELS), "sure")  # first label line
        self.assertEqual(parse_label("**Impossible**", g24.VALUE_LABELS), "impossible")
        self.assertEqual(parse_label("it is unlikely, maybe impossible", g24.VALUE_LABELS), "impossible")
        self.assertEqual(parse_label("I think likely. or sure", g24.VALUE_LABELS), "sure")  # LAST word found
        self.assertEqual(parse_label("sure? 24 is likely. Not impossible, likely", g24.VALUE_LABELS), "likely")
        self.assertEqual(parse_label("it is unlikely", g24.VALUE_LABELS), "unknown")  # whole words only
        self.assertEqual(parse_label("no idea", g24.VALUE_LABELS), "unknown")
        labels, value = g24.score_value_outputs(["sure", "x\nlikely", "impossible"])
        self.assertEqual(labels, ["sure", "likely", "impossible"])
        self.assertAlmostEqual(value, 21.001)
        self.assertEqual(g24.score_value_outputs(["??", "", "nothing"])[1], 0)

    def test_prefill_in_config(self):
        a = types.SimpleNamespace(model="m", seed=1, split="validation", limit=None, dtype="float16",
                                  max_model_len=4096, gpu_memory_utilization=0.85, b=5, max_children=10,
                                  no_prune=False, no_backtrack=False, max_per_state=3, max_visited=100)
        c24 = g24.build_config(a)
        self.assertEqual(c24["prefill"]["propose"], "Input: {current_numbers}\nPossible next steps:\n")
        self.assertEqual(c24["prefill"]["value_last"], "Input: {puzzle}\nAnswer: {answer_expression}\nJudge:\n")
        self.assertEqual(g24.value_last_prefix("1 2 3 4", "1*2*3*4 = 24"), "Input: 1 2 3 4\nAnswer: 1*2*3*4 = 24\nJudge:\n")
        ccw = cw.build_config(a)
        self.assertEqual(ccw["prefill"], {"propose": "{first_id}. ", "value": "{clue}: {letters}\n"})
        self.assertEqual(ccw["generation"]["propose"], {"max_new_tokens": 256, "stop": ["\n\n"]})
        json.dumps(c24), json.dumps(ccw)  # saved with every run

    def test_official_zero_rule(self):
        self.assertTrue(g24.official_zero_rule("a\nb\nc\nd\n"))
        self.assertFalse(g24.official_zero_rule("a\nb\nc\nAnswer: x"))

    def test_select_best_stable(self):
        states = [{"id": i, "value": v} for i, v in enumerate([1, 20, 1, 20, 0.003])]
        self.assertEqual([s["id"] for s in g24.select_best(states, 3)], [1, 3, 0])
        self.assertEqual([s["id"] for s in g24.select_best(states, 1)], [1])


class TestLLMWrapper(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def test_chat_format(self):
        be = FakeBackend(lambda u, p: "")
        llm = LLM(be, "Qwen/Qwen3-1.7B", make_run(self.tmp))
        self.assertEqual(llm.format_prompt("hi", "Steps:\n"), "<user>hi<assistant>Steps:\n")
        self.assertIs(be.tokenizer.last_kwargs["enable_thinking"], False)
        llm2 = LLM(be, "allenai/OLMo-2-1124-7B-Instruct", make_run(self.tmp + "/b"))
        llm2.format_prompt("hi")
        self.assertNotIn("enable_thinking", be.tokenizer.last_kwargs)

    def test_cache_and_token_log(self):
        be = FakeBackend(lambda u, p: "one two three")
        run = make_run(self.tmp)
        llm = LLM(be, "m", run)
        call = {"call_type": "value", "instance_id": 7, "node_id": 1, "user_text": "a b",
                "n_samples": 3, "max_new_tokens": 5, "stop": []}
        out = llm.generate([call, dict(call, instance_id=8), dict(call, call_type="other")])
        self.assertEqual(out[0], ["one two three"] * 3)
        self.assertEqual(be.n_generate, 1)  # everything in one batch
        self.assertEqual(be.n_requests, 6)  # duplicate (same type+prompt+n) not sent again
        out2 = llm.generate([call])
        self.assertEqual(out2[0], out[0])
        self.assertEqual(be.n_generate, 1)  # pure cache hit -> no model call
        recs = run.calls_log.read()
        self.assertEqual([r["cache_hit"] for r in recs], [False, True, False, True])
        self.assertEqual(recs[0]["prompt_tokens"], 3 * len("<user>a b<assistant>".split()))
        self.assertEqual(recs[0]["output_tokens"], 9)
        self.assertEqual((recs[1]["prompt_tokens"], recs[1]["output_tokens"]), (0, 0))
        self.assertEqual(run.stats["7"]["calls"], 2)  # "value" + "other" (different call_type = new key)
        self.assertEqual(run.stats["7"]["cache_hits"], 1)
        self.assertEqual(run.stats["8"]["cache_hits"], 1)
        kw, stop = be.seen_kwargs[0]
        self.assertEqual(kw, {"do_sample": True, "temperature": 0.7, "max_gen_toks": 5})
        self.assertEqual(stop, ())

    def test_prefill_qwen3_after_empty_think_block(self):
        class QwenTok(FakeTokenizer):
            def apply_chat_template(self, messages, **kwargs):
                self.last_kwargs = kwargs
                think = "<think>\n\n</think>\n\n" if kwargs.get("enable_thinking") is False else ""
                return "<|im_start|>user\n" + messages[0]["content"] + "<|im_end|>\n<|im_start|>assistant\n" + think

        be = FakeBackend(lambda u, p: "")
        be.tokenizer = QwenTok()
        llm = LLM(be, "Qwen/Qwen3-1.7B", make_run(self.tmp))
        pre = g24.propose_prefix("4 6 12")
        self.assertTrue(llm.format_prompt("U", pre).endswith("</think>\n\n" + pre))

    def test_prefill_in_cache_key_and_prompt_tokens(self):
        seen = []
        be = FakeBackend(lambda u, p: seen.append(p) or "out")
        run = make_run(self.tmp)
        llm = LLM(be, "m", run)
        call = {"call_type": "value", "instance_id": 1, "node_id": 1, "user_text": "a b",
                "n_samples": 1, "max_new_tokens": 5, "stop": []}
        pre = g24.value_prefix("4 6 12")
        out = llm.generate([call, dict(call, assistant_prefix=pre)])
        self.assertEqual(be.n_requests, 2)  # same user text, different prefix -> different key
        self.assertEqual(seen, ["", pre])
        self.assertEqual(out[1], ["out"])  # only the generated text, without the prefix
        recs = run.calls_log.read()
        self.assertNotEqual(recs[0]["key"], recs[1]["key"])
        self.assertEqual(recs[1]["prompt_tokens"], len(("<user>a b<assistant>" + pre).split()))

    def test_olmes_output_format(self):
        per = [{"doc_id": 0, "native_id": 800, "metrics": {"acc": 1.0, "extracted": "x"}, "final_text": "t", "label": "1 2 3 4"},
               {"doc_id": 1, "native_id": 801, "metrics": {"acc": 0.0, "extracted": None}, "final_text": "", "label": "1 1 1 1"}]
        m = write_olmes_outputs(self.tmp, "game24_tot", per, {"b": 5}, {"elapsed_seconds": 1.0}, "acc")
        self.assertEqual(m["metrics"], {"acc": 0.5, "primary_score": 0.5})
        with open(os.path.join(self.tmp, "task-000-game24_tot-predictions.jsonl")) as f:
            p = json.loads(f.readline())
        self.assertEqual(set(p), {"doc_id", "native_id", "metrics", "model_output", "label"})
        self.assertEqual(p["model_output"], [{"continuation": "t"}])
        self.assertTrue(os.path.exists(os.path.join(self.tmp, "task-000-game24_tot-metrics.json")))


class TestGame24BFS(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.docs = [{"id": 800, "puzzle": "4 4 6 8"}, {"id": 801, "puzzle": "4 4 6 8"}, {"id": 802, "puzzle": "1 1 1 1"}]

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def _run(self, b, out_dir=None, crash_after=None, resume=False):
        out_dir = out_dir or self.tmp
        run = make_run(out_dir, {"b": b}, resume=resume)
        be = FakeBackend(responder_24, crash_after=crash_after)
        llm = LLM(be, "m", run)
        llm.rebuild_cache(run.calls_log.read())
        state = g24.run_bfs(llm, run, self.docs, b, 10, state=run.state)
        return run, be, state

    def test_bfs_b1_greedy_path_and_final(self):
        run, be, state = self._run(b=1)
        inst = state["instances"]["800"]
        self.assertEqual(len(inst["finals"]), 1)
        self.assertEqual(inst["finals"][0]["y"],
                         "4 + 8 = 12 (left: 4 6 12)\n6 - 4 = 2 (left: 2 12)\n2 * 12 = 24 (left: 24)\n"
                         "Answer: (6 - 4) * (4 + 8) = 24")
        self.assertEqual(be.n_generate, 3 * 2 + 2)  # per step: one propose batch + one value batch
        res = g24.collect_results(state, self.docs, scorer_24, run)
        self.assertEqual(res[0]["metrics"]["acc"], 1.0)
        self.assertEqual(res[0]["metrics"]["oracle_any"], 1.0)
        # 1 1 1 1 never reaches 24 -> no final answer -> extraction failure
        self.assertEqual(res[2]["final_text"], "")
        self.assertEqual(res[2]["metrics"]["extract_fail"], 1.0)
        self.assertEqual(res[2]["metrics"]["num_final_candidates"], 0)
        # identical puzzle 801: every call is a cache hit with 0 tokens
        self.assertEqual(run.stats["801"]["calls"], 0)
        self.assertGreater(run.stats["801"]["cache_hits"], 0)
        self.assertEqual(run.stats["801"]["prompt_tokens"], 0)
        self.assertEqual(res[1]["metrics"]["acc"], 1.0)

    def test_bfs_b3_keeps_more_and_node_log(self):
        run, be, state = self._run(b=3)
        nodes = [n for n in run.nodes_log.read() if n["instance_id"] == "800"]
        step1 = [n for n in nodes if n["step"] == 1]
        self.assertEqual([n["thought"] for n in step1],
                         ["4 + 8 = 12 (left: 4 6 12)", "4 * 4 = 16 (left: 6 8 16)", "6 - 4 = 2 (left: 2 4 8)"])
        self.assertEqual([n["value"] for n in step1], [60, 3, 3])
        self.assertTrue(all(n["kept"] for n in step1))
        for key in ["instance_id", "node_id", "parent_id", "depth", "thought", "eval_outputs", "value", "kept"]:
            self.assertIn(key, step1[0])
        self.assertEqual(len(step1[0]["eval_outputs"]), 3)
        step2 = [n for n in nodes if n["step"] == 2]
        kept2 = [n["thought"] for n in step2 if n["kept"]]
        # values 60 / 0.003 / 3 / 0.003 -> tie at 0.003 keeps generation order
        self.assertEqual(kept2, ["6 - 4 = 2 (left: 2 12)", "4 + 6 = 10 (left: 10 12)", "16 + 8 = 24 (left: 6 24)"])
        finals = [n for n in nodes if n["kind"] == "final"]
        self.assertEqual(len(finals), 1)  # only one state reached "left: 24"
        self.assertEqual(finals[0]["value"], 60)

    def test_final_without_answer_gets_zero(self):
        def resp(user, prefix):
            if prefix.startswith("Steps:"):
                return "I am not sure"
            return responder_24(user, prefix)

        run = make_run(self.tmp)
        llm = LLM(FakeBackend(resp), "m", run)
        state = g24.run_bfs(llm, run, self.docs[:1], 1, 10)
        f = state["instances"]["800"]["finals"][0]
        self.assertEqual(f["value"], 0)
        self.assertFalse(any(r["call_type"] == "value_last" for r in run.calls_log.read()))
        res = g24.collect_results(state, self.docs[:1], scorer_24, run)
        self.assertEqual(res[0]["metrics"]["extract_fail"], 1.0)

    def test_resume_after_crash(self):
        ref_run, _, ref_state = self._run(b=3, out_dir=os.path.join(self.tmp, "ref"))
        d = os.path.join(self.tmp, "crash")
        with self.assertRaises(RuntimeError):
            self._run(b=3, out_dir=d, crash_after=3)  # dies during step 2
        with self.assertRaises(RuntimeError):
            make_run(d, {"b": 3}, resume=False)  # refuses to overwrite
        run, be, state = self._run(b=3, out_dir=d, resume=True)
        self.assertEqual(state, ref_state)
        self.assertEqual(run.calls_log.n, ref_run.calls_log.n)  # no duplicated log lines
        self.assertEqual(run.nodes_log.n, ref_run.nodes_log.n)
        self.assertEqual(be.n_generate, 8 - 2)  # step 1 not recomputed


# ---------- crosswords ----------
CLUES = [f"clue{i}" for i in range(10)]


def expected_propose_prefix(user):
    """Independent re-derivation from the rendered prompt: first 'Unfilled:' line, else first 'Changed:' line."""
    for section in ("Unfilled:", "Changed:"):
        block = user.split("\n" + section + "\n")[1].split("\n\n")[0]
        lines = [l for l in block.split("\n") if l.strip()]
        if lines and re.match(r"^[hv][1-5]\. ", lines[0]):
            return lines[0][:4]
    return ""


def cw_responder(script_propose, script_value):
    """script_propose(board_str) -> text; script_value(input_line) -> label text."""

    def resp(user, prefix):
        if user.startswith("Let's play a 5 x 5 mini crossword"):
            assert prefix == expected_propose_prefix(user), repr(prefix)
            rows = user.split("Current Board:\n")[1].split("\n")[:5]
            text = script_propose("".join(rows))
            # a model continuing the prefill: drop the prefix if the script starts with it,
            # otherwise the prefixed first line is junk and the script follows on the next line
            return text[len(prefix):] if text.startswith(prefix) else "\n" + text
        if user.startswith("Evaluate if there exists a five letter word"):
            line = user.strip().split("\n")[-1]
            assert prefix == line + "\n", repr(prefix)  # prefill = the value_prompt input line
            return "thinking...\n" + script_value(line)
        raise AssertionError(user[:60])

    return resp


def cw_cfg(**kw):
    cfg = {"prune": True, "no_backtrack": False, "max_per_state": 3, "max_visited": 100}
    cfg.update(kw)
    return cfg


class TestCrosswordsEnv(unittest.TestCase):
    def test_render_exact(self):
        env = cw.CrosswordsEnv(CLUES)
        env.step("h1. agend")
        expected = ("Current Board:\nAGEND\n_____\n_____\n_____\n_____\n"
                    "\nUnfilled:\n" + "".join(f"h{i + 1}. clue{i}: _____\n" for i in range(1, 5))
                    + "v1. clue5: A____\nv2. clue6: G____\nv3. clue7: E____\nv4. clue8: N____\nv5. clue9: D____\n"
                    "\nFilled:\nh1. clue0: AGEND\n\nChanged:\n")
        self.assertEqual(env.render(), expected)

    def test_conflict_status(self):
        env = cw.CrosswordsEnv(CLUES)
        env.step("h1. agend")
        ok = cw.CrosswordsEnv(CLUES, env.board, env.status, env.steps)
        ok.step("v1. amass")  # agrees with the A already placed
        self.assertFalse(ok.has_conflict())
        bad = cw.CrosswordsEnv(CLUES, env.board, env.status, env.steps)
        bad.step("v1. xmass")  # overwrites A -> h1 becomes "changed"
        self.assertTrue(bad.has_conflict())
        self.assertEqual(bad.status[0], 2)
        self.assertEqual(bad.status[5], 1)

    def test_eval_inputs(self):
        env = cw.CrosswordsEnv(CLUES)
        env.step("h1. agend")
        self.assertEqual([e["input"] for e in env.eval_inputs()], ["clue0: a g e n d"])  # columns have 1 letter
        env.step("h2. motor")
        self.assertEqual(len(env.eval_inputs()), 1 + 1 + 5)

    def test_board_text_keeps_positions(self):
        board = ["_"] * 25
        board[1], board[24] = "G", "R"
        text = cw.board_to_text(board)
        self.assertEqual(text.split("\n")[1], "_ G _ _ _")
        self.assertEqual(extract_crossword_board(text), board)

    @unittest.skipUnless(os.environ.get("TOT_REPO"), "set TOT_REPO to compare with the official env")
    def test_matches_official_env(self):
        import random

        root = os.environ["TOT_REPO"]
        stub_models = types.ModuleType("tot.models")
        stub_models.gpt = None
        stub_base = types.ModuleType("tot.tasks.base")
        stub_base.Task, stub_base.DATA_PATH = object, os.path.join(root, "src", "tot", "data")
        sys.modules.update({"tot": types.ModuleType("tot"), "tot.models": stub_models,
                            "tot.tasks": types.ModuleType("tot.tasks"), "tot.tasks.base": stub_base,
                            "tot.prompts": types.ModuleType("tot.prompts")})
        ns = {}
        sys.modules["tot.prompts.crosswords"] = types.ModuleType("tot.prompts.crosswords")
        with open(os.path.join(root, "src", "tot", "tasks", "crosswords.py"), encoding="utf-8") as f:
            exec(compile(f.read(), "official_crosswords.py", "exec"), ns)
        official = ns["MiniCrosswordsEnv"]()
        rng = random.Random(0)
        for idx in range(0, 100, 7):
            official.reset(idx)
            ours = cw.CrosswordsEnv(official.data)
            self.assertEqual(ours.render(), official.render())
            for _ in range(8):
                a = rng.choice("hv") + str(rng.randint(1, 5)) + ". " + "".join(rng.choice("abc") for _ in range(5))
                official.step(a)
                ours.step(a)
                self.assertEqual(ours.render(), official.render())
                self.assertEqual(ours.status, official.status)


class TestCrosswordsProposals(unittest.TestCase):
    def test_parse_and_score(self):
        outs = ["h1. agend (certain)\n- v1. Amass (High)\n**h2. motor (medium)**\nh3. toolong (high)\nh4. abc (low)",
                "h1. agend (high)\nv1. amass (low) extra text\nnot a proposal"]
        cands, info = cw.parse_proposals(outs)
        self.assertEqual(cands[0][0], "h1. agend")
        self.assertAlmostEqual(cands[0][1], 1.5)
        self.assertEqual(cands[1][0], "v1. amass")
        self.assertAlmostEqual(cands[1][1], 0.6)
        self.assertEqual(cands[2][0], "h2. motor")
        self.assertEqual(info, {"strict": 3, "lenient": 2, "rejected_length": 2, "rejected_format": 0})

    def test_markdown_tolerant_line(self):
        for line in ["**h1. Hindi (medium)**", "*h1. hindi (medium)*", "`h1. HINDI (Medium)`",
                     "- **h1. hindi (medium)**"]:
            self.assertEqual(cw.parse_proposal_line(line), ("h1. hindi", "medium", "lenient"), line)
        self.assertEqual(cw.parse_proposal_line("h1. hindi (medium)"), ("h1. hindi", "medium", "strict"))
        # trailing markdown already matches the official '.*$'
        self.assertEqual(cw.parse_proposal_line("h1. hindi (medium)**"), ("h1. hindi", "medium", "strict"))
        self.assertIsNone(cw.parse_proposal_line("**h1. hind (medium)**"))  # still exactly 5 letters
        self.assertIsNone(cw.parse_proposal_line("**h1. hindi (unsure)**"))  # still a confidence word

    def test_qwen3_clue_echo_lines(self):
        P = cw.parse_proposal_line
        self.assertEqual(P("h1. A language: **HINDI** (certain)"), ("h1. hindi", "certain", "lenient"))
        self.assertEqual(P("h2.  To fasten with a bar; to remove the bars from: **BARRE** (certain)"),
                         ("h2. barre", "certain", "lenient"))
        self.assertEqual(P("v3. Some clue - _ADDER_ (low)"), ("v3. adder", "low", "lenient"))
        self.assertEqual(P("h3. yours (certain)"), ("h3. yours", "certain", "strict"))
        self.assertEqual(P("h1. agend (high) because ..."), ("h1. agend", "high", "strict"))  # official unchanged
        # still rejected: wrong length (incl. after a clue), hyphenated word, bad confidence, no id
        for line in ["h2. unfasten (medium)",
                     "h2.  To fasten with a bar; to remove the bars from: **BARRED** (certain)",
                     "h1. well-known (high)", "h1. A language: HINDI (sure)", "A language: HINDI (certain)"]:
            self.assertIsNone(P(line), line)
        self.assertEqual(cw.reject_reason("h2. unfasten (medium)"), "length")
        self.assertEqual(cw.reject_reason("h2. x: **BARRED** (certain)"), "length")
        self.assertEqual(cw.reject_reason("h1. A language: HINDI (sure)"), "format")
        self.assertIsNone(cw.reject_reason("Let's analyze the clue"))
        _, info = cw.parse_proposals(["h1. A language: **HINDI** (certain)\nh2. unfasten (medium)\n"
                                      "h3. yours (certain)\nh4. idk\nthinking..."])
        self.assertEqual(info, {"strict": 1, "lenient": 1, "rejected_length": 1, "rejected_format": 1})

    def test_propose_prefix_choice(self):
        env = cw.CrosswordsEnv(CLUES)
        self.assertEqual(cw.propose_prefix(env), "h1. ")
        env.step("h1. agend")
        self.assertEqual(cw.propose_prefix(env), "h2. ")
        for i in range(2, 6):
            env.step(f"h{i}. bbbbb")
        self.assertEqual(cw.propose_prefix(env), "v1. ")  # all rows filled; columns still unfilled
        full = cw.CrosswordsEnv(CLUES, list("A" * 25), [1, 1, 2, 1, 1, 1, 1, 1, 2, 1], 5)
        self.assertEqual(cw.propose_prefix(full), "h3. ")  # nothing unfilled -> first changed
        done = cw.CrosswordsEnv(CLUES, list("A" * 25), [1] * 10, 5)
        self.assertEqual(cw.propose_prefix(done), "")

    def test_prefixed_propose_parsing(self):
        game = cw.init_game({"id": 1, "clues": CLUES})
        req = cw.game_requests(game)[0]
        self.assertEqual(req["assistant_prefix"], "h1. ")
        self.assertEqual(req["stop"], ["\n\n"])
        self.assertEqual(req["max_new_tokens"], 256)
        outs = ["hindi (medium)\nv1. Hello (high)", "**hindi (high)**", "Let's analyze h1..."]
        records = []
        cw.advance_game(game, [outs], cw_cfg(), records)
        prop = [r for r in records if r["kind"] == "proposals"][0]
        self.assertEqual(prop["candidates"][0], ["h1. hindi", 0.7])  # first line kept via the prefix
        self.assertEqual(prop["candidates"][1], ["v1. hello", 0.5])
        self.assertEqual(prop["assistant_prefix"], "h1. ")
        self.assertEqual(prop["raw_outputs"], outs)  # log keeps only the generated text

    def test_ties_keep_first_seen(self):
        cands, _ = cw.parse_proposals(["h2. bbbbb (high)\nh1. aaaaa (high)"])
        self.assertEqual([c[0] for c in cands], ["h2. bbbbb", "h1. aaaaa"])

    def test_value_label_last_line(self):
        self.assertEqual(parse_label("sure? no...\nimpossible", cw.VALUE_LABELS, prefer="last"), "impossible")
        self.assertEqual(parse_label("maybe\nI said maybe.", cw.VALUE_LABELS, prefer="last"), "maybe")


class TestCrosswordsDFS(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def _run(self, responder, cfg, docs=None, out_dir=None, crash_after=None, resume=False):
        docs = docs or [{"id": 1, "clues": CLUES, "gold": list("B" * 25)}]
        run = make_run(out_dir or self.tmp, cfg, resume=resume)
        be = FakeBackend(responder, crash_after=crash_after)
        llm = LLM(be, "m", run)
        llm.rebuild_cache(run.calls_log.read())
        state = cw.run_dfs(llm, run, docs, cfg, state=run.state)
        return run, be, state

    @staticmethod
    def scripted():
        # root: aaaaa (best) gets pruned -> backtrack -> bbbbb -> then h2 (conflicting v1 skipped)
        def propose(board):
            if board == "_" * 25:
                return "h1. aaaaa (certain)\nh1. bbbbb (high)"
            if board == "BBBBB" + "_" * 20:
                return "v1. zzzzz (certain)\nh2. ccccc (high)"  # v1 would overwrite B -> skipped
            return ""

        def value(line):
            return "impossible" if "a a a a a" in line else "sure"

        return cw_responder(propose, value)

    def test_backtracking_after_prune(self):
        run, be, state = self._run(self.scripted(), cw_cfg())
        g = state["games"][0]
        self.assertEqual([v["board"][:10] for v in g["visited"]],
                         [list("AAAAA_____"), list("BBBBB_____"), list("BBBBBCCCCC")])
        recs = run.nodes_log.read()
        st = [r for r in recs if r["kind"] == "state" and r["depth"] > 0]
        self.assertEqual([(r["thought"], r["pruned"], r["kept"]) for r in st],
                         [("h1. aaaaa", True, False), ("h1. bbbbb", False, True), ("h2. ccccc", False, True)])
        self.assertEqual(st[2]["parent_id"], st[1]["node_id"])
        skips = [r for r in recs if r["kind"] == "skip"]
        self.assertEqual([(s["thought"], s["reason"]) for s in skips], [("v1. zzzzz", "conflict")])
        self.assertEqual(g["stop_reason"], "exhausted")
        res = cw.collect_results(state, [{"id": 1, "clues": CLUES, "gold": list("B" * 25)}], scorer_cw, run)
        self.assertEqual(res[0]["final_text"].split("\n")[1:3], ["B B B B B", "C C C C C"])  # most filled words
        self.assertAlmostEqual(res[0]["metrics"]["word"], 0.1)  # only h1 matches the fake gold
        self.assertAlmostEqual(res[0]["metrics"]["oracle_word"], 0.1)

    def test_no_prune_explores_pruned_branch(self):
        run, _, state = self._run(self.scripted(), cw_cfg(prune=False))
        boards = ["".join(v["board"][:5]) for v in state["games"][0]["visited"]]
        self.assertEqual(boards[0], "AAAAA")
        self.assertEqual(len(boards), 3)  # aaaaa expanded (no proposals there), then bbbbb, ccccc

    def test_no_backtrack_stops_at_first_prune(self):
        run, _, state = self._run(self.scripted(), cw_cfg(no_backtrack=True, max_per_state=1))
        g = state["games"][0]
        self.assertEqual(len(g["visited"]), 1)
        self.assertEqual(g["stop_reason"], "pruned")

    def test_max_per_state(self):
        def propose(board):
            return "\n".join(f"h1. {c * 5} (high)" for c in "abcde") if board == "_" * 25 else ""

        run, _, state = self._run(cw_responder(propose, lambda l: "impossible"), cw_cfg())
        self.assertEqual(len(state["games"][0]["visited"]), 3)

    def test_visit_limit_100(self):
        def propose(board):  # always many valid, never-conflicting candidates
            return "\n".join(f"{p}{i}. aaaaa (high)" for p in "hv" for i in range(1, 6))

        run, be, state = self._run(cw_responder(propose, lambda l: "sure"), cw_cfg())
        g = state["games"][0]
        self.assertEqual(len(g["visited"]), 100)
        self.assertEqual(g["stop_reason"], "visit_limit")
        self.assertTrue(all(v["depth"] <= 9 for v in g["visited"]))  # env.steps < 10

    def test_parallel_games_batched_and_resume(self):
        docs = [{"id": i, "clues": CLUES, "gold": list("B" * 25)} for i in (1, 6)]
        ref_run, ref_be, ref = self._run(self.scripted(), cw_cfg(), docs=docs, out_dir=os.path.join(self.tmp, "r"))
        self.assertEqual(ref_be.n_generate, ref["round"])  # one batch per round for both games
        d = os.path.join(self.tmp, "c")
        with self.assertRaises(RuntimeError):
            self._run(self.scripted(), cw_cfg(), docs=docs, out_dir=d, crash_after=3)
        with self.assertRaises(RuntimeError):
            self._run(self.scripted(), cw_cfg(prune=False), docs=docs, out_dir=d, resume=True)  # config changed
        run, be, state = self._run(self.scripted(), cw_cfg(), docs=docs, out_dir=d, resume=True)
        self.assertEqual(state, ref)
        self.assertEqual(run.nodes_log.n, ref_run.nodes_log.n)
        self.assertEqual(run.calls_log.n, ref_run.calls_log.n)
        # game 6 is identical to game 1 -> all its calls are cache hits
        self.assertEqual(run.stats["6"]["calls"], 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
