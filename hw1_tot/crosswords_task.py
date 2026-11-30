# Eylül Keskin - 343078025

#   test       = games 0, 5, ..., 95 of mini0505.json (= official mini0505_0_100_5.json, 20 games)
#   validation = games 1, 6, ..., 96 (prompt development only)


"""
Same flow as game24_task.py:
1. TASK_REGISTRY["mini_crosswords"] -> creates a MiniCrosswords object
2. download()               -> reads mini0505.json, prepares test/validation
3. for each game: doc_to_text() builds the prompt, construct_requests() asks for generation
4. _process_results()       -> extract grid + letter/word/game scores
5. averages                 -> metrics.json, per-game -> predictions.jsonl

Methods: IO = method "io"; CoT = method "cot";
CoT-SC = method "cot" + generation_kwargs.repeats = k (k samples per game,
per-cell majority vote, scores computed only on the voted grid).
"""
import json
import os

from oe_eval.components.requests import RequestType
from oe_eval.metrics.metric import GenericMetric
from oe_eval.tasks.base_task import Task

from hw1_tot.crosswords_checker import majority_vote_board, score_crossword, score_crossword_output
from hw1_tot.crosswords_prompts import cot_prompt, standard_prompt

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
DATA_FILE = os.path.join(DATA_DIR, "mini0505.json")
PROMPTS = {"io": standard_prompt, "cot": cot_prompt}
SC_KS = [1, 5, 10]  # CoT-SC k values; smaller k = first k samples of the run
SCORES = ["letter", "word", "game"]


def render_clues(clues):
    """Same text as the official ToT env's render_clues(): 'h1. ...\\n' .. 'h5. ...\\n' then 'v1. ...\\n' .. 'v5. ...\\n'."""
    s = ""
    for i in range(5):
        s += "h" + str(i + 1) + ". " + clues[i] + "\n"
    for i in range(5, 10):
        s += "v" + str(i - 5 + 1) + ". " + clues[i] + "\n"
    return s


class MiniCrosswords(Task):
    VERSION = 0.1
    REQUEST_TYPE = RequestType.GENERATE_UNTIL
    TASK_CONFIG_DEFAULTS = {
        "split": "test",
        "num_shots": 0,
        "use_chat_format": True,  # model's chat template
        "native_id_field": "id",
        "primary_metric": "word",
        "context_kwargs": {"method": "io"},  # default io
        "generation_kwargs": {
            "do_sample": True,
            "temperature": 0.7,  # fixed
            "max_gen_toks": 512,
            "stop_sequences": ["\nInput:"],  # stop if the model starts inventing a new few-shot example
            "repeats": 1,  # for CoT-SC: k
        },
    }

    # ---------- data loading ----------
    def download(self, data_dir=None, cache_dir=None, download_mode=None):
        with open(DATA_FILE, encoding="utf-8") as f:
            games = json.load(f)  # each game = [10 clues, 25 gold letters]
        self.dataset = {
            "test": [self._process_doc(games[i], i) for i in range(0, 100, 5)],
            "validation": [self._process_doc(games[i], i) for i in range(1, 100, 5)],
        }

    def _process_doc(self, game, index=-1):
        clues, gold = game
        return {"id": index, "clues": clues, "gold": gold}

    def has_training_docs(self):
        return False

    def has_validation_docs(self):
        return True

    def has_test_docs(self):
        return True

    def validation_docs(self):
        return self.dataset["validation"]

    def test_docs(self):
        return self.dataset["test"]

    # ---------- prompt ----------
    def doc_to_text(self, doc):  # method is chosen with context_kwargs["method"]: "io" or "cot"
        method = self.task_config["context_kwargs"]["method"]
        return PROMPTS[method].format(input=render_clues(doc["clues"]))

    def doc_to_target(self, doc):
        return ""  # gold grid is never shown to the model

    def construct_requests(self, doc, ctx, doc_id):
        return self.construct_basic_generation_requests(doc, ctx, doc_id, label="".join(doc["gold"]))

    # ---------- scoring ----------
    def _process_results(self, doc, responses):
        """responses = list of model outputs for this game (1 for IO/CoT, k for CoT-SC)."""
        prefix = self.task_config["context_kwargs"].get("assistant_prefix", "")
        responses = [prefix + r for r in responses]
        gold = doc["gold"]
        if len(responses) == 1:
            result = score_crossword_output(responses[0], gold)
            board = result["extracted"]
            return {
                **{s: result[s] for s in SCORES},
                "extract_fail": float(result["extract_fail"]),
                "extracted": "".join(board) if board is not None else None,  # for error analysis
            }

        # CoT-SC: per-cell majority vote first, scores only on the voted grid
        voted, scores = self._vote_and_score(gold, responses)
        samples = [score_crossword_output(r, gold) for r in responses]
        metrics = {
            **scores,
            "extract_fail": float(voted is None),
            "sample_extract_fail": sum(s["extract_fail"] for s in samples) / len(samples),
            "sample_word": sum(s["word"] for s in samples) / len(samples),  # mean single-sample word score
            "extracted": "".join(voted) if voted is not None else None,
        }
        for k in SC_KS:
            if k <= len(responses):
                k_scores = self._vote_and_score(gold, responses[:k])[1]
                for s in SCORES:
                    metrics[f"{s}_k{k}"] = k_scores[s]
        return metrics

    @staticmethod
    def _vote_and_score(gold, outputs):
        """Per-cell majority vote over outputs, then score the voted grid -> (voted, scores)."""
        voted = majority_vote_board(outputs)
        if voted is None:
            return None, {s: 0.0 for s in SCORES}
        return voted, score_crossword(voted, gold)

    def make_metrics(self):
        self._metrics = [
            GenericMetric(
                process_results_fn=self._process_results,
                # names missing from a run (e.g. *_k* for IO/CoT) are skipped by OLMES
                metric_names=["letter", "word", "game", "extract_fail", "sample_extract_fail", "sample_word"]
                + [f"{s}_k{k}" for k in SC_KS for s in SCORES],
            )
        ]
        return self._metrics


if __name__ == "__main__":
    # Quick check: test split must equal the official 20-game test file
    with open(os.path.join(DATA_DIR, "mini0505.json"), encoding="utf-8") as f:
        games = json.load(f)
    with open(os.path.join(DATA_DIR, "mini0505_0_100_5.json"), encoding="utf-8") as f:
        official = json.load(f)
    assert [games[i] for i in range(0, 100, 5)] == official, "test split != mini0505_0_100_5.json"
    print("OK   test split == mini0505_0_100_5.json")
