# Eylül Keskin - 343078025

#   test       = rows 900-999 
#   validation = rows 800-899


"""
1. TASK_REGISTRY["game24"]  → creates a Game24 object
2. download()               → reads the CSV, prepares test/validation
3. test_docs()              → list of 100 puzzles
4. for each puzzle:
     doc_to_text()          → builds the prompt
     construct_requests()   → "send this prompt to the model"
5. model generates          (vLLM, all puzzles together in batches)
6. for each puzzle:
     _process_results()     → extract + check → acc, extract_fail
7. averages                 → metrics.json, per-puzzle → predictions.jsonl

Methods: IO = method "io"; CoT = method "cot";
CoT-SC = method "cot" + generation_kwargs.repeats = k (k samples per puzzle,
majority vote over normalized answers, checker applied only to the winner).
"""
import csv
import os

from oe_eval.components.requests import RequestType
from oe_eval.metrics.metric import GenericMetric
from oe_eval.tasks.base_task import Task

from hw1_tot.game24_checker import check_24, majority_vote_24, score_24_output
from hw1_tot.game24_prompts import cot_prompt, standard_prompt

DATA_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "24.csv")
PROMPTS = {"io": standard_prompt, "cot": cot_prompt}
SC_KS = [1, 5, 10, 20]  # CoT-SC k values; smaller k = first k samples of the run


class Game24(Task):
    VERSION = 0.1
    REQUEST_TYPE = RequestType.GENERATE_UNTIL
    TASK_CONFIG_DEFAULTS = {
        "split": "test",
        "num_shots": 0, 
        "use_chat_format": True, # model's chat template
        "native_id_field": "id",
        "primary_metric": "acc",
        "context_kwargs": {"method": "io"}, #default io
        "generation_kwargs": {
            "do_sample": True,
            "temperature": 0.7, # fixed 
            "max_gen_toks": 256,
            "stop_sequences": ["\nInput:"],  # stop if the model starts inventing a new few-shot example
            "repeats": 1, # for CoT-SC: k
        },
    }

    # ---------- data loading ----------
    def download(self, data_dir=None, cache_dir=None, download_mode=None):
        with open(DATA_FILE, newline="") as f:
            rows = list(csv.DictReader(f))
        self.dataset = {
            "test": [self._process_doc(rows[i], i) for i in range(900, 1000)],
            "validation": [self._process_doc(rows[i], i) for i in range(800, 900)],
        }

    def _process_doc(self, row, index=-1):
        # row example: {"Rank": "901", "Puzzles": "4 5 6 10", ...}
        return {"id": index, "puzzle": row["Puzzles"].strip()}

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
    def doc_to_text(self, doc):   # Method is chosen with context_kwargs["method"]: "io" or "cot"
        method = self.task_config["context_kwargs"]["method"]
        return PROMPTS[method].format(input=doc["puzzle"])

    def doc_to_target(self, doc):
        return ""  # no gold expression (checked by the checker)

    def construct_requests(self, doc, ctx, doc_id):
        return self.construct_basic_generation_requests(doc, ctx, doc_id, label=doc["puzzle"])

    # ---------- scoring ----------
    def _process_results(self, doc, responses):
        """responses = list of model outputs for this puzzle (1 for IO/CoT, k for CoT-SC)."""
        prefix = self.task_config["context_kwargs"].get("assistant_prefix", "")
        responses = [prefix + r for r in responses]
        if len(responses) == 1:
            result = score_24_output(doc["puzzle"], responses[0])
            return {
                "acc": float(result["correct"]),
                "extract_fail": float(result["extract_fail"]),
                "extracted": result["extracted"],  # saved per puzzle in predictions.jsonl for error analysis
            }

        # CoT-SC: majority vote first, checker only on the winner
        puzzle = doc["puzzle"]
        winner, acc = self._vote_and_check(puzzle, responses)
        samples = [score_24_output(puzzle, r) for r in responses]
        metrics = {
            "acc": acc,
            "extract_fail": float(winner is None),
            "sample_extract_fail": sum(s["extract_fail"] for s in samples) / len(samples),
            "any_correct": float(any(s["correct"] for s in samples)),  # oracle, analysis only
            "extracted": winner,
        }
        for k in SC_KS:
            if k <= len(responses):
                metrics[f"acc_k{k}"] = self._vote_and_check(puzzle, responses[:k])[1]
        return metrics

    @staticmethod
    def _vote_and_check(puzzle, outputs):
        """Majority vote over outputs, then check only the winner -> (winner, acc)."""
        winner = majority_vote_24(outputs, puzzle)
        return winner, float(check_24(puzzle, winner))  # check_24 returns False for None

    def make_metrics(self):
        self._metrics = [
            GenericMetric(
                process_results_fn=self._process_results,
                # names missing from a run (e.g. acc_k* for IO/CoT) are skipped by OLMES
                metric_names=["acc", "extract_fail", "sample_extract_fail", "any_correct"]
                + [f"acc_k{k}" for k in SC_KS],
            )
        ]
        return self._metrics
