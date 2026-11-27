# Student ID: 343078025
# Name: Eylül Keskin

"""Run OLMES with our tasks registered, without editing OLMES itself.

Same arguments as `python -m oe_eval.run_eval`, for example:
    python run.py --model allenai/OLMo-2-1124-7B-Instruct --model-type vllm \
        --task '{"task_name": "mini_crosswords", "context_kwargs": {"method": "cot"}}' \
        --output-dir outputs/crosswords_cot
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # make hw1_tot importable

from oe_eval import run_eval as olmes  # noqa: E402

from hw1_tot.crosswords_task import MiniCrosswords  # noqa: E402
from hw1_tot.game24_task import Game24  # noqa: E402

# run_eval looks tasks up in this dict, so adding them here is enough
olmes.TASK_REGISTRY["game24"] = Game24
olmes.TASK_REGISTRY["mini_crosswords"] = MiniCrosswords

if __name__ == "__main__":
    olmes.run_eval(vars(olmes._parser.parse_args()))
