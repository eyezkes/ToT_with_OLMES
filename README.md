# Tree of Thoughts baselines with OLMES

Game of 24 and 5x5 Mini Crosswords as [OLMES](https://github.com/allenai/olmes) tasks,
reproducing the IO, CoT and CoT-SC baselines of
[Tree of Thoughts](https://github.com/princeton-nlp/tree-of-thought-llm).
OLMES itself is not included; it is installed separately and left unmodified.

## Contents

- `hw1_tot/game24_task.py`, `game24_prompts.py`, `game24_checker.py`: Game of 24 (task `game24`)
- `hw1_tot/crosswords_task.py`, `crosswords_prompts.py`, `crosswords_checker.py`: Mini Crosswords (task `mini_crosswords`)
- `hw1_tot/data/`: data files from the ToT repo (`24.csv`, `mini0505.json`, `mini0505_0_100_5.json`)
- `run.py`: runs OLMES with both tasks registered

## Setup (e.g. Colab with a GPU)

```bash
git clone https://github.com/allenai/olmes.git
pip install -e "olmes[gpu]"
git clone https://github.com/eyezkes/ToT_with_OLMES.git
cd ToT_with_OLMES
```

## Running

`run.py` takes the same arguments as `python -m oe_eval.run_eval`.
The method is set with `context_kwargs.method` (`io` or `cot`); CoT-SC is `cot` with `generation_kwargs.repeats = k`.

```bash
# Mini Crosswords, CoT
python run.py --model <hf-model> --model-type vllm \
    --task '{"task_name": "mini_crosswords", "context_kwargs": {"method": "cot"}}' \
    --output-dir outputs/crosswords_cot

# Game of 24, CoT-SC with 20 samples
python run.py --model <hf-model> --model-type vllm \
    --task '{"task_name": "game24", "context_kwargs": {"method": "cot"}, "generation_kwargs": {"repeats": 20}}' \
    --output-dir outputs/game24_cot_sc
```

Checker self-tests (no GPU needed):

```bash
python hw1_tot/game24_checker.py
python hw1_tot/crosswords_checker.py
```
