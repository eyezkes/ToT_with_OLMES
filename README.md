```text
CENG467 HW1 - Reproducing Tree of Thoughts with OLMES
Eylül Keskin - 343078025

Paths are relative to the OLMES repository root (<olmes>). Run all commands from there.


1. FOLDER STRUCTURE
-------------------
README.txt (README.md on GitHub)         this file
hw1_tot/                                 my code
  data/                                  24.csv, mini0505.json, mini0505_0_100_5.json
                                         (official ToT data; the code reads it from this folder)
  run_experiments.ipynb                  Colab notebook: setup, run and analysis cells (see 4)
  requirements_colab.txt                 package list of the Colab environment (output of "uv pip freeze")
oe_eval/tasks/oe_eval_tasks/__init__.py  the only modified OLMES repository file
LOGS/                                    result tables, examples and error analysis
FIGURES/                                 plots

The raw run outputs (workspace/) are not included. The analysis scripts need them, so run the
experiments first. Their results are already in LOGS/ and FIGURES/.


2. OLMES VERSION AND CHANGES
----------------------------
My commit: 147deb8. This is a LOCAL commit and is not in the public OLMES repository. It is based on
the public allenai/olmes commit 5a51f502d463b8cdc4a2dcad7d7096c41ff1197e (5a51f50).
147deb8 adds the first version of hw1_tot/ and changes one OLMES file. This submission has the final code.

Modified OLMES file: oe_eval/tasks/oe_eval_tasks/__init__.py
  - the end of the file imports and registers our two tasks, "game24" and "mini_crosswords";
  - the first line is a comment with my name and student ID (added for the submission).

One change outside the repository: the notebook's setup cell patches the installed lm-eval 0.4.3 file
lm_eval/models/vllm_causallms.py so that it works with vLLM 0.11. It replaces
    prompt_token_ids=requests
with
    prompts=[{"prompt_token_ids": r} for r in requests]
Part 1 needs this patch.


3. SETUP
--------
Reported runs: Google Colab, NVIDIA L4, Python 3.12.3, PyTorch 2.8.0, vLLM 0.11.0.

  git clone https://github.com/allenai/olmes.git
  cd olmes
  git checkout 5a51f502d463b8cdc4a2dcad7d7096c41ff1197e

Unzip this submission (or copy the files from GitHub) into the olmes folder and replace
oe_eval/tasks/oe_eval_tasks/__init__.py.
On Colab, put the folder at /content/drive/MyDrive/olmes (the path used in the notebook).
Then run the notebook's setup cell ("Setup: run once at the start of every new session"). It:
  - creates a Python 3.12 environment with uv and installs OLMES with vLLM (".[gpu]");
  - sets the numpy, pyarrow and matplotlib versions;
  - applies the lm-eval patch above.
It clones OLMES only if the folder does not exist, so prepare the folder first.

Do not install directly from requirements_colab.txt. It is a record of package versions and has a
Colab path for OLMES. Use it to check the exact versions.


4. HOW TO RUN
-------------
The notebook has no saved outputs. The final results are in LOGS/ and FIGURES/.
The notebook skips finished runs, so start with an empty workspace/ to run everything again.

Earlier test runs on 28 Nov 2026:
  - a Part 1 run on a T4, stopped before it finished;
  - the full Part 1 (both models, 3 seeds) and all the Game of 24 ToT settings, on an L4.
We repeated the full Part 1 and all the Game of 24 ToT settings on 29 Nov, after we changed the Part 1
Game of 24 stop sequences and fixed the Game of 24 extractor. First-run test scores were visible before
the rerun. We also compared single-sample correct counts with the old and a draft new extractor
(Qwen CoT: 23 -> 26 of 300).
ToT settings did not change, but ToT also uses the extractor to rank and score final answers. Its
difference (Qwen b=5: 2% first run, 4% reported second run) may come from run-to-run sampling variation
(one seed, vLLM batching is not bit-exact), the extractor change, or both. We did not keep the first-run
ToT outputs, so we cannot separate them. Crosswords ToT was not rerun. The report uses the second run.
Repeating the Game of 24 runs after these changes may also affect the reported scores.

Models: allenai/OLMo-2-0425-1B-Instruct and Qwen/Qwen3-1.7B.
All settings (token limits, stop sequences, prefills, seeds): LOGS/Q3_settings.txt

Part 1 - IO, CoT, CoT-SC (OLMES)
  Run the "Part 1 runner" cell, then the "Part 1 test runs" cell. For each model and seed (1234, 42, 7),
  one "olmes" command runs all 6 settings.
  Output: workspace/part1/<olmo|qwen>/seed<seed>/

Part 2 - Tree of Thoughts (our driver)
  In the notebook, run the Part 1 runner, the Part 2 runner and the two Part 2 test cells.
  Or use these commands for each model (<model> = model name above, <m> = olmo or qwen):

  Game of 24, for b = 1, 3, 5:
    python -m hw1_tot.tot_game24 --model <model> --split test --seed 1234 --b 5 \
        --dtype float16 --max-model-len 4096 --output-dir workspace/part2/<m>/game24_tot_b5
    (for other b values, change both --b and the number in the folder name)

  Mini Crosswords, DFS:
    python -m hw1_tot.tot_crosswords --model <model> --split test --seed 1234 \
        --dtype float16 --max-model-len 4096 --output-dir workspace/part2/<m>/crosswords_tot_dfs

  Mini Crosswords, no backtracking:
    python -m hw1_tot.tot_crosswords --model <model> --split test --seed 1234 --no-backtrack \
        --dtype float16 --max-model-len 4096 \
        --output-dir workspace/part2/<m>/crosswords_tot_nobacktrack

  Keep "--split test": the default is validation. To continue a stopped run, add --resume.

Token-matched CoT-SC (Q18; after Parts 1 and 2)
  Run the Part 1 runner, then the Q18 cell. It runs compute_token_matched_k.py to choose k, then runs
  CoT-SC. Output: workspace/part1_tokmatch/<m>/<task>_k<k>/

Part 3 - Policy of Thoughts (Game of 24, Qwen, first 20 test puzzles)
  In the notebook, run the Part 3 cell. It also runs a 2-puzzle smoke test first. Or use:
    python -m hw1_tot.pot_game24 --model Qwen/Qwen3-1.7B --split test --seed 1234 --limit 20 \
        --output-dir workspace/part3/qwen/pot_update
    python -m hw1_tot.pot_game24 --model Qwen/Qwen3-1.7B --split test --seed 1234 --limit 20 \
        --no-update --output-dir workspace/part3/qwen/pot_noupdate

Analysis (no GPU; after all runs)
  Needs matplotlib and sympy. Use this order:
    python hw1_tot/compute_token_matched_k.py
    python hw1_tot/analyze_part1.py
    python hw1_tot/analyze_part2.py
    python hw1_tot/analyze_part3.py
    python hw1_tot/analyze_part4.py
  In the notebook, the Q18 cell runs the first script, and the analysis cell runs the other four.
  These scripts replace files in LOGS/ and FIGURES/. The comment at the top of each script lists its output files.

Unit tests (no GPU or model download; use the Colab environment)
    python -m unittest hw1_tot.test_tot_offline -v
    python -m unittest hw1_tot.test_pot_offline -v


5. FILES IN hw1_tot/
--------------------
__init__.py                 makes hw1_tot a Python package
game24_task.py              OLMES task for Game of 24 (data, splits, prompts, scoring)
game24_prompts.py           Game of 24 prompts
game24_checker.py           Game of 24 answer extraction, checking and majority vote
crosswords_task.py          OLMES task for Mini Crosswords
crosswords_prompts.py       Mini Crosswords prompts
crosswords_checker.py       grid extraction, letter / word / game scores and per-cell vote
tot_common.py               shared ToT code: model calls, cache, logs, checkpoints, OLMES-format output
                            (PoT also uses some of it)
tot_game24.py               ToT BFS for Game of 24
tot_crosswords.py           ToT DFS for Mini Crosswords
pot_game24.py               PoT: test-time GRPO with a new LoRA adapter for each puzzle
compute_token_matched_k.py  chooses k for the token-matched CoT-SC runs (Q18)
analyze_part1.py            Q4, Q5, Q6 and Part 1 costs for Q8
analyze_part2.py            Q8, Q14, Q15, Q17, Q18
analyze_part3.py            Q9, Q11, Q12
analyze_part4.py            extra analysis for Q12, Q13, Q14, Q15, Q16, Q19
test_tot_offline.py         unit tests for the ToT code (uses a fake model)
test_pot_offline.py         unit tests for the PoT code


6. FILES IN LOGS/ AND FIGURES/
------------------------------
File names start with their main question number. Some files are used for more than one question.

Q3_settings.txt                    final settings of all the reported runs
Q5_part1_results.txt               Part 1 scores, mean and std over 3 seeds (also Q4)
Q6_extraction_failures.txt         truncated outputs and true extraction failures
Q8_all_methods_cost.txt            scores, calls, tokens and time for all methods
Q8_tot_results.txt                 ToT scores, oracle scores, search statistics and cost
Q8_part1_cost.txt                  Part 1 cost, with the token-matched runs
Q9_pot_settings.txt                PoT settings compared with the paper (also the Q10 reward)
Q11_pot_vs_tot_cotsc.txt           PoT, ToT, CoT and CoT-SC on the same 20 puzzles
Q12_pot_examples.txt               outputs before and after updates
Q12_Q19_pot_per_puzzle.txt         PoT results for each puzzle, with and without updates
Q13_paper_comparison.txt           our results compared with the ToT paper
Q13_comparable_numbers.txt         average single sample, and scores without puzzle 999
Q14_labeled_failures.txt           labeled failures for each method
Q14_game24_first_error_step.txt    first problem and its step for each failure
Q14_game24_failures.txt            raw failed outputs with automatic labels
Q15_dfs_traces.txt                 Crosswords DFS traces
Q15_Q16_evaluator_and_search.txt   evaluator quality, generated -> kept counts and repeated boards
Q17_ablations.txt                  breadth and backtracking ablations
Q18_token_matched_k.txt            how k was chosen
Q18_tot_vs_tokmatched_cotsc.txt    ToT compared with token-matched CoT-SC
part1_summary.csv                  Part 1 summary, written by analyze_part1.py
token_matched_k.json               chosen k values, read by the notebook and analyze_part2.py

No included script creates these three files: Q3_settings.txt (made from the saved run settings),
Q13_paper_comparison.txt and Q14_labeled_failures.txt (both written from existing results).

FIGURES/
Q4_game24_cotsc_acc_vs_k.png             Game of 24: CoT-SC accuracy for each k
Q4_crosswords_cotsc_vs_k.png             Crosswords: CoT-SC scores for each k
Q8_game24_accuracy_vs_tokens.png         Game of 24: accuracy and tokens for all methods
Q8_crosswords_accuracy_vs_tokens.png     Crosswords: scores and tokens for all methods
Q11_pot_accuracy_vs_tokens.png           accuracy and output tokens on the 20 PoT puzzles
Q17_game24_breadth_accuracy_vs_cost.png  ToT with b = 1, 3, 5: accuracy and tokens
```
