# User guide

This guide shows how to install the code, run the tests, train DLayer, and reproduce the speed
numbers. It also says which files matter for DLayer and which are older experiments.

All commands are run from the repository root.

## 1. Install

```
python3.12 -m venv .venv && source .venv/bin/activate
python -m pip install -e '.[local]'      # the code and the models' libraries
python -m pip install -e '.[test]'       # pytest, for the tests
export PYTHONPATH=$PWD                   # the scripts in nexus/ import dflash/ and each other
```

The models are downloaded from Hugging Face the first time a script needs them:
`Qwen/Qwen3-4B` (the target) and `bingyang-lei/Qwen3-4B-Thinking-Draft-OPD` (the DFlash drafter,
chosen with `--draft opd`). Running them needs a GPU with 24 GB of memory. The tests need no GPU
and download nothing.

## 2. Run the tests

```
python -m pytest tests -q                          # everything (several minutes on a CPU)
python -m pytest tests/test_restart_layers.py -q   # one file
```

The tests use a very small target and drafter with random weights, so they run on a CPU. There are
two kinds of test file.

Unit tests, one file per code file, each test checking one function or method on small hand-made
inputs:

| Test file | Code it tests |
|---|---|
| `tests/test_restart_layers.py` | `dflash/restart_layers.py` (DLayer and the corrector's scores) |
| `tests/test_redraft_units.py` | the small functions of `dflash/redraft.py` (where to break, the tree of drafts) |
| `tests/test_follow.py` | `dflash/follow.py` (counts of which token follows which) |
| `tests/test_stand_in.py` | `dflash/stand_in.py` (the state predictor) |
| `tests/test_shortlist.py` | `dflash/shortlist.py` (the output head over a short list of tokens) |
| `tests/test_validation.py` | `dflash/validation.py` (the output check) |
| `tests/test_secondary.py` | `dflash/secondary.py` |
| `tests/test_cli.py` | `dflash/cli.py` |
| `tests/test_live_speed.py` | helpers of `nexus/live_speed.py` and `nexus/live_check.py` |
| `tests/test_demo_round.py` | helpers of `nexus/demo_round.py` |
| `tests/test_gen_text.py` | helpers of `nexus/gen_text.py` |
| `tests/test_train_helpers.py` | helpers of `nexus/train_second.py`, `nexus/train_every.py`, `nexus/redraft_long.py`, `nexus/fit_gate.py` |
| `tests/test_fit_gate.py`, `tests/test_gate1.py`, `tests/test_editor_rewards.py` | `nexus/fit_gate.py`, `nexus/gate1.py`, `dflash/pair_editor.py`, `dflash/draft_editor.py` |

Tests of several parts working together on the small models (decoding, replay, training steps):

| Test file | What it checks |
|---|---|
| `tests/test_redraft.py`, `tests/test_branches.py` | every method writes exactly what the target writes alone |
| `tests/test_restart.py` | DLayer inside the decoding loop, replay against real decoding, the training steps |
| `tests/test_adapt.py`, `tests/test_online.py` | the drafter adapted while it decodes |
| `tests/test_runners.py` | the benchmark runner |

## 3. Get the training data

The data is the target's own greedy answers, written once and saved with its hidden states.

```
python nexus/gen_data.py --help      # long answers (the set long1)
python nexus/gen_text.py --out-dir DATA/think1 --known DATA/long1 --total 8000 --seed 7 \
    --shard 0 --num-shards 4 --max-new-tokens 3072 --results-dir OUT
```

An answer's part (train, validation or test) is fixed by a hash of its name
(`split_of` in `nexus/fit_gate.py`).

## 4. Train DLayer

DLayer is `RestartLayers` in `dflash/restart_layers.py`: a copy of the drafter's last layer with
low-rank (LoRA) updates. It is trained in two ways, by two scripts. Both save the weights as
`warm-NAME.pt` in `--adapter-dir` (default `~/specdec-ckpt`).

As a second drafter, which writes new tokens after a likely mistake:

```
python nexus/train_second.py --draft opd --data-dir DATA/long1 --results-dir OUT \
    --layers 1 --rank 256 --reveal --save NAME
```

As a corrector, which re-ranks the 32 most likely tokens at each place of DDTree's tree:

```
python nexus/train_every.py --draft opd --data-dir DATA/long1 --more-data DATA/think1 \
    --results-dir OUT --layers 1 --rank 256 --save NAME
```

`--help` on either script lists every option. The exact commands that were run on the cluster are
the job files in `nexus/queue/` (for example `train-depth2-opd-0.sbatch` and `ev6-a100.sbatch`).

## 5. Measure speed

`nexus/live_speed.py` decodes the same validation answers with each setting and times each round.
Every setting writes the same text, so the settings can be compared.

```
python nexus/live_speed.py --draft opd --data-dir DATA/long1 --results-dir OUT --part validation \
    --rank 16 --min-tokens 2000 --max-answers 8 --count-data DATA/think1 \
    --settings "plain,plain+restart4n~NAME,plain+tree63,plain+stree63@NAME"
```

| Setting | Method |
|---|---|
| `plain` | DFlash alone |
| `plain+tree63` | DDTree with 63 nodes |
| `plain+restart4n~NAME` | DLayer as a second drafter at the 4 likeliest mistakes (weights `warm-NAME.pt`) |
| `plain+stree63@NAME` | DLayer as a corrector inside DDTree's 63 nodes |
| `plain+branches4@FOLDER` | a full second drafter saved in `FOLDER` |

The results are written to `OUT/status.json` (tokens per round, milliseconds per round, and the
gain over `plain`) and `OUT/answers.json`. The job files behind the report's tables are
`nexus/queue/cmp1-small.sbatch`, `cmp2-tree.sbatch`, `cmp3-matched.sbatch` and `next3-speed.sbatch`;
their results are in `nexus/results/` under the same names.

## 6. See one round in words

```
python nexus/demo_round.py --results-dir OUT --questions 4
```

This decodes a few GSM8K questions with plain DFlash and with DLayer and writes the rounds where
DLayer's branch helped most to `OUT/demo.txt`, token by token. Our run of it is
`nexus/results/demo-round/demo.txt`.

## 7. Which files matter

For DLayer:

| File | What it holds |
|---|---|
| `dflash/restart_layers.py` | DLayer itself (`RestartLayers`), the corrector's scores (`CandidateScores`), saving and loading |
| `dflash/redraft.py` | the decoding loop and every method that plugs into it: DDTree (`DraftTree`), second drafters (`Branches`, `Restarts`), the trees with a corrector |
| `dflash/model.py` | the DFlash drafter and how it reads the target |
| `dflash/adapt.py` | the low-rank updates (`LowRank`) |
| `dflash/replay.py` | runs a method over an answer the target already wrote, without timing |
| `dflash/validation.py` | the check that an output equals the target's own |
| `nexus/train_second.py`, `nexus/train_every.py` | training (section 4) |
| `nexus/live_speed.py`, `nexus/redraft_long.py` | measurement (section 5) |
| `nexus/demo_round.py` | the demonstration (section 6) |

Every file starts with a header that says what it does and how to run it, and
`python nexus/SCRIPT.py --help` lists a script's options.

The other scripts in `nexus/` belong to the earlier experiments (the editor, the gates, the
hidden-state memory, the pair network). `docs/EXPERIMENTS.md` lists them by experiment with their
jobs and results.

`dflash/redraft.py` is one long file because every method is a plug-in to the same decoding loop
in it: a method is a class with `start(drafter)` and `__call__(round)` that returns extra rows of
tokens for the target to check. To add a method, write such a class, give it a name in
`make_method` in `nexus/redraft_long.py`, and it can be used in `--settings` like the others.

## 8. Running on the class cluster

`nexus/runner.sh` runs on the cluster and submits every job file that appears in `nexus/queue/`.
A job copies the code, runs one script, and writes its results to `nexus/results/JOB_NAME/`.
