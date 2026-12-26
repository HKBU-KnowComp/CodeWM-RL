# CodeWM-RL

**Training a Small Language Model to Write Executable World Models from Verifier Feedback**

CodeWM-RL trains small open language models (4B--9B) to write executable Python world models (`StateModel` and `OutcomeModel`) from a short random-exploration log and a state/action schema, using sandbox replay as the RL verifier. Rather than prompting a frontier model from scratch for every environment, a single trained 4B--9B model synthesizes and repairs transition code that a domain-general planner uses directly on unseen tasks.

[Dataset & Raw Logs (Hugging Face)](https://huggingface.co/datasets/HKBU-KnowComp/CodeWM-RL) | [Trained LoRA Checkpoints (Hugging Face)](https://huggingface.co/HKBU-KnowComp/CodeWM-RL) | [License (Apache 2.0)](./LICENSE)

---

## Key Results

Closed-loop planning success (%) under the revised planner at 16 calls per phase (`Val`: 14 tasks, `Test`: 19 held-out tasks, `All`: all 33 main tasks, `Extra-Test`: 9 unseen BabyAI tasks). Multi-run entries report three-run means (two evaluated runs for 9B reasoning on `Test`).

| Model | Val (14) | Test (19) | All (33) | Extra-Test (9) |
| :--- | :---: | :---: | :---: | :---: |
| Random policy | 12.1 | 11.1 | 11.5 | -- |
| DeepSeek-V3 671B (zero-shot) | 60.7 | 61.6 | 61.2 | -- |
| Qwen3.5-4B + GIF-MCTS | 15.7 | 23.2 | 20.0 | -- |
| Qwen3.5-4B SFT | 25.7 | 36.3 | 31.8 | 47.8 |
| **Qwen3.5-4B CodeWM-RL** | **52.4** | **44.2** | **47.7** | **55.9** |
| Llama-3.1-8B SFT | 26.4 | -- | -- | 37.8 |
| **Llama-3.1-8B CodeWM-RL** | **29.3** | -- | -- | **41.1** |
| Qwen3.5-9B SFT | 37.1 | -- | -- | 58.9 |
| **Qwen3.5-9B CodeWM-RL** | **45.0** | -- | -- | **70.4** |
| Qwen3.5-9B trace-SFT (reasoning) | 57.1 | 57.9 | -- | 75.6 |
| **Qwen3.5-9B CodeWM-RL (reasoning)** | **56.4** | **64.0** | -- | **88.5** |

On Qwen3.5-4B, effect-stratified GRPO eliminates the no-op collapse seen under uniform replay rewards (effective Test pickup accuracy rises from 1.9% to 81.6%) and reaches 2.4--3.0x the overall control success of WorldCoder and GIF-MCTS at equal budget. With reasoning enabled, Qwen3.5-9B CodeWM-RL reaches 64.0% on Test, outperforming zero-shot DeepSeek-V3 671B (61.6%), and 88.5% on Extra-Test.

---

## Method Overview

CodeWM-RL addresses three failure modes that arise when training small models to write world models from replay feedback:

1. **Effect-stratified GRPO (`codewm_rl/py_rl_reward.py`, `scripts/train_py_grpo.py`).** In random exploration logs, movement dominates while key interactions like `pickup`, `drop`, and `toggle` make up roughly 10% of transitions. Under uniform accuracy, no-op shortcut programs receive positive GRPO advantage. Effect-stratified rewards group transitions by `(action, changed_state)` and average across groups, weighing rare interactions equally without environment metadata.
2. **Phase-decoupled state and outcome synthesis (`scripts/general_py_probe.py`).** World models are factored into `StateModel` (next-state transitions) and `OutcomeModel` (reward and termination). Every logged step teaches state transitions, whereas random play rarely hits goal rewards, so RL helps state code while eroding SFT reward priors. CodeWM-RL loads the GRPO adapter for `StateModel` and keeps the frozen SFT adapter for `OutcomeModel` on one shared backbone.
3. **Planner-aware selection (`codewm_rl/wm_planner.py`, `scripts/eval_wm_control.py`).** At test time, candidates are scored strictly on the fitting log `T_fit` using effect-stratified state accuracy, precision-safe outcome scoring, and planner-optimism filtering (`--select effect_prec_opt`) that rejects pairs under which the planner finds no reward.

---

## Quick Start

### Installation

Python 3.10+ (tested on Python 3.11) is recommended.

```bash
git clone https://github.com/HKBU-KnowComp/CodeWM-RL.git
cd CodeWM-RL

python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
```

Verify the setup with the unit tests:

```bash
pytest -q tests
```

### Reproduce Paper Figures and Tables

Pre-aggregated summary JSONs are included under `scripts/paper/*.json`, so you can regenerate the paper plots and Test-set tables immediately without a GPU:

```bash
export CODEWM_PAPER_ASSETS=outputs/figures

python3 scripts/paper/make_ablation_figure.py
python3 scripts/paper/make_asymmetry_figure.py
python3 scripts/paper/make_extensions_figure.py
python3 scripts/paper/test_set_summary.py
```

---

## Running Training & Evaluation

### 1. Generate Procedural Worlds & SFT Data

Build deterministic procedural worlds and single-bug repair pairs with zero API cost:

```bash
python3 scripts/build_py_sft.py \
  --family-set all \
  --n-per-family 300 \
  --repair-per-phase 1 \
  --out runs/data/proc_sft.jsonl
```

### 2. Supervised Fine-Tuning (LoRA SFT)

Train the initial LoRA adapter (used both to initialize GRPO and as the frozen `OutcomeModel` adapter at test time):

```bash
torchrun --nproc_per_node=4 scripts/train_py_sft.py \
  --base-model Qwen/Qwen3.5-4B \
  --data runs/data/proc_sft.jsonl \
  --out runs/sft_4b \
  --epochs 2
```

For single-GPU training, replace `torchrun --nproc_per_node=4` with `python3`.

### 3. Effect-Stratified GRPO

Train the `StateModel` LoRA adapter with sandbox replay verification (other `--reward-mode` ablations: `uniform`, `macro`, `macro_only`, `effect_field`):

```bash
python3 scripts/train_py_grpo.py \
  --base-model Qwen/Qwen3.5-4B \
  --init-adapter runs/sft_4b/final \
  --out runs/grpo_effect_s0 \
  --include-coldstart \
  --reward-mode effect \
  --phase-a-only \
  --repair-turn \
  --steps 160 \
  --seed 0
```

### 4. Probe Synthesis & Closed-Loop Control Evaluation

Synthesize world models on any benchmark suite (`dev14`, `test16`, `confirm6`, `fresh10`, `ext6`, `cwmb9`) with decoupled adapters, then evaluate closed-loop planning on unseen seeds:

```bash
python3 scripts/general_py_probe.py \
  --backend student \
  --base-model Qwen/Qwen3.5-4B \
  --adapter runs/grpo_effect_s0/final \
  --outcome-adapter runs/sft_4b/final \
  --suite test16 \
  --k 4 --state-turns 4 --outcome-turns 4 \
  --out runs/probe/codewm_rl_test16

python3 scripts/eval_wm_control.py \
  --suite test16 \
  --episodes 10 \
  --select effect_prec_opt \
  --model codewm_rl=runs/probe/codewm_rl_test16 \
  --out runs/control/codewm_rl_test16
```

To run budget-matched test-time search baselines (`--method gifmcts` or `worldcoder`), use `scripts/search_py_baseline.py`. For reasoning-mode trace collection and SFT mixing, see `scripts/collect_think_traces.py` and `scripts/build_think_sft_mix.py`. Teacher API runs read keys from `.env` (`cp .env.example .env`).

---

## Repository Structure

```
codewm_rl/          Core Python package
  factored_py.py      Sandboxed StateModel + OutcomeModel execution and repair feedback
  py_rl_reward.py     Replay verifier rewards (uniform, macro, effect, ablations)
  proc_py_worlds.py   Procedural Python world generators (v1); extended by proc_py_v2.py
  diff_summary.py     Domain-agnostic trajectory diff summarizer
  wm_planner.py       Closed-loop planners (discrete graph BFS, continuous shooting MPC)
  probe_envs.py       Benchmark suites (dev14, test16, confirm6, fresh10, cwmb9, ext6)
  ext_envs.py         Zero-shot external adapters (AutumnBench, MinAtar, PDDLGym)
  cont_param_fit.py   AST-level least-squares float constant fitting on T_fit
  plan_reward.py      Optional closed-loop plannability reward term
scripts/            Data generation, SFT/GRPO training, probing, search, control eval
  paper/              Summary JSONs and figure/table reproduction scripts
configs/            Split definitions (split.yaml, heldout_fresh10.yaml, teacher.yaml)
tests/              Unit tests for sandbox, verifier, rewards, worlds, search, adapters
```

---

## External Benchmarks & Licenses

- **Code & Qwen3.5 LoRA adapters:** [Apache 2.0](./LICENSE).
- **Llama-3.1-8B LoRA adapters:** Subject to the Llama 3.1 Community License Agreement.
- **Benchmark environments:** MiniGrid and BabyAI (Apache 2.0), Gymnasium (MIT), MinAtar (GPL-3.0).
- **Optional external transfer suite (`ext6`):** `codewm_rl/ext_envs.py` wraps unmodified AutumnBench, MinAtar, and PDDLGym simulators. Point `CODEWM_RL_EXT_BENCH` to your external benchmark directory (defaults to `runs/ext_bench`):

```bash
export CODEWM_RL_EXT_BENCH=/path/to/ext_bench
# Expected layout:
#   $CODEWM_RL_EXT_BENCH/py311/          # minatar, pddlgym
#   $CODEWM_RL_EXT_BENCH/autumn/pkg/     # Autumn.cpp Python bindings
#   $CODEWM_RL_EXT_BENCH/autumn/sexp/    # AutumnBench .sexp program files
# Optional: set AUTUMN_PYTHON if Autumn.cpp uses a separate Python binary.
```
