# Research Status & Living Tracker: Stability of Learned Algorithms

> **Purpose:** Single source of truth for research objectives, milestone progress, verified results, and pending work so the project stays on track and every claim is backed by observed files or tool outputs.

---

## 1. Research Objectives & Hypotheses

**Working Title:** *The Stability of Learned Algorithms During Neural Network Training*  
**Primary Research Question:** When does a neural network's learned computational algorithm become resistant to small perturbations in its training trajectory?

**Secondary Questions:**
1. Can two networks achieve comparable predictive performance while implementing different algorithms?
2. Does algorithmic stability emerge before or after out-of-distribution (test) generalisation?
3. Can intermediate representations predict the final algorithm?
4. Does perturbation magnitude determine whether an algorithm changes?

**Hypotheses:**
- **H1:** Early training is more sensitive to perturbations than late training (algorithm disagreement decreases with fork time).
- **H2:** Different algorithms can emerge from nearly identical checkpoints (distinct algorithm fingerprints with similar test accuracy).
- **H3:** Algorithmic identity stabilises at a different time from predictive accuracy.
- **H4:** Intermediate representations contain information about the eventual algorithm (predictable above baseline using parent-level splits).

---

## 2. Confirmed Implementation Decisions

1. **Codebase strategy:** Reuse the original `fjzzq2002/pizza` architecture and diagnostics first, then refactor into `learned-algorithm-stability/src/algostab/`.
2. **Experiment tracking:** Simple structured **JSONL and CSV** logs + JSON manifests (no MLflow/W&B service).
3. **Compute execution:** Run everything locally first on **Apple M5 Pro (MPS)** before scaling to Kaggle 2× T4 GPUs.

---

## 3. Milestone Progress & Verified Achievements

### Milestone 1 — Reference Reproduction (`DONE`)
- **Cloned reference repo:** `pizza/` (`fjzzq2002/pizza`).
- **Environment verified:** PyTorch `2.8.0` with `mps: True` on M5 Pro.
- **Phase-transition region identified** in `pizza/result/1l_fixedwidth.csv` (1,947 filtered 1-layer ReLU runs, `d_model=128`, `C=59`, `circularity > 0.9`):
  - `attn_coeff` in `[0.65, 0.75)` exhibits both Pizza-like (`gradient_sim > 0.9`, `distance_irrelevance < 0.5`) and Clock-like (`gradient_sim < 0.7`, `distance_irrelevance > 0.7`) solutions.
- **Saved reference checkpoints verified** (via scratch script `verify_pizza_ref.py`):
  - `p99zdpze5l` (`ModelA`, `attn_coeff=0.000`): `acc=1.0000`, `norm=22.854`, `dist_irrel=0.1717`, `grad_sym=0.9937`, `circularity=0.9978` (Pizza).
  - `l8k1hzciux` (`ModelB`, `attn_coeff=1.000`): `acc=1.0000`, `norm=24.814`, `dist_irrel=0.8483`, `grad_sym=0.3336`, `circularity=0.9989` (Clock).
  - `2k4ohj6bhd` (`attn_coeff=0.804`): `acc=1.0000`, `norm=25.063`, `dist_irrel=0.7201`, `grad_sym=0.7813`, `circularity=0.7342` (Mixed).
- **From-scratch 20,000-epoch MPS training verified** (`C=59`, `n_layers=1`, `d_model=128`, `n_heads=4`, `ReLU`, `lr=1e-3`, `weight_decay=2.0`, `frac=0.8`, `seed=11`, float64-precision cross-entropy):
  - `attn_coeff=0.00` (98.6s): `te_acc=1.0000`, `te_loss=1.96e-07`, `norm=23.19`, `dist_irrel=0.3782`, `grad_sym=0.9928`, `circ=0.9894`.
  - `attn_coeff=0.70` (100.7s): `te_acc=1.0000`, `te_loss=1.95e-07`, `norm=23.92`, `dist_irrel=0.5390`, `grad_sym=0.6667`, `circ=0.9711`.
  - `attn_coeff=1.00` (111.5s): `te_acc=1.0000`, `te_loss=1.91e-07`, `norm=24.21`, `dist_irrel=0.8259`, `grad_sym=0.2921`, `circ=0.9707`.

### Milestone 2 — Reliable Checkpointing & Core Package (`IN PROGRESS`)
- **Implemented modules** under `learned-algorithm-stability/src/algostab/`:
  - `utils/`: `reproducibility.py`, `hashing.py`, `logging.py`
  - `data/`: `modular_addition.py`, `splits.py`
  - `models/`: `clock_pizza_model.py`, `model_factory.py`
  - `training/`: `optimizer.py`, `checkpoint.py`, `metrics.py`, `trainer.py`
- **Configs created:** `configs/reproduction/clock_pizza.yaml`, `configs/parent_training/baseline.yaml`.
- **Remaining for Milestone 2:**
  - Write and run unit tests (`tests/test_data.py`, `tests/test_model.py`, `tests/test_checkpoint.py`, `tests/test_state_restore.py`), including an unperturbed-fork numerical equivalence test.

### Milestone 3 — Perturbation Engine (`IN PROGRESS`)
- **Implemented modules** under `learned-algorithm-stability/src/algostab/forking/`:
  - `state_restore.py`, `perturbations.py` (isolated generator + per-tensor diagnostics), `fork_manager.py`, `branch_trainer.py`.
- **Config created:** `configs/perturbation/pilot.yaml`.
- **Remaining for Milestone 3:**
  - Write and run `tests/test_perturbations.py` and `tests/test_algorithm_metrics.py`.
  - Create CLI runner scripts under `scripts/` (`train_parent.py`, `fork_checkpoint.py`, `run_perturbation_sweep.py`, `evaluate_parent.py`).

### Milestone 4 — Algorithmic Stability Analysis (`PENDING`)
- Implement `src/algostab/stability/` (`algorithm_stability.py`, `functional_stability.py`, `performance_stability.py`, `statistical_analysis.py`).
- Run 3–5 parent models in the `attn_coeff=0.70` regime, identify phase checkpoints (`C1`–`C4`), and execute the pilot (~225 branches).

### Milestone 5 — Mechanistic & Predictive Analysis (`PENDING`)
- Implement `src/algostab/analysis/causal_ablation.py` and `algorithm_classifier.py`.
- Validate causal circuits and test H4 (predicting final algorithm from intermediate checkpoints using parent-level splits).

---

## 4. Verification Discipline (Anti-Hallucination Rules)
1. Only mark a milestone or test as passing after executing it and observing all assertions pass.
2. Record exact command, seed, `dataset_hash`, and `model_hash` in manifests (`experiments/manifests/`).
3. Update this file whenever a milestone, test suite, or pilot experiment completes.
