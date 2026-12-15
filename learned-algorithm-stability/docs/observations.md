# Research Observations Log

## Observation 1 — Reference Reproduction (Milestone 1)
- Date: 2026-12-13
- Reference repository: `fjzzq2002/pizza` (`1l_fixedwidth.csv`, `code/save/`).
- Verified saved reference models:
  - `p99zdpze5l` (`ModelA`, `attn_coeff=0.000`): `acc=1.0000`, `dist_irrel=0.1717`, `grad_sym=0.9937`, `circularity=0.9978` (`pizza`).
  - `l8k1hzciux` (`ModelB`, `attn_coeff=1.000`): `acc=1.0000`, `dist_irrel=0.8483`, `grad_sym=0.3336`, `circularity=0.9989` (`clock`).
- Analysis of `1l_fixedwidth.csv` (1,947 filtered 1-layer ReLU runs, `d_model=128`, `C=59`, `circularity > 0.9`):
  - `attn_coeff` in `[0.65, 0.75)` is the phase-transition regime where both Pizza-like (`grad_sym > 0.9, dist_irrel < 0.5`) and Clock-like (`grad_sym < 0.7, dist_irrel > 0.7`) solutions emerge.

## Observation 2 — 5 Independent Parents at `attn_coeff = 0.70`
- Config: `configs/parent_training/baseline.yaml` (`C=59`, `n_layers=1`, `d_model=128`, `n_heads=4`, `ReLU`, `attn_coeff=0.70`, `lr=1e-3`, `weight_decay=2.0`, `frac=0.8`, `split_seed=0`, `epoch=20000`).
- All 5 parents (`seeds: 11, 22, 33, 44, 55`) reached `train_acc = 1.0` and `val_acc = 1.0` by step 400–500, with final `val_loss` in `[1.86e-7, 4.27e-7]`.
- Final step-20,000 fingerprints:
  - `parent_001_seed11`: `dist_irrel=0.692`, `grad_sym=0.882`, `circularity=0.773` (`mixed`)
  - `parent_002_seed22`: `dist_irrel=0.604`, `grad_sym=0.630`, `circularity=0.998` (`mixed`, Clock-leaning)
  - `parent_003_seed33`: `dist_irrel=0.410`, `grad_sym=0.901`, `circularity=0.995` (`pizza`)
  - `parent_004_seed44`: `dist_irrel=0.421`, `grad_sym=0.923`, `circularity=0.861` (`pizza`)
  - `parent_005_seed55`: `dist_irrel=0.565`, `grad_sym=0.891`, `circularity=0.950` (`mixed`)

## Observation 3 — Post-Generalization Algorithmic Drift (H3 Signal)
- In `parent_002_seed22`, `val_acc` hits `1.0` at step 500 with a strongly Pizza-like signature (`dist_irrel=0.422`, `grad_sym=0.966`, `circularity=0.667`).
- Between steps 5,000 and 15,000—well after 100% validation accuracy—the model drifts to `dist_irrel=0.604`, `grad_sym=0.630`, `circularity=0.998`.
- This motivates testing forks at:
  - `C1` (step 50, pre-grokking, `val_acc=0.0`),
  - `C2` (step 150, emerging, `val_acc ~ 0.78–0.84`),
  - `C3` (step 500, immediate post-grokking, `val_acc=1.0`),
  - `C4` (step 5000, late pre-drift, `val_acc=1.0`).

## Observation 4 — Perturbation Scale Calibration (`parent_002_seed22`)
- Initial small scales ($\alpha \le 10^{-2}$) at `step=50` and `step=500` produced negligible algorithmic drift ($D_{\text{alg}} \le 0.0049$, `grad_sym` within `0.004` of parent).
- Broad calibration (`outputs/summaries/calibration_broad.csv`, $\alpha \in \{0.05, 0.10, 0.20\}$) revealed a sharp temporal stability transition (**H1** + **H2**):
  - **At `step=50` (`val_acc = 0.0`, pre-grokking)**:
    - $\alpha = 0.05 \to D_{\text{alg}} = 0.0096$ (`dist=0.600, grad=0.622`)
    - $\alpha = 0.10 \to D_{\text{alg}} = 0.0707$ (`dist=0.593, grad=0.700`)
    - $\alpha = 0.20 \to D_{\text{alg}} = 0.1754$ (`dist=0.517, grad=0.779`)
  - **At `step=500` (`val_acc = 1.0`, post-grokking)**:
    - $\alpha = 0.05 \to D_{\text{alg}} = 0.0023$ (`dist=0.605, grad=0.628`)
    - $\alpha = 0.10 \to D_{\text{alg}} = 0.0005$ (`dist=0.605, grad=0.630`)
    - $\alpha = 0.20 \to D_{\text{alg}} = 0.0041$ (`dist=0.603, grad=0.626`)
- Across **all** 6 branches, `val_acc = 1.0000`, `functional_agreement = 1.0000`, and `delta_val_loss < 1e-8`, demonstrating **functional-mechanistic separation (H2)** and **early-vs-late stability transition (H1)** at $\alpha \in \{0.05, 0.10, 0.20\}$.

## Observation 5 — Full 81-Branch Pilot Summary, Causal Ablations & H4
- Aggregated 81 branches across 3 parents (`parent_001_seed11`, `parent_002_seed22`, `parent_003_seed33`), 3 fork steps (`50, 150, 500`), and 3 scales (`0.05, 0.10, 0.20`) in `outputs/summaries/pilot_summary.csv`.
- **H2 (Functional–Mechanistic Separation)**: All 81/81 branches achieved `val_acc = 1.0` and `S_func = 1.0`, while `D_alg` reached up to `0.274` (`parent_003_seed33_s50_a5em02_d2`) with coarse class flips (`class_match_rate = 0.889`) at `step=50`.
- **H1 & H3 (Temporal Transition Before Full Generalization)**:
  - $\alpha = 0.05$: $D_{\text{alg}}$ drops **9.7×** (`0.0848` at `step=50` $\to$ `0.0100` at `step=150` $\to$ `0.0088` at `step=500`).
  - $\alpha = 0.10$: $D_{\text{alg}}$ drops **13.0×** (`0.0858` $\to$ `0.0280` $\to$ `0.0066`).
  - $\alpha = 0.20$: $D_{\text{alg}}$ drops **3.2×** (`0.1312` $\to$ `0.0630` $\to$ `0.0416`).
- **Causal Ablation on Diverged Branches**: Keeping top-8 embedding PCs retains `0.798–1.000` accuracy; ablating them drops accuracy by `0.880–0.975`.
- **H4 (Final Algorithm Prediction, $N=5$ parents)**: Leave-one-parent-out Ridge regression from `step=50, 150, 500, 1000` yielded negative $R^2$ (`-0.52` to `-0.60`), consistent with `parent_002_seed22` drifting late (steps 5,000–15,000) after looking Pizza-like at step 500.



## Observation 6 — 120-Branch Confirmatory & 201-Branch Combined Analysis
- Trained 5 fresh confirmatory parents (`seeds: 101..105`, `configs/parent_training/confirmatory.yaml`) and ran 120 branches (`steps: 50, 150, 500, 5000`, `alphas: 0.05, 0.10, 0.20`, 2 directions/scale).
- Combined dataset (`outputs/summaries/combined_201_summary.csv`): **201 branches across 8 independent parents**.
- **100% (201/201)** achieved `val_acc = 1.0` and `S_func = 1.0`.
- Monotonic drop in $D_{\text{alg}}$ across `step = 50 -> 150 -> 500 -> 5000`:
  - $\alpha = 0.05$: `0.0698 -> 0.0373 -> 0.0190 -> 0.0090` (**7.8× drop**)
  - $\alpha = 0.10$: `0.0963 -> 0.0450 -> 0.0248 -> 0.0130` (**7.4× drop**)
  - $\alpha = 0.20$: `0.1385 -> 0.0657 -> 0.0505 -> 0.0302` (**4.6× drop**)
- Coarse class match rate at $\alpha = 0.20$: `0.737` (`step=50`) $\to$ `0.895` (`step=150`) $\to$ `1.000` (`step=500` and `step=5000`).
- **H4 across all 10 parents (`N=10`)**: Leave-one-parent-out Ridge regression at `step=50..5000` yielded $R^2 \in [-0.24, 0.003]$ ($\text{MAE} \approx 0.09$–$0.10$), confirming that early/mid fingerprints do not linearly predict final mechanism across independent seeds due to late post-grokking drift.
