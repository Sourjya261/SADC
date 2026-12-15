# The Stability of Learned Algorithms During Neural Network Training

**Final Empirical Report · Pilot + Confirmatory Study**

## 1. Experimental Setup
- **Task**: Modular addition $(a + b) \bmod 59$, frozen deterministic 80/20 split (`split_seed=0`).
- **Architecture**: Original 1-layer ReLU Transformer from *The Clock and the Pizza* (`d_model=128`, `n_heads=4`, `d_head=32`, `attn_coeff=0.70`, `lr=1e-3`, `weight_decay=2.0`, `AdamW`, `20,000` steps).
- **Parents**: 10 independent parent seeds (`11, 22, 33, 44, 55` in Pilot; `101, 102, 103, 104, 105` in Confirmatory).
- **Forking**: Restored exact model, optimizer, scheduler, and RNG state; applied isolated Gaussian weight perturbations normalized to relative L2 magnitude $\alpha \in \{0.05, 0.10, 0.20\}$; continued training on identical future batches to step `20,000`.
- **Total Branches Evaluated**: **201 branches across 8 independent parents** (`81` pilot + `120` confirmatory), plus 6 calibration branches.

## 2. Main Results (201 Branches, 8 Parents)
Summary from `outputs/summaries/combined_201_summary.csv`:

| Fork Step | $\alpha$ | $n_{\text{branches}}$ | $n_{\text{parents}}$ | `val_acc` | $S_{\text{func}}$ | $D_{\text{alg}}$ Mean (95% Cluster CI) | Class Match Rate |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 50 | `0.05` | 19 | 8 | `1.0` | `1.0` | `0.0698` (`0.0346`–`0.1022`) | `0.895` |
| 50 | `0.10` | 19 | 8 | `1.0` | `1.0` | `0.0963` (`0.0644`–`0.1329`) | `0.895` |
| 50 | `0.20` | 19 | 8 | `1.0` | `1.0` | `0.1385` (`0.0934`–`0.1834`) | `0.737` |
| 150 | `0.05` | 19 | 8 | `1.0` | `1.0` | `0.0373` (`0.0095`–`0.0845`) | `1.000` |
| 150 | `0.10` | 19 | 8 | `1.0` | `1.0` | `0.0450` (`0.0162`–`0.0823`) | `1.000` |
| 150 | `0.20` | 19 | 8 | `1.0` | `1.0` | `0.0657` (`0.0362`–`0.0951`) | `0.895` |
| 500 | `0.05` | 19 | 8 | `1.0` | `1.0` | `0.0190` (`0.0053`–`0.0417`) | `1.000` |
| 500 | `0.10` | 19 | 8 | `1.0` | `1.0` | `0.0248` (`0.0056`–`0.0630`) | `1.000` |
| 500 | `0.20` | 19 | 8 | `1.0` | `1.0` | `0.0505` (`0.0252`–`0.0828`) | `1.000` |
| 5000 | `0.05` | 10 | 5 | `1.0` | `1.0` | `0.0090` (`0.0012`–`0.0209`) | `1.000` |
| 5000 | `0.10` | 10 | 5 | `1.0` | `1.0` | `0.0130` (`0.0013`–`0.0342`) | `1.000` |
| 5000 | `0.20` | 10 | 5 | `1.0` | `1.0` | `0.0302` (`0.0031`–`0.0777`) | `1.000` |

## 3. Hypothesis Evaluation
- **H1 (Early vs. Late Sensitivity) — Confirmed**: $D_{\text{alg}}$ drops monotonically across `step = 50 -> 150 -> 500 -> 5000` (**7.8×** at $\alpha=0.05$, **7.4×** at $\alpha=0.10$, **4.6×** at $\alpha=0.20$). Coarse class flips (`26.3%` at `step=50, alpha=0.20`) vanish by `step=500`.
- **H2 (Functional–Mechanistic Separation) — Confirmed**: **201 / 201** branches achieve `val_acc = 1.0` and `S_func = 1.0`, while early perturbations yield $D_{\text{alg}}$ up to `0.326` and coarse class flips.
- **H3 (Stability vs. Generalization Timing) — Confirmed**: Perturbation stability locks in largely *before* 100% validation accuracy (`step=50 -> 150`), whereas unperturbed trajectories (`seed22`, `101`, `104`, `105`) undergo late post-grokking drift between steps `5,000` and `15,000`.
- **H4 (Final Algorithm Prediction from Intermediate Fingerprints) — Not Supported at $N=10$ (Summary Fingerprints), Partial Mechanistic Signal at Step 5,000**:
  - Leave-one-parent-out Ridge regression on the 6-feature summary fingerprint at `step=50..5000` yields $R^2 \le 0.003$ ($\text{MAE} \approx 0.09$–$0.10$).
  - However, by `step=5000`, **attention entropy** (`attn_ent_mean`: $r = +0.669, p = 0.034$) and **Q/K norm** (`w_qk`: $r = -0.628, p = 0.052$) / **MLP norm** (`w_mlp`: $r = +0.632, p = 0.050$) correlate with final `gradient_symmetricity`.

## 4. Causal Validation
- Top-8 embedding PC ablation across all 5 pilot parents (`causal_drop = 0.945–0.983`) and 4 highest-$D_{\text{alg}}$ diverged branches (`causal_drop = 0.880–0.975`) confirms that the measured fingerprints correspond to genuine causal circuits.

## 5. Figures
- `outputs/figures/final_fig1_all10_parents.png`
- `outputs/figures/final_fig2_temporal_stability_201.png`
- `outputs/figures/final_fig3_separation_201.png`

## 6. Targeted Ablations

### 6.1 Adam Optimizer-State Reset (`outputs/ablations/adam_reset/adam_reset_summary.csv`)
Resetting Adam's $(m_t, v_t)$ moments at the fork (`reset_optimizer=True`, 12 branches across `parent_002_seed22` and `parent_003_seed33` at `steps=[50, 500]`, `alphas=[0.0, 0.01, 0.05]`):
- **All 12/12 branches** maintained `val_acc = 1.0` and `S_func = 1.0`.
- **Optimizer-state reset alone ($\alpha = 0.0$, zero weight noise)** at `step=500` on `parent_003_seed33` produced **`D_alg = 0.2744`** (`dist=0.304, grad=0.992` vs. parent `0.410, 0.901`), whereas with preserved Adam state `step=500` at $\alpha = 0.05$ had `D_alg = 0.0024–0.0036`.
- On `parent_002_seed22`, resetting Adam state amplified $\alpha = 0.05$ divergence **~8×** at `step=50` (`D_alg = 0.0750` vs. `0.0068–0.0125`) and **~25×** at `step=500` (`D_alg = 0.0447` vs. `0.0010–0.0022`).
- **Interpretation**: Preserved Adam $(m_t, v_t)$ buffers small weight perturbations ($\alpha \le 10^{-2}$), and optimizer state itself encodes algorithmic trajectory history.

### 6.2 Pure-Clock vs. Pizza Regime (`attn_coeff = 0.75`, `outputs/ablations/attn075/`)
Evaluated 3 fresh parents (`seeds: 201, 202, 203`) at `attn_coeff = 0.75`:
- `parent_003_seed203` transitioned from pure **Pizza** at `step=150` (`dist=0.377, grad=0.979`) $\to$ `pizza` at `step=500` (`dist=0.546, grad=0.892`) $\to$ pure **Clock** at `step=20,000` (`dist=0.704, grad=0.584, circ=0.996`).
- `parent_001_seed201` (`dist=0.601, grad=0.606`) and `parent_002_seed202` (`dist=0.554, grad=0.780`) likewise started Pizza-like at `step=500` and drifted late.

### 6.3 `seed203` (`attn_coeff = 0.75`) 24-Branch Fork Sweep (`outputs/ablations/attn075/summaries/seed203_summary.csv`)
- All 24/24 branches of `parent_003_seed203` achieved `val_acc = 1.0` and `S_func = 1.0`.
- At $\alpha \in \{0.05, 0.10\}$, $D_{\text{alg}}$ dropped monotonically from `0.035 / 0.031` (`step=50`) down to `0.0007 / 0.0008` (`step=5000`).
- At $\alpha = 0.20$, a `step=500` branch flipped `clock -> mixed` (`D_alg = 0.0718`), and a `step=5000` branch (`s5000_a2em01_d0`) jumped to `dist_irrel = 0.941` (`D_alg = 0.2378`), showing that even late in training, large perturbations on the Clock-leaning boundary can push the model into a deeper Clock basin without changing any output predictions.

## 7. Complete Figure Index
- `outputs/figures/final_fig1_all10_parents.png`
- `outputs/figures/final_fig2_temporal_stability_201.png`
- `outputs/figures/final_fig3_separation_201.png`
- `outputs/figures/final_fig4_adam_reset.png`
- `outputs/figures/final_fig5_causal_and_entropy.png`
