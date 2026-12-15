# Research Experiment Specification · v0.2
**Title**: *Progressive Mechanistic Stabilization in Neural Network Training: Functional Equivalence, Representation Dynamics, and Optimizer-State Dependence*

## 1. Central Research Question
> How does the internal computational organization of a neural network respond to controlled perturbations at different stages of training, and how does this stabilization relate to predictive generalization, representation geometry, and optimizer state?

### Framing Update (Post-Audit & ICLR 2026 Literature)
Moisescu-Pareja et al. (ICLR 2026, `arXiv:2512.25060`) establish that Clock and Pizza solutions in modular addition share geometrically and topologically equivalent representation manifolds under their assumptions. Accordingly, we do **not** treat Clock-versus-Pizza class flipping as the primary definition of algorithmic change. Instead, we measure **progressive mechanistic stabilization** across:
1. Invariant embedding representation geometry (top-8 PC principal-angle subspace distance, $1 - \overline{\cos\theta}$).
2. Logit-generating computation (`mean_logit_l2` and `delta_val_loss`).
3. Diagnostic organization (`distance_irrelevance` $D_i$, `gradient_symmetricity` $S_g$, and Fourier concentration).
4. Causal necessity via principal-component / circuit interventions.

## 2. Cohort Inventory (Reconciled)
| Cohort | Config / `attn_coeff` | Parent Runs Trained | Parents Forked | Total Branches | Purpose |
| :--- | :--- | :---: | :---: | :---: | :--- |
| Pilot | `baseline.yaml` (`0.70`) | 5 (`seeds 11, 22, 33, 44, 55`) | 3 (`11, 22, 33`) | 81 (`3 × 3 × 3 × 3`) | Calibrate $\alpha$ & phase checkpoints |
| Confirmatory | `confirmatory.yaml` (`0.70`) | 5 (`seeds 101–105`) | 5 (`101–105`) | 120 (`5 × 4 × 3 × 2`) | Pre-specified replication (`steps 50–5000`) |
| Parent Dynamics | `0.70` combined | 10 (`pilot + confirmatory`) | — | — | Seed-to-seed baseline & late-drift audit |
| Adam-Reset Ablation | `0.70` | 2 (`seeds 22, 33` from pilot) | 2 | 12 (`2 × 2 × 3`) | Test Adam $(m_t, v_t)$ vs. weight noise |
| Higher Attention | `attn075.yaml` (`0.75`) | 3 (`seeds 201–203`) | 1 (`seed 203`) | 24 (`1 × 4 × 3 × 2`) | Exploratory Clock-regime check |

## 3. Audited Baselines & Invariant Representation Findings
- **Independent Seed-to-Seed Baseline (10 parents, 45 pairs at step 20,000)**:
  - Raw fingerprint distance $D_{\mathrm{alg}}$: `mean = 0.2636` (`min = 0.0884`, `max = 0.4748`); z-scored `mean = 3.0711`.
  - Top-8 PC subspace distance ($1 - \overline{\cos\theta}$): `mean = 0.7877` (`min = 0.7566`, `max = 0.8360`).
- **Within-Run Late Fluctuation (5 pilot parents, step 15,000 $\to$ 20,000)**:
  - Raw $D_{\mathrm{alg}}$: `mean = 0.0148` (`max = 0.0266`).
- **PCA-Jitter Resolution**:
  - The raw `0.0170` residual in `delta_circularity` at `step=5000` (`max = 0.1685`) was a PCA-component-ordering artefact.
  - Under the invariant top-8 subspace distance (`subspace_dist`), sensitivity drops **866×** from `step=50` (`mean = 0.1559`, `p90 = 0.5149`, `max = 0.5374`) to `step=5000` (`mean = 0.00018`, `p90 = 0.00029`, `max = 0.00187`).
  - `delta_dist_irrel` drops **57×** (`0.0327 -> 0.00057`), `delta_grad_sym` drops **62×** (`0.0284 -> 0.00046`), and `mean_logit_l2` drops **67×** (`24.29 -> 0.36`).
- **Null Prediction Results**:
  - Leave-one-parent-out Ridge regression on 6 summary features at `step 50..5000` ($N=10$): $R^2 \le 0.003$.
  - Step-5,000 attention entropy correlates with concurrent `gs_5000` ($r = +0.945, p < 0.0001$) and `gs_20000` ($r = +0.669, p = 0.034$), **not** with future drift $\Delta S_g = S_g(20000) - S_g(5000)$ ($r = -0.040, p = 0.912$).

## 4. Staged Next-Experiment Programme
1. **Stage 1 (Next): Fixed-Horizon Forking ($K = 5{,}000$ updates)** at `steps = [50, 150, 500, 5000]` with **immediate post-perturbation evaluation** (`t+0` loss, logit L2, and gradient change) + trajectory snapshots (`+500`, `+2000`, `+5000`), isolating checkpoint sensitivity from remaining training budget.
2. **Stage 2: 2×2 Weight vs. Adam-State Factorial** (Control / Weight-only / Reset-only / Joint) + longer continuation (e.g. 60,000 steps) on a subset.
3. **Stage 3: Robustness** on a second modulus (e.g. $p=53$ or $61$), second split, and larger parent cohort ($\ge 20$ parents).
