# Paper Outline: When Does a Learned Algorithm Lock In?

**Working Title**: *When Does a Learned Algorithm Lock In? Trajectory Perturbations and Mechanistic Stability in Modular Addition*

## Core Narrative Thread (Story-First, Jargon-Light)
Suppose two neural networks are trained on the exact same task, achieve 100% validation accuracy, and agree on every single input–output pair. From the outside, they look identical. Yet inside, they can compute the answer using completely different strategies.

This paper asks a simple, concrete question: **at what point during training does a network's internal computational strategy become resistant to small disturbances along its training path?**

By branching ("forking") identical training runs at four milestones—before generalization (`step 50`), during early structure formation (`step 150`), right after 100% accuracy (`step 500`), and late in training (`step 5000`)—we follow what happens when weights are nudged and training resumes on the exact same future batches. Across 201 branches from 8 independent parent runs (plus targeted ablations), a clear story emerges:

1. **Same outputs, different algorithms**: Every single branch reaches 100% validation accuracy and agrees with its parent on 100% of inputs, yet early nudges frequently redirect the network into a measurably different internal algorithm.
2. **Stability arrives before perfection**: Most of this algorithmic sensitivity vanishes between `step 50` and `step 150`—*before* the network reaches 100% validation accuracy—and disappears almost completely by `step 500`–`5000`.
3. **Quiet drift after 100% accuracy**: Paradoxically, even after a run has achieved 100% accuracy and looks stable to weight nudges, unperturbed trajectories can still drift slowly between `step 5000` and `step 15000`—making early checkpoints poor linear predictors of the final algorithm, though attention-head concentration at `step 5000` foreshadows which runs will drift.
4. **Why tiny nudges don't stick**: Small weight perturbations ($\le 1\%$) are absorbed because Adam's running momentum and variance terms pull the weights back onto the parent's path; resetting Adam's state at `step 500` alone—with zero weight noise—is enough to push a run into a shifted internal mechanism.

---

## Section-by-Section Outline & Figure Plan

### 1. Introduction (~1 page)
- **Hook**: Accuracy and loss tell us *whether* a network solves a task, not *how*. In modular arithmetic, one-layer Transformers can solve $(a+b)\bmod p$ via distinct trigonometric/geometric strategies (Zhong et al., 2023; Nanda et al., 2023).
- **The Question**: When during training does that internal choice become stable? Does it lock in at the same time as test accuracy, or on a different clock?
- **Preview of Findings & Contributions** (stated plainly, without overclaiming):
  1. Separation between identical input–output behavior and internal algorithm across 201 controlled branches.
  2. A sharp early-to-late stabilization transition (`step 50` $\to$ `150` $\to$ `500` $\to$ `5000`), occurring largely before 100% accuracy, alongside late unperturbed drift (`step 5000`–`15000`).
  3. An honest null result for linear prediction from early checkpoints ($N=10$ parents), paired with a late-stage attention-entropy signal.
  4. Evidence that optimizer state (Adam's first and second moments) acts as an inertial buffer that absorbs small weight perturbations.
- **Figure 1 (Conceptual Diagram, TikZ)**: *Fork-and-Continue Experimental Protocol* — showing a parent trajectory, checkpoints at steps `50, 150, 500, 5000`, controlled weight perturbation $\theta' = \theta + \delta$, identical future batches, and the three final comparisons (accuracy/loss, input–output agreement, and internal algorithm distance).

### 2. Related Work (~0.75 page)
- **Mechanisms in Modular Arithmetic**: Nanda et al. (2023) reverse-engineered Fourier circuits and three stages of grokking; Zhong et al. (2023) showed multiple distinct algorithms ("Clock" and "Pizza") emerge in the same architecture. *We build directly on their task and diagnostics, shifting focus from static end-state mechanisms to how stable those mechanisms are during training.*
- **Trajectory Sensitivity & Training History**: Altıntaş et al. (2025) studied weight-space divergence and loss barriers from early training perturbations; Krauss et al. (2026) showed trained weights retain traces of initialization and task order; Liu et al. (2026) showed tiny perturbations to weights or Adam state can alter LLM next-token predictions while leaving loss smooth. *Unlike prior work that measures weight divergence, history decoding, or output-prediction changes, our setting holds input–output predictions 100% fixed and measures whether the underlying computational algorithm changes.*

### 3. Experimental Design (~1.25 pages)
- **Task & Model**: Modular addition $(a+b)\bmod 59$ with a frozen 80/20 split (`split_seed=0`) and the exact 1-layer ReLU Transformer (`d_model=128`, `n_heads=4`, `attn_coeff=0.70`, `AdamW`, `weight_decay=2.0`, `20,000` steps) from Zhong et al. (2023).
- **Parent Runs & Phase Checkpoints**: 10 independent parent seeds (5 pilot, 5 confirmatory), plus 3 runs at `attn_coeff=0.75`. Checkpoints at `step 50` (pre-generalization), `step 150` (emerging accuracy), `step 500` (just after 100% accuracy), and `step 5000` (late training).
- **Controlled Forking**: Exact restoration of weights, Adam moments, LR schedule, and RNG state; isolated Gaussian weight perturbations scaled to $\alpha \in \{0.05, 0.10, 0.20\}$; identical future training batches. Deterministic resume verified via unperturbed `alpha=0` controls (`atol=1e-7`).
- **Measuring Behaviour vs. Mechanism**:
  - Performance agreement ($\Delta L_{\text{val}}$, `val_acc`) and functional agreement ($S_{\text{func}}$, fraction of identical predictions across all $59^2$ inputs).
  - Mechanistic fingerprint: `distance_irrelevance`, `gradient_symmetricity`, `circularity`, and embedding Fourier ratios, yielding continuous distance $D_{\text{alg}}$ and coarse class (`pizza`, `clock`, `mixed`), plus causal PCA ablation to verify circuit necessity.
- **Statistical Protocol**: Pilot (3 parents, 81 branches) vs. pre-specified confirmatory cohort (5 fresh parents, 120 branches), reported with 95% cluster-bootstrap confidence intervals grouped by parent.

### 4. Results (~2.5 pages)
- **4.1 Unperturbed Training: Generalization Early, Drift Late**
  - **Figure 2 (`final_fig1_all10_parents.png`)**: Validation accuracy hits 100% by step 400–500 for all 10 parents, yet several seeds (`22, 101, 104, 105`) drift in `gradient_symmetricity` and `distance_irrelevance` between steps 5,000 and 15,000.
- **4.2 Identical Outputs, Different Algorithms, and When Stability Locks In**
  - **Table 1**: Combined 201-branch summary (`combined_201_summary.csv`) with 95% cluster-bootstrap CIs across `step = 50, 150, 500, 5000` and $\alpha \in \{0.05, 0.10, 0.20\}$.
  - **Figure 3 (`final_fig2_temporal_stability_201.png`)**: Monotonic drop in $D_{\text{alg}}$ (`4.6×–7.8×`) from `step 50` to `step 5000`.
  - **Figure 4 (`final_fig3_separation_201.png`)**: All 201/201 branches sit at $S_{\text{func}} = 1.0$, while early perturbations disperse widely in mechanism space (`26.3%` coarse class flips at `step 50, alpha=0.20`).
- **4.3 Verifying Mechanism Necessity & Predicting Late Drift**
  - **Figure 5 (`final_fig5_causal_and_entropy.png`)**: Left panel shows ablating the top-8 embedding PCs collapses accuracy (`0.88–0.98` drop) on both parents and diverged branches. Right panel shows summary fingerprints at `step 50..5000` fail linear leave-one-parent-out prediction ($R^2 \le 0.003$, an honest negative result for H4), whereas `step 5000` attention entropy correlates with final `gradient_symmetricity` ($r = +0.669, p = 0.034$).
- **4.4 Why Small Perturbations Are Absorbed: Optimizer-State Inertia & Higher `attn_coeff`**
  - **Figure 6 (`final_fig4_adam_reset.png`)**: Resetting Adam's $(m_t, v_t)$ moments amplifies $\alpha=0.05$ divergence `8×–25×` and—on `parent_003_seed33` at `step=500`—causes $D_{\text{alg}} = 0.2744$ with zero weight noise.
  - Brief summary of `attn_coeff=0.75` (`seed203`: pure Pizza at `step=150` $\to$ pure Clock at `step=20,000`, plus 24-branch sweep).

### 5. Limitations & Conclusion (~0.5 page)
- Honest scope limits: single task ($p=59$ modular addition), 1-layer Transformer, $N=10$ parents for H4, and larger relative weight perturbations ($\alpha = 0.05\text{–}0.20$) needed when Adam state is preserved.
- Concise closing takeaway: functional equivalence hides algorithmic multiplicity, and algorithmic stability follows its own schedule—locking in before full generalization against weight noise, yet remaining sensitive to optimizer state and late weight-decay drift.
