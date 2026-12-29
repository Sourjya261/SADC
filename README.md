# Same Answers, Different Circuits (SADC)

**When Training Noise Decides Which Fourier Circuit a Transformer Learns**

**Author:** Sourjya Mukherjee ([sourjyamukherjee261@gmail.com](mailto:sourjyamukherjee261@gmail.com))  
**JMLR Submission PDF:** [`paper/jmlr/main_jmlr.pdf`](paper/jmlr/main_jmlr.pdf) ([LaTeX source](paper/jmlr/main_jmlr.tex), using official `jmlr2e.sty`)  
**Preprint PDF:** [`paper/main.pdf`](paper/main.pdf) ([LaTeX source](paper/main.tex))  
**Repository:** https://github.com/Sourjya261/SADC

---

## Overview

Two neural networks trained on the same task can achieve 100% validation accuracy and identical input–output predictions ($S_{\mathrm{func}} = 1.0$) while implementing different internal circuits. Across modular addition $(a + b) \bmod p$ ($p \in \{53, 59\}$, 1- and 2-layer ReLU Transformers) and a composite modulus ($m=58$ via $\mathbb{Z}_{59}^*$ multiplication), this repository studies **when** a learned Fourier circuit commits, **what** perturbations can redirect it, and **how** Adam's second-moment state ($v_t$) behaves under mismatch and scrambling.

### Key Findings

1. **Narrow early selection window (`scale40` & `dense_window`):** Across 40 independent parents ($p=59$, single-step $\alpha = 0.05$ equal-per-tensor weight noise, $K = 2{,}000$), representation shifts (`subspace_dist > 0.10`) drop from **28.7% (23/80)** at step 25 to **15.0%** at step 50, **7.5%** at step 75, and **3.8% (3/80)** at step 100. A dense 10-parent sweep ($t \in \{10,\dots,150\}$, $K = 5{,}000$, 200 branches) shows a **plateau over steps 10–25 (25–30%)** followed by a sharp drop, with **0/60** shifts at fork points where training accuracy had reached 65% (cohort-specific observation for single-step $\alpha=0.05$ weight noise).
2. **Persistent, causally verified circuit swaps:** Extending 44 switching/high-divergence pairs (88 branches) to $K = 5{,}000$ confirms **75.0% (33/44)** of subspace jumps and **28/54** `J<1` flips persist (plus 12 newly `J<1` at $K=5{,}000$, yielding 40 total `J<1` cases). Of the 39 jumps at $K=5{,}000$, **33/39 (84.6%)** change the key-frequency set (`J<1`), **30/39 (76.9%)** have at least one non-shared frequency with a `>1%` accuracy drop (`0%` cross-effect), and **7/39 (17.9%)** show double dissociation (**6 distinct clean swaps**). Across all 132 ablations, branch-only drops occur in **23/28** and control-only drops in **19/24** with `0.0%` cross-effect.
3. **Early frequency competition & step-0 steering:** Final key frequencies are over-represented at initialization (`0.37` top-$|K|$ overlap vs. `0.13` chance over all 40 parents, mean $|K|=3.65$), and unboosted $\alpha=0.05$ forks promote runner-ups (`60%` in top 8). Norm-preserving step-0 boosts ($\gamma=2.0$) steer both top-ranked (**12/12**) and bottom-ranked (**12/12**, 8/12 at `100%` val acc) frequencies into the final circuit, showing a $2\times$ boost overrides the ranking regardless of runner-up status.
4. **Realistic noise (minibatch order) & step-0 baseline:** Under minibatch training (`batch = 512`, 12 parents), reshuffling only future batch order yields a monotonic calibration curve: **10/12 (step 0 baseline) → 8/12 (step 25) → 5/12 (step 50) → 5/12 (step 100)**—remaining effective after single weight kicks largely stop working.
5. **Generality across modulus and depth:** Replicates at $p=53$ (12 parents, 72 branches), in a **2-layer ReLU Transformer** (8 parents, 80 branches, $K=2{,}500$; **81.2%** jumps at step 10 → **12.5%** at step 100, with 2 complete and 1 partial causal ablation), and at a **composite modulus ($m=58$ via $\mathbb{Z}_{59}^*$ multiplication)** (6 parents, 60 branches, `S_func = 1.0`; **83.3%** jumps at step 15 → **0%** at steps 100–150, with **3/3 complete discrete-log causal double dissociations**).
6. **Adam $v_t$ misalignment disrupts circuit formation (without donor-identity transfer):** Across **$N=10$ parents** at step 150 ($\alpha=0$, $K=5{,}000$), transplanting donor $v_t$ alone exceeds transplanting $m_t$ alone in **10/10 pairs** (mean `0.123` vs. `0.003`; median ratio **164×**; exact Wilcoxon **$p = 1.95 \times 10^{-3}$**) at a smaller first update. However, adding a `scrambled_v` control (per-parameter randomly permuted own `exp_avg_sq`) gives statistically indistinguishable disruption at both **step 150** (mean `0.108`, paired `4/10`, $p=0.77$; `sd_to_donor` `0.785` vs. ctrl `0.779`) and **step 25** (mean `0.158` vs. `0.238`, paired `4/10`, $p=0.92$; `transplant_m` also disrupts at step 25: `6/10` jumps, mean `0.162`). Directly boosting the folded $2k \bmod p$ harmonic in `W_E`'s $v_t$ at step 25 ($\gamma=3.0$, weights untouched, $N=10$) steers **0/10** targets into the final circuit.

---

## Key Figures

### 1. One Case of Functional Equivalence with Circuit Switching
![One case of functional equivalence with different surviving Fourier circuits](paper/figures/story_fig1_one_case.png)

### 2. Early Selection Window & Causal Double Dissociation
![Early window and causal frequency ablation](paper/figures/story_fig3_window_causal.png)

### 3. Initialization Competition & Runner-Up Promotion
![Initialization frequency overlap and runner-up promotion](paper/figures/story_fig4_competition.png)

### 4. Generality Across Minibatch Order & Second Modulus ($p=53$)
![Minibatch reshuffling and second-prime replication](paper/figures/story_fig5_generality.png)

### 5. Optimizer-State Dependence ($2\times 2$ Factorial & Matched Controls)
![Adam second-moment dependence](paper/figures/story_fig6_optimizer.png)

---

## Repository Structure

```text
.
├── README.md
├── .gitignore
├── paper/
│   ├── main.tex                    # Full 14-page manuscript
│   ├── main.pdf                    # Compiled PDF
│   ├── references.bib              # Verified BibTeX bibliography
│   ├── figures/                    # Main-text & appendix figures
│   └── literature/                 # Reference PDFs & extracted texts
└── learned-algorithm-stability/
    ├── pyproject.toml              # Python package definition (algostab)
    ├── configs/                    # YAML experiment configs (baseline, confirmatory, scale40, mod53, etc.)
    ├── src/algostab/               # Core library: data, models, training, forking, analysis
    ├── scripts/                    # Experiment & figure-generation scripts
    │   └── review/                 # Follow-up analyses, minibatch & matched-Adam scripts
    ├── tests/                      # Unit & integration tests (pytest)
    └── outputs/                    # Experiment CSVs & metrics (*.pt checkpoints excluded via .gitignore)
```

---

## Setup & `venv` Initialization

### Requirements
- **Python** `>= 3.9` (tested with Python 3.9 and 3.12 on macOS Apple Silicon MPS / CPU)
- **PyTorch** `>= 2.0`, `numpy`, `pandas`, `scipy`, `scikit-learn`, `pyyaml`, `tqdm`, `matplotlib`, `seaborn`
- **LaTeX** (optional, for recompiling `paper/main.pdf`): `latexmk` + `pdflatex` + `bibtex`

### Create and Activate Virtual Environment

```bash
cd learned-algorithm-stability
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e ".[dev]"
pip install scipy
```

### Verify Installation

```bash
pytest -q
```

*(Expected: `7 passed`)*

---

## Reproducing Experiments & Reports

Run all commands from `learned-algorithm-stability/` with the virtual environment active (or with `PYTHONPATH=src`).

### 1. Train 40 Parent Models ($p=59$) & Run Early-Window Fork Sweep

```bash
python3 scripts/train_parent.py --config configs/parent_training/scale40.yaml --output-dir outputs/scale40
./scripts/run_scale40_sweep.sh
```

- Outputs: `outputs/scale40/fork_timing.csv` (320 branches across steps `{25, 50, 75, 100}`, $K=2{,}000$).

### 2. Persistence Rerun ($K=5{,}000$) & Causal Frequency Ablation

```bash
./scripts/run_persist.sh
./scripts/run_ablate.sh
```

- Outputs: `outputs/scale40/persist_k5000.csv` (88 branches) and `outputs/scale40/ablation.csv` (16 persistent cases).

### 3. Dose–Response & Second-Prime ($p=53$) Generality

```bash
./scripts/run_next_experiments.sh
./scripts/review/run_unbiased_dose.sh
```

- Outputs: `outputs/scale40/dose_response_step25.csv`, `outputs/scale40/review_dose_unbiased.csv`, and `outputs/mod53/fork_timing_k5000.csv` (72 branches).

### 4. Minibatch Replication (`batch=512`) & Matched Adam Controls

```bash
./scripts/review/run_minibatch.sh
python3 scripts/review/adam_matched.py
```

- Outputs: `outputs/minibatch/minibatch_fork_timing.csv` (108 branches) and `outputs/stage2_factorial/` (`280` factorial branches + matched controls).

### 5. Follow-Up Analyses, Figures, and Paper Compilation

```bash
# Initialization competition, runner-up promotion, and learning-speed partial correlations
python3 scripts/review/init_ticket.py
python3 scripts/review/runner_up.py
python3 scripts/review/partial_corr.py

# Regenerate story figures
python3 scripts/review/story_figures.py

# Recompile paper PDF
cd ../paper && latexmk -pdf -interaction=nonstopmode main.tex
```

---

## Data & Reports Summary

| Artifact | Scope | Location |
| :--- | :--- | :--- |
| Final Paper (PDF & TeX) | 14 pages, full results & appendix | [`paper/main.pdf`](paper/main.pdf), [`paper/main.tex`](paper/main.tex) |
| 40-Parent Early Window | 320 branches ($p=59$, $K=2{,}000$) | [`outputs/scale40/fork_timing.csv`](learned-algorithm-stability/outputs/scale40/fork_timing.csv) |
| Cleanup Persistence | 88 branches ($K=5{,}000$) | [`outputs/scale40/persist_k5000.csv`](learned-algorithm-stability/outputs/scale40/persist_k5000.csv) |
| Causal Frequency Ablation | 16 persistent cases (56 ablations) | [`outputs/scale40/ablation.csv`](learned-algorithm-stability/outputs/scale40/ablation.csv) |
| Step-25 Dose–Response | Selected (60) + Unbiased (60) | [`dose_response_step25.csv`](learned-algorithm-stability/outputs/scale40/dose_response_step25.csv), [`review_dose_unbiased.csv`](learned-algorithm-stability/outputs/scale40/review_dose_unbiased.csv) |
| $2\times 2$ Adam Factorial | 280 branches ($N=5$, $K=5{,}000$) | [`outputs/stage2_factorial/`](learned-algorithm-stability/outputs/stage2_factorial/) |
| Minibatch + Batch Reshuffle | 108 branches ($N=12$, `batch=512`) | [`outputs/minibatch/minibatch_fork_timing.csv`](learned-algorithm-stability/outputs/minibatch/minibatch_fork_timing.csv) |
| Second-Prime ($p=53$) | 72 branches ($N=12$, $K=5{,}000$) | [`outputs/mod53/fork_timing_k5000.csv`](learned-algorithm-stability/outputs/mod53/fork_timing_k5000.csv) |
