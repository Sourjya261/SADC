# Same Answers, Different Circuits (SADC)

**When Training Noise Decides Which Fourier Circuit a Transformer Learns**

**Author:** Sourjya Mukherjee ([sourjyamukherjee261@gmail.com](mailto:sourjyamukherjee261@gmail.com))  
**Paper:** [`paper/main.pdf`](paper/main.pdf) ([LaTeX source](paper/main.tex))  
**Repository:** https://github.com/Sourjya261/SADC

---

## Overview

Two neural networks trained on the same task can achieve 100% validation accuracy and identical input–output predictions ($S_{\mathrm{func}} = 1.0$) while implementing different internal circuits. Using modular addition $(a + b) \bmod p$ ($p \in \{53, 59\}$) in one-layer ReLU Transformers (`d_model=128`, 4 heads, `attn_coeff=0.70`), this repository studies **when** a learned Fourier circuit commits, **what** perturbations can redirect it, and **how** optimizer state mediates stability.

### Key Findings

1. **Narrow, pre-generalization selection window (steps 25–100):** Across 40 independent parents ($p=59$, $\alpha = 0.05$ equal-per-tensor weight noise, $K = 2{,}000$), every branch reaches 100% validation accuracy and $S_{\mathrm{func}} = 1.0$, yet large embedding-subspace jumps (`subspace_dist > 0.10`) drop from **28.7% (23/80)** at step 25 to **15.0%** at step 50, **7.5%** at step 75, and **3.8% (3/80)** at step 100—closing before generalization (steps 400–500).
2. **Persistent, causally double-dissociated circuit swaps:** Extending 44 switching/high-divergence pairs (88 branches) to $K = 5{,}000$ updates confirms **75.0% (33/44)** of subspace jumps and **51.9% (28/54)** of frequency-set flips persist past weight-decay cleanup. Single-frequency $W_E$ ablations across 16 persistent cases establish a clean causal double dissociation in all **6 distinct frequency swaps**.
3. **Early frequency competition & runner-up promotion:** The final frequency set is already over-represented at initialization (`0.37` top-$|K|$ overlap vs. `0.10` by chance), and perturbed branches mostly promote runner-up frequencies already strong at the fork point.
4. **Realistic noise (minibatch order) & cross-modulus generality:** Under minibatch training (`batch = 512`, 12 parents, 108 branches), reshuffling only future batch order (with zero weight noise) redirects the circuit in **8/12** parents at step 25 and **5/12** at steps 50 and 100. The early window also replicates at $p = 53$ (12 parents, 72 branches).
5. **Adam second-moment history ($v_t$) carries trajectory information:** In a 280-branch $2 \times 2$ factorial and a 50-branch matched optimizer-state control (steps 150 and 500, $\alpha = 0$), transplanting another run's $(m_t, v_t)$ redirects the circuit more than resetting moments at a normal update size, whereas zeroing momentum $m_t$ alone has no effect.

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
