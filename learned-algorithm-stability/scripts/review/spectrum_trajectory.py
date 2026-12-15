#!/usr/bin/env python3
"""Record W_E Fourier spectrum every 50 steps for control and perturbed branch of one swap case."""
import sys, numpy as np, torch
sys.path.insert(0, "scripts")
from algostab.data import create_fixed_splits
from algostab.forking.state_restore import restore_training_state
from algostab.forking.perturbations import apply_weight_perturbation
from algostab.analysis.fourier_analysis import embedding_power_spectrum
from algostab.training.optimizer import cross_entropy_high_precision
from algostab.utils.reproducibility import resolve_device
pid, step, d, K = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
dev = resolve_device("auto"); split = create_fixed_splits(modulus=59, train_fraction=0.8, split_seed=0)
x, y = split.x_train.to(dev), split.y_train.to(dev); out = {}
for name, alpha in [("ctrl", 0.0), ("branch", 0.05)]:
    R = restore_training_state(f"outputs/scale40/checkpoints/{pid}/step_{step:06d}.pt", device=dev)
    m, opt, sch = R["model"], R["optimizer"], R["scheduler"]
    if alpha: apply_weight_perturbation(m, alpha=alpha, perturbation_seed=1000 + d, mode="tensor_wise")
    S = [embedding_power_spectrum(m, 59)]
    for t in range(1, K + 1):
        loss = cross_entropy_high_precision(m(x)[:, -1, :], y); opt.zero_grad(); loss.backward(); opt.step(); sch.step()
        if t % 50 == 0: S.append(embedding_power_spectrum(m, 59))
    out[name] = np.array(S)
np.savez(f"outputs/scale40/review_spectrum_{pid}_s{step}_d{d}.npz", **out, step=step, every=50)
print({k: np.argsort(v[-1])[::-1][:6] + 1 for k, v in out.items()})
