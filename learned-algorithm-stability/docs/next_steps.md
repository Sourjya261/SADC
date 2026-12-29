# Post–Two-Layer Roadmap (Main-Track Strengthening)

Recorded on branch `exp/strengthen-mechanisms` while the 2-layer ReLU Transformer sweep (`seeds 701–708`, `K=2,500`) finishes.

## Priority Order

1. **2-layer causal frequency ablations**
   - Run single-frequency `W_E` ablations on 3–5 clean 2-layer swaps (e.g., `seed706`, `seed708`, and any additional persistent `J < 1` swaps from the completed 8-parent sweep) to verify causal double dissociation at depth 2, not just `subspace_dist`.

2. **Layer-wise $v_t$ transplant + $v_t$ Fourier spectrum analysis**
   - At step 150 (`alpha=0`), transplant donor $v_t$ separately into `embed`-only, `attn`-only, and `mlp`-only parameter groups to localize where trajectory-specific circuit history lives.
   - Inspect the Fourier spectrum of `v_t` for `embed.W_E` at step 150 and compare it against the winning vs. losing frequencies.

3. **Expand $v_t$ vs. $m_t$ isolation to `N = 10–12` parents**
   - Extend `transplant_v` vs. `transplant_m` at step 150 beyond the 5 confirmatory parents (`seeds 101–105`) to address the `N = 5` sample-size critique on one of the paper's most original findings.

4. **Second non-addition algorithmic task**
   - Add one non-addition task with competing internal solutions (e.g., modular multiplication $(a \cdot b) \bmod p$ or sparse parity / group composition) to test whether the fitting-indexed early circuit-selection window generalizes beyond $(a + b) \bmod p$.

5. **Paper & Figure Integration**
   - Merge all 2-layer worker CSVs, generate publication-quality figures matching `story_figures.py`, update `paper/main.tex` and `paper/main.pdf`, verify zero errors/overfulls, and push to `origin/exp/strengthen-mechanisms`.
