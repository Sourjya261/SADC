import json
from pathlib import Path

import pytest
import torch

from algostab.analysis import classify_algorithm, compute_algorithm_fingerprint, compute_logit_fve
from algostab.models import build_model


PIZZA_SAVE = Path(__file__).resolve().parents[2] / "pizza" / "code" / "save"


@pytest.mark.skipif(not PIZZA_SAVE.exists(), reason="Reference pizza/code/save not present")
def test_reference_clock_and_pizza_classification():
    for runid, expected_label in [("p99zdpze5l", "pizza"), ("l8k1hzciux", "clock")]:
        with (PIZZA_SAVE / f"config_{runid}.json").open() as f:
            cfg = json.load(f)
        C = int(cfg["C"])
        model = build_model(cfg, d_vocab=C, n_ctx=2)
        sd = torch.load(PIZZA_SAVE / f"model_{runid}.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(sd)
        fp = compute_algorithm_fingerprint(model, modulus=C)
        assert classify_algorithm(fp) == expected_label
        fve = compute_logit_fve(model, modulus=C, circle_idx=0)
        if expected_label == "pizza":
            assert fve["fve_pizza"] > fve["fve_clock"]
        else:
            assert fve["fve_clock"] > fve["fve_pizza"]
