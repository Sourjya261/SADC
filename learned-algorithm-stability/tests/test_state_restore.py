import torch

from algostab.data import create_fixed_splits
from algostab.forking import run_fork_branch
from algostab.training import load_checkpoint, train_parent


def test_unperturbed_fork_matches_parent_continuation(tmp_path):
    split = create_fixed_splits(modulus=11, train_fraction=0.8, split_seed=0)
    cfg = {
        "n_layers": 1,
        "n_heads": 2,
        "d_model": 16,
        "act_fn": "ReLU",
        "attn_coeff": 0.7,
        "lr": 1e-3,
        "weight_decay": 1.0,
        "epoch": 20,
        "accelerator": "cpu",
    }
    parent_dir = tmp_path / "parent"
    train_parent(
        config=cfg,
        split=split,
        seed=7,
        run_id="p0",
        checkpoint_dir=parent_dir / "ckpts",
        log_dir=parent_dir / "logs",
        checkpoint_steps=[10, 20],
        eval_interval=10,
    )

    branch_dir = tmp_path / "branch"
    manifest = run_fork_branch(
        parent_id="p0",
        branch_id="p0_ctrl",
        checkpoint_path=parent_dir / "ckpts" / "step_000010.pt",
        split=split,
        alpha=0.0,
        perturbation_seed=999,
        continuation_steps=10,
        output_dir=branch_dir,
        accelerator="cpu",
        eval_interval=10,
    )

    parent_final = load_checkpoint(parent_dir / "ckpts" / "step_000020.pt")
    branch_final = load_checkpoint(manifest["final_checkpoint_path"])

    assert parent_final["model_hash"] == branch_final["model_hash"]
    for k in parent_final["model_state_dict"]:
        assert torch.allclose(
            parent_final["model_state_dict"][k],
            branch_final["model_state_dict"][k],
            atol=1e-7,
        )
