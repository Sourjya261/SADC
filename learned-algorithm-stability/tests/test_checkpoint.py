import torch

from algostab.models import build_model
from algostab.training import build_optimizer_and_scheduler, load_checkpoint, save_checkpoint


def test_checkpoint_roundtrip(tmp_path):
    cfg = {"n_layers": 1, "n_heads": 2, "d_model": 16, "act_fn": "ReLU", "attn_coeff": 0.5, "lr": 1e-3, "weight_decay": 1.0}
    model = build_model(cfg, d_vocab=7, n_ctx=2)
    opt, sched = build_optimizer_and_scheduler(model, cfg)
    x = torch.tensor([[1, 2]], dtype=torch.long)
    loss = model(x)[:, -1, :].sum()
    loss.backward()
    opt.step()
    sched.step()

    ckpt_path = tmp_path / "ckpt.pt"
    info = save_checkpoint(
        path=ckpt_path,
        model=model,
        optimizer=opt,
        scheduler=sched,
        global_step=1,
        config=cfg,
        dataset_meta={"vocab": 7, "n_ctx": 2, "dataset_hash": "abc"},
        metrics={"train_loss": float(loss.item())},
    )
    loaded = load_checkpoint(ckpt_path)
    assert loaded["global_step"] == 1
    assert loaded["model_hash"] == info["model_hash"]
    assert loaded["optimizer_hash"] == info["optimizer_hash"]
    assert loaded["dataset_meta"]["dataset_hash"] == "abc"
