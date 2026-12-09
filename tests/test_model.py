#!/usr/bin/env python3
"""Model check for the released configuration.

Builds GateMIX-Prior from `configs/m4.yaml`, verifies that the config matches
`MODELS["M4"]` in src/train_stage5.py, and runs a forward pass on random tensors.

No dataset, checkpoint or GPU required (CPU is enough).
"""
from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "src"))

import torch  # noqa: E402
import yaml  # noqa: E402

from src.models.gate_mix import GateMIX  # noqa: E402

FAILED = 0


def check(name: str, ok: bool, detail: str = "") -> None:
    global FAILED
    print(f"  {'PASS' if ok else 'FAIL'}  {name}" + ("" if ok else f"  {detail}"))
    FAILED += 0 if ok else 1


def main() -> int:
    cfg = yaml.safe_load((REPO / "configs" / "m4.yaml").read_text(encoding="utf-8"))
    model_cfg = cfg["model"]
    train_cfg = cfg["training"]

    check("config names the released variant",
          model_cfg["name"] == "M4" and model_cfg["variant"] == "Prior")
    check("config uses 8 priors", model_cfg["n_priors"] == 8)
    check("config disables the gate", model_cfg["use_gate"] is False)

    model = GateMIX(
        dim=model_cfg["dim"], hidden=model_cfg["hidden"],
        local_dim=model_cfg["local_dim"], local_mode=model_cfg["local_mode"],
        n_priors=model_cfg["n_priors"], use_prior=model_cfg["use_prior"],
        use_gate=model_cfg["use_gate"], dropout=0.0,
    ).eval()

    check("head input is 1040", model.head_input_dim == model_cfg["head"],
          f"got {model.head_input_dim}")

    import train_stage5

    code = train_stage5.MODELS["M4"]
    check("config matches MODELS['M4'] in train_stage5",
          code["local_dim"] == model_cfg["local_dim"]
          and code["n_priors"] == model_cfg["n_priors"]
          and code["use_gate"] == model_cfg["use_gate"]
          and code["use_prior"] == model_cfg["use_prior"])

    b, length = 4, 10
    dim = model_cfg["dim"]
    wt = torch.randn(b, length, dim)
    mut = torch.randn(b, length, dim)
    lens = torch.full((b,), length, dtype=torch.long)
    pos = torch.randint(0, length, (b,))
    prior = torch.randn(b, 8)
    mask = torch.ones(b, 8)

    with torch.no_grad():
        y = model(wt, mut, lens, pos, prior, mask)
    check("forward shape", tuple(y.shape) == (b,), str(tuple(y.shape)))
    check("forward finite", bool(torch.isfinite(y).all()))

    with torch.no_grad():
        y_masked = model(wt, mut, lens, pos, prior, torch.zeros_like(mask))
        y_other = model(wt, mut, lens, pos, prior * 5 - 2, torch.zeros_like(mask))
    check("masked priors do not leak",
          bool(torch.allclose(y_masked, y_other, atol=1e-6)))

    check("training config is complete",
          all(k in train_cfg for k in ("optimizer", "lr", "batch_size",
                                       "max_epochs", "seed", "target_scale")))

    print(f"\n{'OK' if FAILED == 0 else 'FAILED'}: {FAILED} failure(s)")
    return 1 if FAILED else 0


if __name__ == "__main__":
    raise SystemExit(main())
