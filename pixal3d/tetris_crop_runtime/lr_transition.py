"""Explicit LR-only continuation; preserve the run's original configuration."""

from copy import deepcopy
import math
from pathlib import Path

from ..icon3d_runtime.config import atomic_json, scientific_identity


def publish_lr_transition(saved: dict, current: dict, options: dict) -> None:
    """Accept only declared LR fields changing; retain every other identity check.

    This runs under the launcher's existing writer lock. The canonical config
    stays unchanged so an already-running keeper can still retry its old LR.
    Each new attempt records its actual LR and the explicit transition. Native
    load applies that LR only after restoring Adam/EMA/step/sampler state via
    the existing SSNativeFinetuneMixin; no weights or receipts are rewritten.
    """
    transition = current["_tetris_resume_lr_transition_v1"]
    if not isinstance(transition, dict) or set(transition) != {"from_lr", "to_lr"}:
        raise ValueError("resume_lr_transition requires from_lr and to_lr")
    previous, requested = transition["from_lr"], transition["to_lr"]
    if any(isinstance(rate, bool) or not isinstance(rate, (int, float))
           or not math.isfinite(rate) or rate <= 0 for rate in (previous, requested)):
        raise ValueError("resume_lr_transition rates must be finite and positive")

    old_identity = scientific_identity(saved)
    new_identity = scientific_identity(current)
    old_args = old_identity["trainer"]["args"]
    new_args = new_identity["trainer"]["args"]
    if new_args.get("lr_scheduler") is not None:
        raise ValueError("LR-only continuation expects the existing fixed-LR trainer")
    if (old_args["optimizer"]["args"]["lr"] not in (previous, requested)
            or old_args.get("icon3d_finetune_lr") != old_args["optimizer"]["args"]["lr"]):
        raise ValueError("canonical LR does not match the declared transition")
    if (new_args["optimizer"]["args"]["lr"] != requested
            or new_args.get("icon3d_finetune_lr") != requested):
        raise ValueError("optimizer and post-load LR must match to_lr")

    comparable = deepcopy(new_identity)
    args = comparable["trainer"]["args"]
    args["optimizer"]["args"]["lr"] = old_args["optimizer"]["args"]["lr"]
    args["icon3d_finetune_lr"] = old_args["icon3d_finetune_lr"]
    if comparable != old_identity:
        raise ValueError("existing run has non-LR model/learning changes")

    actual = Path(options["attempt_dir"]) / "config_resolved.json"
    atomic_json(actual, current)
    print(f"[TETRIS-LR-TRANSITION] approved from_lr={previous} to_lr={requested}; "
          "native state retained; canonical config unchanged", flush=True)
    print(f"[ICON3D] actual resolved config: {actual}", flush=True)
