"""Select a committed native family or the explicit first-run warm-start."""

from pathlib import Path

from . import checkpoints
from .config import atomic_json, read_json


def _additional_steps_plan(settings, run_root):
    """Read the once-only continuation budget; the caller owns the run lock."""
    if "additional_steps" not in settings:
        return None, None
    steps = settings["additional_steps"]
    if isinstance(steps, bool) or not isinstance(steps, int) or steps <= 0:
        raise ValueError("additional_steps must be a positive integer")
    if settings["mode"] not in {"ss-resume"}:
        raise ValueError("additional_steps requires a native-resume source")
    path = run_root / "additional-steps-plan.json"
    if not path.exists():
        return path, None
    plan = read_json(path)
    if (
        plan.get("schema_version") != "icon3d-additional-steps-v1"
        or not isinstance(plan.get("source_run"), str)
        or not Path(plan["source_run"]).is_absolute()
        or any(type(plan.get(key)) is not int for key in (
            "source_step", "additional_steps", "max_steps"
        ))
        or plan["source_step"] < 0
        or plan["additional_steps"] <= 0
        or plan["max_steps"] != plan["source_step"] + plan["additional_steps"]
    ):
        raise ValueError(f"invalid saved continuation budget: {path}")
    if plan["additional_steps"] != steps:
        print(
            "[ICON3D-RESUME-PLAN] keeping this run's already fixed target "
            f"{plan['max_steps']}; requested additional_steps={steps} "
            "does not extend it on retry", flush=True,
        )
    return path, plan


def select_initialization(settings, config, run_root):
    """Own-run native state wins; a fresh SS comparison loads only parent RAW."""
    run_root = Path(run_root)
    trainer = config["trainer"]["args"]
    plan_path, plan = _additional_steps_plan(settings, run_root)
    selected = checkpoints.latest(run_root, trainer["ema_rate"])
    if selected is None and checkpoints.candidates(run_root):
        raise RuntimeError(
            "existing run has checkpoints but no usable complete family; "
            "not resetting to warm-start"
        )
    source_root = run_root
    if selected is None and settings["mode"] in {"ss-resume"}:
        source_root = Path(plan["source_run"] if plan else settings["source_run"]).resolve(strict=True)
        source_step = plan["source_step"] if plan else settings.get("source_step", "latest")
        selected = checkpoints.latest(
            source_root, trainer["ema_rate"],
            require_marker=not settings.get("legacy_checkpoint_without_marker", False),
            explicit_step=None if source_step == "latest" else int(source_step),
        )
        if selected is None:
            raise RuntimeError("external native family is unavailable; no warm-start fallback")
    if plan_path is not None:
        if plan is None:
            plan = {
                "schema_version": "icon3d-additional-steps-v1",
                "source_run": str(source_root.resolve()),
                "source_step": selected["step"],
                "additional_steps": settings["additional_steps"],
                "max_steps": selected["step"] + settings["additional_steps"],
            }
            atomic_json(plan_path, plan)
        trainer["max_steps"] = plan["max_steps"]
        config.setdefault("_icon3d_remote", {})["additional_steps_plan"] = dict(plan)
        print(
            f"[ICON3D-RESUME-PLAN] initial_step={plan['source_step']} "
            f"additional_steps={plan['additional_steps']} fixed_max_steps={plan['max_steps']} "
            f"current_resume_step={selected['step']}", flush=True,
        )
    if "ss_finetune" in settings:
        trainer["finetune_ckpt"] = None
        trainer["icon3d_finetune_resume_origin"] = (
            "own" if source_root.resolve() == run_root.resolve() else "external"
        )
    return selected, source_root
