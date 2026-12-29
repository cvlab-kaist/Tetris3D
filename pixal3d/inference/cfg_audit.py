"""Opt-in observation of actual inference CFG calls; no training changes."""
from __future__ import annotations

import numpy as np
import torch


def _features(value):
    return value.feats if hasattr(value, "feats") else value


def condition_summary(condition: dict, *, family: str) -> dict:
    """Check unconditional payloads without confusing null masks with dropout."""
    result = {}
    for key, value in condition.items():
        value = _features(value)
        if not isinstance(value, torch.Tensor):
            continue
        result[key] = {"shape": list(value.shape), "dtype": str(value.dtype),
                       "nonzero": int(torch.count_nonzero(value)),
                       "finite": bool(torch.isfinite(value).all())}
        if "valid_weight" in key:
            result[key].update(min=float(value.min()), max=float(value.max()))
    negative = result["global"]["nonzero"] == 0 and result["proj"]["nonzero"] == 0
    if not all(row["finite"] for row in result.values()):
        raise ValueError("nonfinite model CFG condition")
    if negative:
        for key, row in result.items():
            if "valid_weight" in key and (row["min"] != 1 or row["max"] != 1):
                raise ValueError(f"CFG negative injects occlusion-null: {key}")
        if family == "ss":
            absent = ("depth_valid_mask", "ray_valid_mask", "preoccupied_mask",
                      "occupied_embedding_valid_mask", "preoccupied_surface_normal",
                      "occupied_normal_valid_mask", "floor_surface_mask",
                      "surface_offset_cells", "ray_direction_local",
                      "physical_attribute_valid_mask", "physical_relation_cfg_mask",
                      "context_surface_cfg_keep")
        else:
            absent = ("surface_field", "surface_component_valid_mask", "interaction_type_ids")
        for key in absent:
            if key in result and result[key]["nonzero"]:
                raise ValueError(f"CFG negative retains an active condition: {key}")
        for key, row in result.items():
            if "token_mask" in key and row["nonzero"]:
                raise ValueError(f"CFG negative retains amodal roles: {key}")
        carrier = condition.get("surface_field")
        for key in ("_amodal_visible_token_mask", "_amodal_invisible_token_mask"):
            roles = getattr(carrier, key, None)
            if roles is not None and bool(roles.any()):
                raise ValueError(f"SLAT CFG negative retains roles: {key}")
    return {"branch": "negative" if negative else "positive", "tensors": result}


def expected_cfg_calls(profile: dict) -> list[tuple[float, str]]:
    """Mirror the actual Euler timestep transform and inclusive interval."""
    times = np.linspace(1, 0, int(profile["steps"]) + 1)[:-1]
    scale = float(profile["rescale_t"])
    times = scale * times / (1 + (scale - 1) * times)
    lower, upper = profile["guidance_interval"]
    result = []
    for time in times:
        strength = profile["guidance_strength"] if lower <= time <= upper else 1
        if strength != 0:
            result.append((float(time) * 1000, "positive"))
        if strength != 1:
            result.append((float(time) * 1000, "negative"))
    return result


class InferenceCfgAudit:
    """Observe input conditions and finite predictions at the real model call."""

    def __init__(self, model, *, family: str, profile: dict):
        self.model, self.family, self.profile = model, family, dict(profile)
        self.calls = []
        self.conditions = {}
        self._identities = {}

    def _before(self, module, args):
        _, time, condition = args[:3]
        identity = id(condition)
        if identity not in self._identities:
            summary = condition_summary(condition, family=self.family)
            self._identities[identity] = summary["branch"]
            self.conditions[summary["branch"]] = summary
        self.calls.append({"timestep": float(time[0]),
                           "branch": self._identities[identity]})

    def _after(self, module, args, output):
        value = _features(output).detach().float()
        finite = bool(torch.isfinite(value).all())
        self.calls[-1].update(prediction_finite=finite,
                              prediction_rms=float(value.square().mean().sqrt()))
        if not finite:
            raise ValueError("nonfinite CFG denoiser prediction")

    def __enter__(self):
        self._pre = self.model.register_forward_pre_hook(self._before)
        self._post = self.model.register_forward_hook(self._after)
        return self

    def __exit__(self, exc_type, exc, tb):
        self._pre.remove()
        self._post.remove()
        if exc_type is None:
            expected = expected_cfg_calls(self.profile)
            actual = [(row["timestep"], row["branch"]) for row in self.calls]
            if len(actual) != len(expected) or any(
                abs(a[0] - e[0]) > 1e-3 or a[1] != e[1] for a, e in zip(actual, expected)
            ):
                raise ValueError(f"actual CFG calls differ from sampler profile: {actual}")

    def report(self) -> dict:
        return {"family": self.family, "sampler": self.profile,
                "negative_policy": "all-condition absent; image valid weights ONE",
                "formula": "v_neg + guidance_strength * (v_pos - v_neg)",
                "rescale_domain": "predicted x0, not velocity; official sampler unchanged",
                "conditions": self.conditions, "calls": self.calls,
                "positive_calls": sum(row["branch"] == "positive" for row in self.calls),
                "negative_calls": sum(row["branch"] == "negative" for row in self.calls)}
