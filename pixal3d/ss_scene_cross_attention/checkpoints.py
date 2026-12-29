"""Narrow native transition: old learning state + one new source parameter.

No source files are rewritten. Both preflight and live load use these pure
container transformations; shared tensor storage is only read, never edited.
"""

from copy import deepcopy

import torch


EMBEDDING = "scene_cross_attention.source_embedding"
DIGEST = "scene_cross_attention.contract_digest"
ADDED_KEYS = frozenset((EMBEDDING, DIGEST))


def extend_model_state(state: dict, model: torch.nn.Module) -> dict:
    """Only add the source tag/digest; all old buffers/weights remain exact."""
    expected = model.state_dict()
    if not isinstance(state, dict) or set(state) != set(expected) - ADDED_KEYS:
        raise ValueError("scene transition parent has unexpected/missing shared model keys")
    names = [name for name, p in model.named_parameters() if p.requires_grad]
    if names[-1:] != [EMBEDDING]:
        raise ValueError("scene embedding must be the only appended trainable parameter")
    if [name for name in state if name in names] != names[:-1]:
        raise ValueError("parent parameter order differs; cannot align Adam state")
    return {**state, **{name: expected[name].detach().cpu().clone() for name in ADDED_KEYS}}


def extend_optimizer_state(state: dict, model: torch.nn.Module) -> dict:
    """Append an uninitialized Adam entry, preserving every old state tensor."""
    if not isinstance(state, dict) or set(state) != {"state", "param_groups"}:
        raise ValueError("scene transition expects a native AdamW state dict")
    groups = state["param_groups"]
    if not isinstance(groups, list) or len(groups) != 1:
        raise ValueError("scene transition supports the reviewed single AdamW group only")
    params = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
    ids = groups[0]["params"]
    if params[-1][0] != EMBEDDING or len(ids) != len(params) - 1:
        raise ValueError("parent Adam parameter count differs")
    if any(type(i) is not int for i in ids) or len(set(ids)) != len(ids):
        raise ValueError("invalid parent Adam parameter IDs")
    if set(state["state"]) - set(ids):
        raise ValueError("orphan parent Adam state")
    for index, (_, parameter) in zip(ids, params[:-1]):
        entry = state["state"].get(index)
        if entry is None:
            continue
        if not {"step", "exp_avg", "exp_avg_sq"}.issubset(entry):
            raise ValueError("incomplete parent Adam state")
        for name in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
            if name in entry and (not isinstance(entry[name], torch.Tensor) or entry[name].shape != parameter.shape):
                raise ValueError(f"parent Adam shape differs: {index}/{name}")
    updated = dict(groups[0], params=[*ids, max(ids, default=-1) + 1])
    return {"state": dict(state["state"]), "param_groups": [updated]}


class SceneNativeTransitionMixin:
    def __init__(self, *args, scene_ca_parent_transition=False, **kwargs):
        if type(scene_ca_parent_transition) is not bool:
            raise ValueError("scene_ca_parent_transition must be bool")
        self.scene_ca_parent_transition = scene_ca_parent_transition
        super().__init__(*args, **kwargs)

    def _ensure_cfg_conditioning_semantics(self):
        super()._ensure_cfg_conditioning_semantics()
        if getattr(self, "_scene_cfg_finalized", False):
            return
        parent = getattr(self, "conditionwise_cfg_identity", None)
        if not isinstance(parent, dict):
            raise ValueError("scene CA requires explicit all-condition CFG identity")
        self._scene_parent_cfg_identity = deepcopy(parent)
        self.conditionwise_cfg_identity = {
            "schema": "ss-scene-ca-cfg-identity-v1",
            "parent": deepcopy(parent),
            "scene_cross_attention": self.models["denoiser"].scene_ca_spec.to_dict(),
        }
        self._scene_cfg_finalized = True

    def _record_checkpoint_kind(self, kind):
        previous = getattr(self, "_scene_checkpoint_kind", kind)
        if previous != kind:
            raise ValueError("scene transition RAW/EMA/misc families disagree")
        if kind == "parent" and not (
            self.scene_ca_parent_transition and self.icon3d_finetune_resume_origin == "external"
        ):
            raise ValueError("legacy scene transition requires explicit external-parent opt-in")
        self._scene_checkpoint_kind = kind

    def _prepare_native_model_checkpoint(self, name, state, *, is_ema=False):
        if name != "denoiser" or set(self.models) != {"denoiser"}:
            raise ValueError("scene transition supports the SS denoiser only")
        present = ADDED_KEYS.intersection(state)
        if present and present != ADDED_KEYS:
            raise ValueError("partial scene checkpoint extension")
        kind = "scene" if present else "parent"
        self._record_checkpoint_kind(kind)
        if kind == "parent":
            state = extend_model_state(state, self.models[name])
        return super()._prepare_native_model_checkpoint(name, state, is_ema=is_ema)

    def _prepare_native_misc_checkpoint(self, state):
        self._ensure_cfg_conditioning_semantics()
        saved = state.get("conditionwise_cfg_identity")
        if saved == self.conditionwise_cfg_identity:
            kind = "scene"
        elif saved == self._scene_parent_cfg_identity:
            kind = "parent"
        else:
            raise ValueError("scene transition parent/own CFG identity differs")
        self._record_checkpoint_kind(kind)
        if kind == "parent":
            if self.lr_scheduler_config is not None or not isinstance(self.optimizer, torch.optim.AdamW):
                raise ValueError("scene transition expects AdamW without LR scheduler")
            state = {**state,
                     "optimizer": extend_optimizer_state(state["optimizer"], self.models["denoiser"]),
                     "conditionwise_cfg_identity": deepcopy(self.conditionwise_cfg_identity)}
        return super()._prepare_native_misc_checkpoint(state)

    def load(self, load_dir, step=0):
        self.__dict__.pop("_scene_checkpoint_kind", None)
        super().load(load_dir, step)
        if self.is_master:
            print(f"[SS-SCENE-CA] native {self._scene_checkpoint_kind} load step={self.step}; "
                  "shared RAW/EMA/Adam preserved; only scene source embedding is new on parent transition",
                  flush=True)
