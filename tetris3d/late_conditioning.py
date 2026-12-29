"""Apply Late70 inference flags and verify SS and SLat attention."""

import json
import os
from pathlib import Path

import torch

POLICY = dict(schema="ss-late-null-v2i-off-v1", enabled=True, disabled_tail_fraction=0.3)
_ACTIVE = None


def write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace(path)


def parameter_identity(model):
    return {
        n: (id(p), p.data_ptr(), tuple(p.shape), str(p.dtype), p._version)
        for n, p in model.named_parameters()
    }


def apply_flags(model):
    """Match the training LateConditioningSSFlowModel constructor policy."""
    from pixal3d.amodal_robustness_v1.attention import DenseVisibleToInvisibleAttention
    from pixal3d.modules.attention.spatial_control_proj_attention import (
        SpatialControlProjectAttention,
    )

    assert len(model.blocks) == 30
    before = parameter_identity(model)
    keys = tuple(model.state_dict())
    outer = {}
    for i, block in enumerate(model.blocks):
        assert isinstance(block.cross_attn, SpatialControlProjectAttention)
        assert isinstance(block.amodal_completion, DenseVisibleToInvisibleAttention)
        assert block.cross_attn.occlusion_null_capability == "masked_null_mix_v3"
        outer[i] = block.cross_attn.forward.__func__
        block.cross_attn.occlusion_null_runtime_enabled = i < 21
        block.amodal_completion.runtime_enabled = i < 21
    provenance = {"late70": "native attention modules", "first_disabled_block": 21}
    assert before == parameter_identity(model) and keys == tuple(model.state_dict())
    assert all(b.cross_attn.forward.__func__ is outer[i] for i, b in enumerate(model.blocks))
    return provenance


class NullAudit:
    def __init__(self, module, active, record):
        self.module, self.active, self.record = module, active, record
        self.done = False

    def should_capture_block(self, block_index, num_blocks):
        return not self.done

    def capture_block(self, *, block_index, num_blocks, tensors):
        t = tensors
        null = self.module.occlusion_null_embedding.to(t["proj"]).reshape(1, 1, -1)
        if not self.active:
            null = null * 0.0
        for src, weight, effective in (
            ("proj", "image_valid_weight", "effective_proj"),
            ("global", "global_image_valid_weight", "effective_global"),
        ):
            w = t[weight].to(t[src].dtype)
            expected = torch.where(w == 1, t[src], t[src] + (1 - w) * null)
            assert torch.equal(expected, t[effective]), (block_index, src)
            self.record[src + "_null_delta_max"] = float((t[effective] - t[src]).abs().max())
            if not self.active:
                assert torch.equal(t[effective], t[src]), (block_index, src, "late null not zero")
        self.record.update(passed=True, runtime_null_enabled=self.active)
        self.done = True


class Audit:
    def __init__(self, output):
        self.output = Path(output)
        self.data = dict(
            training_contract=POLICY,
            stage="ss_only",
            complete=False,
            passed=False,
            native_blocks=list(range(21)),
            disabled_blocks=list(range(21, 30)),
            checkpoint_parameters_unchanged=True,
            slat_unchanged=True,
            visibility_masks_depth_surface_relations_unchanged=True,
            ss={},
            slat={},
        )

    def save(self):
        write(self.output / "late_conditioning_audit.json", self.data)

    def apply_ss(self, model):
        from pixal3d.ss_nearest_surface_field_v1.attention import (
            _nearest_surface_forward,
        )

        provenance = apply_flags(model)
        d = self.data["ss"]
        d.update(
            forward_sources=provenance,
            forward_calls=0,
            blocks={},
            strict_checkpoint_load_precedes_flags=True,
        )
        for i, block in enumerate(model.blocks):
            cross, branch = block.cross_attn, block.amodal_completion
            assert cross.forward.__func__ is _nearest_surface_forward
            assert cross._nearest_surface_predecessor == "exact_depth_floor"
            assert cross._debug_sink is None
            record = dict(
                runtime_enabled=i < 21, v2i_calls=0, qkv_calls=0, null={}, first_residual_max=None
            )
            d["blocks"][str(i)] = record
            cross.set_debug_sink(NullAudit(cross, i < 21, record["null"]))

            def observed(_m, args, output, r=record):
                r["v2i_calls"] += 1
                if r["first_residual_max"] is None:
                    r["first_residual_max"] = float(output.detach().abs().max())
                    if not r["runtime_enabled"]:
                        assert r["first_residual_max"] == 0

            branch.register_forward_hook(observed)
            if i >= 21:

                def forbidden(_m, args, r=record):
                    r["qkv_calls"] += 1
                    raise AssertionError("Late V2I unexpectedly executed Q/K/V or normalization")

                for layer in (branch.norm, branch.to_q, branch.to_kv, branch.to_out):
                    layer.register_forward_pre_hook(forbidden)

        def observed_model(_m, args, output):
            d["forward_calls"] += 1
            if d["forward_calls"] in (1, 2) or d["forward_calls"] % 24 == 0:
                self.save()

        model.register_forward_hook(observed_model)
        self.save()

    def audit_slat(self, model):
        from pixal3d.amodal_robustness_v1.attention import (
            SparseVisibleToInvisibleAttention,
        )
        from pixal3d.modules.attention.spatial_control_proj_attention import (
            SpatialControlProjectAttention,
        )

        assert not any(isinstance(m, SpatialControlProjectAttention) for m in model.modules())
        branches = [m for m in model.modules() if isinstance(m, SparseVisibleToInvisibleAttention)]
        assert len(branches) == 30
        assert all(m.forward.__func__ is SparseVisibleToInvisibleAttention.forward for m in branches)
        self.data["slat"].update(forward_calls=0, native_sparse_v2i=True, intervention_applied=False)

        def observed(_m, args, output):
            self.data["slat"]["forward_calls"] += 1

        model.register_forward_hook(observed)
        self.save()

    def finish(self):
        ss, slat = self.data["ss"], self.data["slat"]
        assert ss["forward_calls"] > 0 and slat["forward_calls"] > 0
        for key, r in ss["blocks"].items():
            assert r["null"]["passed"] and r["v2i_calls"] > 0
            if int(key) >= 21:
                assert r["first_residual_max"] == 0 and r["qkv_calls"] == 0
                assert r["null"]["proj_null_delta_max"] == r["null"]["global_null_delta_max"] == 0
        self.data.update(complete=True, passed=True)
        self.save()


def install(output):
    global _ACTIVE
    assert _ACTIVE is None
    from scripts import continue_ss_to_slat as slat
    from scripts import ss_sampling as ss

    _ACTIVE = Audit(output)
    original_load, original_init = ss._load_runtime, slat.Runtime.__init__

    def load(*args, **kwargs):
        model, decoder, conditioner, receipt = original_load(*args, **kwargs)
        _ACTIVE.apply_ss(model)
        return model, decoder, conditioner, receipt

    def initialize(runtime, *args, **kwargs):
        original_init(runtime, *args, **kwargs)
        _ACTIVE.audit_slat(runtime.model)

    ss._load_runtime, slat.Runtime.__init__ = load, initialize
    _ACTIVE.save()


def finish():
    assert _ACTIVE is not None
    _ACTIVE.finish()
