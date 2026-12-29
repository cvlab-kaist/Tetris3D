import torch
import numpy as np
from collections.abc import Mapping
from ....utils.general_utils import dict_foreach
from ....pipelines import samplers
from ....modules.conditionwise_cfg import (
    CFG_ALL_CONDITIONS,
    CFG_IMAGE_ONLY,
    SHAPE_SLAT_FAMILY,
    SPARSE_STRUCTURE_FAMILY,
    apply_sparse_structure_dropout,
    normalize_conditionwise_cfg,
    reduced_conditionwise_cfg_log,
    sample_conditionwise_drop_schedule,
    shape_slat_active_groups,
    sparse_structure_active_groups,
)


class ClassifierFreeGuidanceMixin:
    def __init__(
        self,
        *args,
        p_uncond: float = 0.1,
        cfg_conditioning_mode: str | None = None,
        cfg_independent_dropout_probabilities=None,
        **kwargs,
    ):
        models = kwargs.get("models")
        if models is None and args:
            models = args[0]
        denoiser = models.get("denoiser") if isinstance(models, Mapping) else None
        model_family = None
        active_groups = ()
        model_cfg_mode = CFG_IMAGE_ONLY
        if getattr(denoiser, "image_attn_mode", None) == "spatial_control":
            model_family = SPARSE_STRUCTURE_FAMILY
            spatial_spec = denoiser.spatial_control_spec
            active_groups = sparse_structure_active_groups(spatial_spec)
            model_cfg_mode = spatial_spec.cfg_conditioning_mode
        elif getattr(denoiser, "image_attn_mode", None) == "proj_sdf_control":
            model_family = SHAPE_SLAT_FAMILY
            active_groups = shape_slat_active_groups(
                denoiser.surface_interaction_spec
            )
            model_cfg_mode = getattr(
                denoiser, "cfg_conditioning_mode", CFG_IMAGE_ONLY
            )
        requested_mode = (
            CFG_IMAGE_ONLY
            if cfg_conditioning_mode is None
            else cfg_conditioning_mode
        )
        if requested_mode != model_cfg_mode:
            raise ValueError(
                "trainer/model cfg_conditioning_mode differs: "
                f"{requested_mode!r} != {model_cfg_mode!r}"
            )
        self.conditionwise_cfg_spec = normalize_conditionwise_cfg(
            mode=cfg_conditioning_mode,
            model_family=model_family,
            p_uncond=p_uncond,
            independent_probabilities=(
                cfg_independent_dropout_probabilities
            ),
            active_groups=active_groups,
        )
        self.conditionwise_cfg_identity = (
            self.conditionwise_cfg_spec.semantic_payload()
            if self.conditionwise_cfg_spec.mode == CFG_ALL_CONDITIONS
            else None
        )
        if self.conditionwise_cfg_identity is not None:
            self.conditionwise_cfg_identity = {
                **self.conditionwise_cfg_identity,
                "identity_sha256": self.conditionwise_cfg_spec.identity_sha256,
            }
        self._conditionwise_cfg_step_count_parts = []
        self.p_uncond = self.conditionwise_cfg_spec.p_uncond
        super().__init__(*args, **kwargs)

    def _sample_conditionwise_cfg(self, batch_size, *, device):
        random_helper = getattr(self, "_training_random_values", None)
        if not callable(random_helper):
            random_helper = lambda size, *, purpose: np.random.rand(size)
        schedule = sample_conditionwise_drop_schedule(
            self.conditionwise_cfg_spec,
            batch_size=int(batch_size),
            random_values=random_helper,
            device=device,
        )
        parts = getattr(self, "_conditionwise_cfg_step_count_parts", None)
        if not isinstance(parts, list):
            raise RuntimeError("condition-wise CFG step counter is not initialized")
        parts.append(schedule.count_vector())
        self._last_conditionwise_cfg_schedule = schedule
        return schedule

    def _conditionwise_cfg_begin_step(self):
        if (
            getattr(getattr(self, "conditionwise_cfg_spec", None), "mode", None)
            == CFG_ALL_CONDITIONS
        ):
            self._conditionwise_cfg_step_count_parts = []

    def _conditionwise_cfg_finalize_step(self, step_log):
        """World-SUM exact integers once, then publish one shared log record."""
        if (
            getattr(getattr(self, "conditionwise_cfg_spec", None), "mode", None)
            != CFG_ALL_CONDITIONS
        ):
            return

        def world_reduce(value):
            if torch.distributed.is_available() and torch.distributed.is_initialized():
                torch.distributed.all_reduce(
                    value, op=torch.distributed.ReduceOp.SUM
                )

        record = reduced_conditionwise_cfg_log(
            spec=self.conditionwise_cfg_spec,
            count_parts=self._conditionwise_cfg_step_count_parts,
            world_reduce=world_reduce,
        )
        self._last_conditionwise_cfg_record = record
        step_log["conditionwise_cfg"] = {
            key: value
            for key, value in record.items()
            if key
            in {
                "total_sample_count",
                "joint_draw_count",
                "joint_draw_fraction",
                "fully_conditioned_count",
                "fully_conditioned_fraction",
                "all_active_absent_count",
                "all_active_absent_fraction",
            }
        }
        step_log["conditionwise_cfg"]["groups"] = record["groups"]
        self._conditionwise_cfg_step_count_parts = []

    def get_cond(self, cond, neg_cond=None, **kwargs):
        """
        Get the conditioning data.
        """
        assert neg_cond is not None, "neg_cond must be provided for classifier-free guidance"

        if (
            getattr(getattr(self, "conditionwise_cfg_spec", None), "mode", None)
            == CFG_ALL_CONDITIONS
        ):
            if self.conditionwise_cfg_spec.model_family != SPARSE_STRUCTURE_FAMILY:
                raise RuntimeError(
                    "Shape-SLat all-condition routes must own sparse-row preparation"
                )
            if not isinstance(cond, dict) or not isinstance(neg_cond, dict):
                raise TypeError("SS all-condition CFG requires ordered dictionaries")
            batch_size = int(cond["global"].shape[0])
            schedule = self._sample_conditionwise_cfg(
                batch_size, device=cond["global"].device
            )
            return apply_sparse_structure_dropout(cond, neg_cond, schedule)

        if self.p_uncond > 0:
            def get_batch_size(cond):
                if isinstance(cond, torch.Tensor):
                    return cond.shape[0]
                elif isinstance(cond, list):
                    return len(cond)
                else:
                    raise ValueError(f"Unsupported type of cond: {type(cond)}")

            ref_cond = cond if not isinstance(cond, dict) else cond[list(cond.keys())[0]]
            B = get_batch_size(ref_cond)

            def select(cond, neg_cond, mask):
                if isinstance(cond, torch.Tensor):
                    mask = torch.tensor(mask, device=cond.device).reshape(-1, *[1] * (cond.ndim - 1))
                    return torch.where(mask, neg_cond, cond)
                elif isinstance(cond, list):
                    return [nc if m else c for c, nc, m in zip(cond, neg_cond, mask)]
                else:
                    raise ValueError(f"Unsupported type of cond: {type(cond)}")

            random_helper = getattr(self, "_training_random_values", None)
            if callable(random_helper):
                random_values = random_helper(B, purpose="cfg_dropout")
            else:
                random_values = np.random.rand(B)
            mask = (random_values < self.p_uncond).tolist()
            if not isinstance(cond, dict):
                cond = select(cond, neg_cond, mask)
            else:
                cond = {k: select(cond[k], neg_cond[k], mask) for k in cond.keys()}

        return cond

    def get_inference_cond(self, cond, neg_cond=None, **kwargs):
        """
        Get the conditioning data for inference.
        """
        assert neg_cond is not None, "neg_cond must be provided for classifier-free guidance"
        return {'cond': cond, 'neg_cond': neg_cond, **kwargs}

    def get_sampler(self, **kwargs) -> samplers.FlowEulerCfgSampler:
        """
        Get the sampler for the diffusion process.
        """
        return samplers.FlowEulerCfgSampler(self.sigma_min)
