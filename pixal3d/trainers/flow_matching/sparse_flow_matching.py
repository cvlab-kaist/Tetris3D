from typing import *
import os
import copy
import functools
import importlib
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
import numpy as np
from easydict import EasyDict as edict

from ...modules import sparse as sp
from ...utils.general_utils import dict_reduce
from ...utils.data_utils import recursive_to_device, cycle, BalancedResumableSampler
from .flow_matching import FlowMatchingTrainer
from .mixins.classifier_free_guidance import ClassifierFreeGuidanceMixin
from .mixins.text_conditioned import TextConditionedMixin
from .mixins.image_conditioned import ImageConditionedMixin, MultiImageConditionedMixin
from .mixins.image_conditioned_proj import ImageConditionedProjMixin
from .mixins.slat_surface_field import SLatSurfaceFieldConditioningMixin
from .mixins.slat_3dfront_surface_field import (
    SLatThreeDFrontSurfaceFieldConditioningMixin,
)
from .mixins.slat_occluded_amodal import SLatOccludedAmodalConditioningMixin
from ...utils.slat_occluded_amodal_sampler import (
    SlatOccludedAmodalBalancedResumableSamplerV1,
)


class SparseFlowMatchingTrainer(FlowMatchingTrainer):
    """Trainer for sparse diffusion model with flow matching objective."""

    def prepare_dataloader(self, **kwargs):
        """
        Prepare dataloader.
        """
        self.data_sampler = BalancedResumableSampler(
            self.dataset,
            shuffle=True,
            batch_size=self.batch_size_per_gpu,
        )
        self.data_sampler.set_resume_context(
            batch_size_per_gpu=self.batch_size_per_gpu,
            batch_split=self.batch_split,
            dataloader_drop_last=True,
        )
        if self.num_workers is None or self.num_workers == -1:
            num_workers = max(1, int(np.ceil((os.cpu_count() - 16) / torch.cuda.device_count())))
        else:
            num_workers = self.num_workers

        self.dataloader = DataLoader(
            self.dataset,
            batch_size=self.batch_size_per_gpu,
            num_workers=num_workers,
            pin_memory=True,
            drop_last=True,
            persistent_workers=True,
            collate_fn=functools.partial(self.dataset.collate_fn, split_size=self.batch_split),
            sampler=self.data_sampler,
        )
        self.data_iterator = cycle(self.dataloader)

    def _record_sparse_sample_first_mse(
        self,
        *,
        pred: sp.SparseTensor,
        target: sp.SparseTensor,
        x_0: sp.SparseTensor,
        t: torch.Tensor,
        terms: Mapping[str, Any],
    ) -> None:
        """Record one detached object-balanced MSE vector for every loss path."""

        per_instance = torch.stack(
            [
                F.mse_loss(
                    pred.feats[x_0.layout[index]],
                    target.feats[x_0.layout[index]],
                ).detach().float()
                for index in range(x_0.shape[0])
            ]
        )
        self._last_mse_per_instance_tensor = per_instance
        mse_numpy = per_instance.cpu().numpy()
        time_bin = np.digitize(t.detach().cpu().numpy(), np.linspace(0, 1, 11)) - 1
        for index in range(10):
            selected = time_bin == index
            if selected.sum() != 0:
                terms[f"bin_{index}"] = {"mse": mse_numpy[selected].mean()}

    def training_losses(
        self,
        x_0: sp.SparseTensor,
        cond=None,
        **kwargs
    ) -> Tuple[Dict, Dict]:
        """
        Compute training losses for a single timestep.

        Args:
            x_0: The [N x ... x C] sparse tensor of the inputs.
            cond: The [N x ...] tensor of additional conditions.
            kwargs: Additional arguments to pass to the backbone.

        Returns:
            a dict with the key "loss" containing a tensor of shape [N].
            may also contain other keys for different terms.
        """
        noise = x_0.replace(
            self._training_randn_like(x_0.feats, purpose="flow_noise")
        )
        t = self._sample_training_t(x_0.shape[0]).to(x_0.device).float()
        x_t = self.diffuse(x_0, t, noise=noise)
        if getattr(self, "surface_field_validation_trace", None) is not None:
            from ...utils.slat_training_validation import tensor_payload_sha256

            self._last_surface_validation_random_tensors = {
                "noise_feats_sha256": tensor_payload_sha256(noise.feats),
                "timestep_sha256": tensor_payload_sha256(t),
            }
        cond = self.get_cond(cond, **kwargs)

        pred = self.training_models['denoiser'](x_t, t * 1000, cond, **kwargs)
        assert pred.shape == noise.shape == x_0.shape
        target = self.get_v(x_0, noise, t)
        terms = edict()
        terms["mse"] = F.mse_loss(pred.feats, target.feats)
        terms["loss"] = terms["mse"]

        self._record_sparse_sample_first_mse(
            pred=pred,
            target=target,
            x_0=x_0,
            t=t,
            terms=terms,
        )

        return terms, {}

    @torch.no_grad()
    def run_snapshot(
        self,
        num_samples: int,
        batch_size: int,
        verbose: bool = False,
    ) -> Dict:
        import random
        snapshot_seed = self.step
        random.seed(snapshot_seed)
        np.random.seed(snapshot_seed)

        g = torch.Generator()
        g.manual_seed(snapshot_seed)

        dataloader = DataLoader(
            copy.deepcopy(self.dataset),
            batch_size=num_samples,
            shuffle=True,
            num_workers=0,
            collate_fn=self.dataset.collate_fn if hasattr(self.dataset, 'collate_fn') else None,
            generator=g,
        )
        data = next(iter(dataloader))

        sample_metadata = []
        if '_dataset_name' in data and '_sha256' in data:
            for j in range(min(num_samples, len(data['_dataset_name']))):
                sample_metadata.append(f"{data['_dataset_name'][j]}/{data['_sha256'][j]}")
        data.pop('_dataset_name', None)
        data.pop('_sha256', None)

        sampler = self.get_sampler()
        sample = []
        cond_vis = []
        for i in range(0, num_samples, batch_size):
            batch_data = {k: v[i:i+batch_size] for k, v in data.items()}
            batch_data = recursive_to_device(batch_data, 'cuda')
            noise = batch_data['x_0'].replace(torch.randn_like(batch_data['x_0'].feats))
            cond_vis.append(self.vis_cond(**batch_data))
            del batch_data['x_0']
            args = self.get_inference_cond(**batch_data)
            res = sampler.sample(
                self.models['denoiser'],
                noise=noise,
                **args,
                steps=12, guidance_strength=3.0, verbose=verbose,
            )
            sample.append(res.samples)
        sample = sp.sparse_cat(sample)

        sample_gt = {k: v for k, v in data.items()}
        sample = {k: v if k != 'x_0' else sample for k, v in data.items()}
        sample_dict = {
            'sample_gt': {'value': sample_gt, 'type': 'sample'},
            'sample': {'value': sample, 'type': 'sample'},
        }
        if sample_metadata:
            sample_dict['_metadata'] = sample_metadata
        sample_dict.update(dict_reduce(cond_vis, None, {
            'value': lambda x: torch.cat(x, dim=0),
            'type': lambda x: x[0],
        }))

        return sample_dict


class SparseFlowMatchingCFGTrainer(ClassifierFreeGuidanceMixin, SparseFlowMatchingTrainer):
    """Trainer for sparse diffusion model with flow matching objective and classifier-free guidance."""
    pass


class TextConditionedSparseFlowMatchingCFGTrainer(TextConditionedMixin, SparseFlowMatchingCFGTrainer):
    """Trainer for sparse text-conditioned diffusion model with flow matching objective and classifier-free guidance."""
    pass


class ImageConditionedSparseFlowMatchingCFGTrainer(ImageConditionedMixin, SparseFlowMatchingCFGTrainer):
    """Trainer for sparse image-conditioned diffusion model with flow matching objective and classifier-free guidance."""
    pass


class MultiImageConditionedSparseFlowMatchingCFGTrainer(MultiImageConditionedMixin, SparseFlowMatchingCFGTrainer):
    """Trainer for sparse image-conditioned diffusion model with flow matching objective and classifier-free guidance."""
    pass


class ImageConditionedProjSparseFlowMatchingCFGTrainer(ImageConditionedProjMixin, SparseFlowMatchingCFGTrainer):
    """Trainer for sparse image-conditioned diffusion model with view-aligned projection."""

    def __init__(self, *args, run_projection_test: bool = True, **kwargs):
        super().__init__(*args, **kwargs)
        self.run_projection_test = run_projection_test

    def training_losses(
        self,
        x_0: sp.SparseTensor,
        cond=None,
        **kwargs
    ) -> Tuple[Dict, Dict]:
        """
        Compute training losses for a single timestep.

        Overridden to pass coords from x_0 to get_cond for sparse feature extraction.

        Args:
            x_0: The [N x ... x C] sparse tensor of the inputs.
            cond: The [N x ...] tensor of additional conditions.
            kwargs: Additional arguments to pass to the backbone.

        Returns:
            a dict with the key "loss" containing a tensor of shape [N].
            may also contain other keys for different terms.
        """
        noise = x_0.replace(
            self._training_randn_like(x_0.feats, purpose="flow_noise")
        )
        t = self._sample_training_t(x_0.shape[0]).to(x_0.device).float()
        x_t = self.diffuse(x_0, t, noise=noise)
        if getattr(self, "surface_field_validation_trace", None) is not None:
            from ...utils.slat_training_validation import tensor_payload_sha256

            self._last_surface_validation_random_tensors = {
                "noise_feats_sha256": tensor_payload_sha256(noise.feats),
                "timestep_sha256": tensor_payload_sha256(t),
            }

        kwargs['coords'] = x_0.coords
        cond = self.get_cond(cond, **kwargs)

        denoiser_kwargs = {}
        if 'concat_cond' in kwargs:
            denoiser_kwargs['concat_cond'] = kwargs['concat_cond']
        if 'stage_runtime_grid_resolution' in kwargs:
            denoiser_kwargs['stage_runtime_grid_resolution'] = kwargs[
                'stage_runtime_grid_resolution'
            ]
        pred = self.training_models['denoiser'](x_t, t * 1000, cond, **denoiser_kwargs)

        assert pred.shape == noise.shape == x_0.shape
        target = self.get_v(x_0, noise, t)
        terms = edict()
        terms["mse"] = F.mse_loss(pred.feats, target.feats)
        terms["loss"] = terms["mse"]

        self._record_sparse_sample_first_mse(
            pred=pred,
            target=target,
            x_0=x_0,
            t=t,
            terms=terms,
        )

        return terms, {}

    @torch.no_grad()
    def run_snapshot(
        self,
        num_samples: int,
        batch_size: int,
        verbose: bool = False,
    ) -> Dict:
        """Run snapshot with coords passed to get_inference_cond for sparse feature extraction."""
        import random
        snapshot_seed = self.step
        random.seed(snapshot_seed)
        np.random.seed(snapshot_seed)

        g = torch.Generator()
        g.manual_seed(snapshot_seed)

        dataloader = DataLoader(
            copy.deepcopy(self.dataset),
            batch_size=num_samples,
            shuffle=True,
            num_workers=0,
            collate_fn=self.dataset.collate_fn if hasattr(self.dataset, 'collate_fn') else None,
            generator=g,
        )
        data = next(iter(dataloader))

        sample_metadata = []
        if '_dataset_name' in data and '_sha256' in data:
            for j in range(min(num_samples, len(data['_dataset_name']))):
                sample_metadata.append(f"{data['_dataset_name'][j]}/{data['_sha256'][j]}")
        data.pop('_dataset_name', None)
        data.pop('_sha256', None)

        sampler = self.get_sampler()
        sample = []
        cond_vis = []
        for i in range(0, num_samples, batch_size):
            batch_data = {k: v[i:i+batch_size] for k, v in data.items()}
            batch_data = recursive_to_device(batch_data, 'cuda')
            noise = batch_data['x_0'].replace(torch.randn_like(batch_data['x_0'].feats))
            cond_vis.append(self.vis_cond(**batch_data))

            coords = batch_data['x_0'].coords
            del batch_data['x_0']

            batch_data['coords'] = coords
            args = self.get_inference_cond(**batch_data)

            res = sampler.sample(
                self.models['denoiser'],
                noise=noise,
                **args,
                steps=12, guidance_strength=3.0, verbose=verbose,
            )
            sample.append(res.samples)
        sample = sp.sparse_cat(sample)

        sample_gt = {k: v for k, v in data.items()}
        sample = {k: v if k != 'x_0' else sample for k, v in data.items()}
        sample_dict = {
            'sample_gt': {'value': sample_gt, 'type': 'sample'},
            'sample': {'value': sample, 'type': 'sample'},
        }
        if sample_metadata:
            sample_dict['_metadata'] = sample_metadata
        sample_dict.update(dict_reduce(cond_vis, None, {
            'value': lambda x: torch.cat(x, dim=0),
            'type': lambda x: x[0],
        }))

        return sample_dict

    @torch.no_grad()
    def visualize_sample(self, sample):
        """
        Convert a sample to images, including GT camera view if available.

        Args:
            sample: Either a SparseTensor or dict containing:
                - 'x_0': SparseTensor
                - 'camera_angle_x': [B] (optional)
                - 'camera_distance': [B] (optional)
                - 'mesh_scale': [B] (optional)

        Returns:
            dict with visualization images or tensor
        """
        if hasattr(self.dataset, 'visualize_sample'):
            if isinstance(sample, dict):
                camera_kwargs = {}
                for k in ('camera_angle_x', 'camera_distance', 'mesh_scale'):
                    if k in sample:
                        camera_kwargs[k] = sample[k]

                import inspect
                sig = inspect.signature(self.dataset.visualize_sample)
                params = list(sig.parameters.keys())
                if 'camera_angle_x' in params:
                    x_0 = sample.get('x_0', sample)
                    return self.dataset.visualize_sample(x_0, **camera_kwargs)
                else:
                    return self.dataset.visualize_sample(sample)
            else:
                return self.dataset.visualize_sample(sample)
        else:
            if isinstance(sample, dict):
                return sample.get('x_0', sample)
            return sample

    def run(self):
        """
        Run training with projection visualization test before starting.
        """
        if self.run_projection_test:
            def run_projection_test_on_master():
                print('\n' + '='*60)
                print('Running projection visualization test...')
                print('='*60)
                self._run_projection_visualization_test()

            self._run_rank_zero_phase(
                run_projection_test_on_master,
                context='projection visualization test',
            )

        super().run()

    @torch.no_grad()
    def _run_projection_visualization_test(self, num_samples: int = 4):
        """
        Run projection visualization test on a few samples before training starts.

        This helps verify that the 3D-to-2D projection is working correctly.
        """
        import os
        from torch.utils.data import DataLoader

        dataloader = DataLoader(
            self.dataset,
            batch_size=min(num_samples, self.snapshot_batch_size),
            shuffle=True,
            num_workers=0,
            collate_fn=self.dataset.collate_fn if hasattr(self.dataset, 'collate_fn') else None,
        )

        data = next(iter(dataloader))
        data = {k: v.cuda() if isinstance(v, torch.Tensor) else v for k, v in data.items()}

        cond = data.get('cond')
        if cond is None:
            print("Warning: No 'cond' field in data, skipping projection visualization test")
            return

        save_dir = os.path.join(self.output_dir, 'samples', 'projection_test')

        if hasattr(self, 'visualize_projection_test'):
            kwargs = {k: v for k, v in data.items() if k != 'cond' and k != 'x_0'}
            self.visualize_projection_test(
                cond=cond,
                save_dir=save_dir,
                prefix="proj_test",
                **kwargs
            )
            print(f"Projection visualization saved to: {save_dir}")
        else:
            print("Warning: visualize_projection_test not available")


class SLatSurfaceFieldSparseFlowMatchingCFGTrainer(
    SLatSurfaceFieldConditioningMixin,
    ImageConditionedProjSparseFlowMatchingCFGTrainer,
):
    """Shape-SLat flow trainer with a common geometry condition under CFG."""

    def training_losses(self, x_0, cond=None, surface_field=None, **kwargs):
        terms, status = super().training_losses(
            x_0,
            cond=cond,
            surface_field=surface_field,
            **kwargs,
        )
        gates = torch.stack(
            [
                block.cross_attn.surface_field_gate.detach()
                for block in self.models['denoiser'].blocks
            ]
        )
        status = dict(status)
        status.update(
            {
                'surface_field_gate_mean': gates.mean(),
                'surface_field_gate_abs_max': gates.abs().max(),
                'surface_field_valid_fraction': (
                    surface_field.feats[:, 9].float().mean()
                ),
            }
        )
        debug_rows = [
            block.cross_attn._last_surface_field_debug
            for block in self.models['denoiser'].blocks
        ]
        for debug_key in (
            'raw_delta_rms',
            'gated_delta_rms',
            'usdf_component_rms',
            'distance_weight_mean',
            'direction_component_rms',
            'normal_component_rms',
            'interaction_type_component_rms',
        ):
            values = [row.get(debug_key) for row in debug_rows]
            if values and all(isinstance(value, torch.Tensor) for value in values):
                status[f'surface_interaction_{debug_key}_mean'] = torch.stack(
                    values
                ).mean()
        return terms, status


class ThreeDFrontSLatSurfaceFieldSparseFlowMatchingCFGTrainer(
    SLatThreeDFrontSurfaceFieldConditioningMixin,
    SLatSurfaceFieldSparseFlowMatchingCFGTrainer,
):

    def __init__(
        self,
        *args,
        surface_field_validation_trace=None,
        **kwargs,
    ):
        from ...utils.slat_training_validation import normalize_trace_config

        self.surface_field_validation_trace = normalize_trace_config(
            surface_field_validation_trace
        )
        self._validation_fixed_batch = None
        if self.surface_field_validation_trace is not None:
            if kwargs.get("paired_training_seed") is None:
                raise ValueError(
                    "surface validation trace requires paired_training_seed"
                )
            self._paired_training_step_override = 0
        super().__init__(*args, **kwargs)
        if self.surface_field_validation_trace is not None:
            expected = self.surface_field_validation_trace["expected_steps"]
            if (
                self.max_steps != expected
                or self.batch_size_per_gpu != 1
                or self.batch_split != 1
                or self.log_param_stats
                or self.num_workers != 0
                or self.prefetch_data
            ):
                raise ValueError(
                    "surface validation runtime policy differs from sealed trace"
                )
            for block in self.models["denoiser"].blocks:
                block.cross_attn.validation_audit_enabled = True

    def load_data(self):
        """Reuse one exact real batch only for staged micro-overfit probes."""
        if self.surface_field_validation_trace is None:
            return super().load_data()
        if self._validation_fixed_batch is None:
            self._validation_fixed_batch = super().load_data()
        return self._validation_fixed_batch

    def run_step(self, data_list):
        """Publish a no-replace branch/optimizer trace in validation mode."""
        if self.surface_field_validation_trace is None:
            return super().run_step(data_list)
        from ...utils.slat_training_validation import (
            capture_model_gradient_summary,
            capture_surface_forward_audit,
            capture_surface_parameter_state,
            capture_surface_training_state,
            capture_validation_runtime,
            publish_validation_step,
            training_input_identity,
        )

        input_identity = training_input_identity(data_list)
        before = capture_surface_parameter_state(self.models["denoiser"])
        step_log = super().run_step(data_list)
        forward_audit = capture_surface_forward_audit(
            self.models["denoiser"]
        )
        after = capture_surface_training_state(
            self.models["denoiser"], self.optimizer
        )
        model_gradients = capture_model_gradient_summary(
            self.models["denoiser"]
        )
        if not model_gradients["all_present_and_finite"]:
            raise RuntimeError("surface validation model gradients are incomplete")
        loss = float(step_log["loss"]["loss"])
        if not np.isfinite(loss):
            raise RuntimeError("surface validation loss is non-finite")
        publish_validation_step(
            output_dir=self.output_dir,
            step=int(self.step) + 1,
            body={
                "step": int(self.step) + 1,
                "mode": self.surface_field_validation_trace["mode"],
                "input": input_identity,
                "runtime": capture_validation_runtime(),
                "random_tensors": dict(
                    self._last_surface_validation_random_tensors
                ),
                "cfg_dropout_mask_sha256": str(
                    self._last_surface_validation_cfg_mask_sha256
                ),
                "loss": loss,
                "surface_before_update": before,
                "surface_forward_audit": forward_audit,
                "surface_after_update": after,
                "model_gradients": model_gradients,
                "peak_cuda_memory_allocated_bytes": int(
                    torch.cuda.max_memory_allocated(self.device)
                ),
            },
        )
        return step_log

    def run(self):
        """Run training, then the opt-in sealed decode before process success."""
        super().run()
        if (
            self.surface_field_validation_trace is not None
            and self.surface_field_validation_trace["decode_after_training"]
        ):
            from ...utils.slat_training_validation import (
                run_surface_validation_decode,
            )

            receipt = run_surface_validation_decode(self)
            print(f"Validation decode receipt: {receipt}")

    def prepare_dataloader(self, **kwargs):
        """Keep the sparse sampler contract while permitting ``num_workers=0``."""
        self.data_sampler = BalancedResumableSampler(
            self.dataset,
            shuffle=True,
            batch_size=self.batch_size_per_gpu,
        )
        self.data_sampler.set_resume_context(
            batch_size_per_gpu=self.batch_size_per_gpu,
            batch_split=self.batch_split,
            dataloader_drop_last=True,
        )
        if self.num_workers is None or self.num_workers == -1:
            num_workers = max(
                1,
                int(
                    np.ceil(
                        (os.cpu_count() - 16) / torch.cuda.device_count()
                    )
                ),
            )
        else:
            num_workers = int(self.num_workers)
        if num_workers < 0:
            raise ValueError("num_workers cannot be negative")
        self.dataloader = DataLoader(
            self.dataset,
            batch_size=self.batch_size_per_gpu,
            num_workers=num_workers,
            pin_memory=True,
            drop_last=True,
            persistent_workers=num_workers > 0,
            collate_fn=functools.partial(
                self.dataset.collate_fn, split_size=self.batch_split
            ),
            sampler=self.data_sampler,
        )
        self.data_iterator = cycle(self.dataloader)


class ThreeDFrontSLatOccludedAmodalSparseFlowMatchingCFGTrainer(
    SLatOccludedAmodalConditioningMixin,
    SLatSurfaceFieldSparseFlowMatchingCFGTrainer,
):

    def __init__(self, *args, **kwargs) -> None:
        if kwargs.get("paired_training_seed") is None:
            raise ValueError(
                "active Shape-SLat training requires paired_training_seed"
            )
        self._slat_occlusion_cumulative_complete = 0
        self._slat_occlusion_cumulative_partial = 0
        self._slat_two_cohort_cumulative = {
            "complete_shared": 0,
            "complete_only": 0,
            "partial": 0,
        }
        super().__init__(*args, **kwargs)

    def _uses_slat_two_cohort(self) -> bool:
        dataset = getattr(self, "dataset", None)
        identity = getattr(dataset, "surface_field_dataset_identity", None)
        return (
            isinstance(identity, Mapping)
            and identity.get("schema_version")
            == "pixal3d_slat_two_cohort_dataset_identity_v1"
        )

    def prepare_dataloader(self, **kwargs):
        if self._uses_slat_two_cohort():
            execution = getattr(self, "slat_occlusion_execution_receipt", None)
            if not isinstance(execution, Mapping):
                raise ValueError("v2 Shape-SLat requires an execution identity")
            sampler_module = importlib.import_module(
                "pixal3d.utils.slat_two_cohort_sampler"
            )
            self.data_sampler = sampler_module.SLatTwoCohortBalancedResumableSampler(
                self.dataset,
                local_batch_size=self.batch_size_per_gpu,
                batch_split=self.batch_split,
                execution_identity_sha256=str(execution["identity_sha256"]),
                shuffle=True,
                seed=20260815,
                drop_last=False,
            )
        else:
            self.data_sampler = SlatOccludedAmodalBalancedResumableSamplerV1(
                self.dataset,
                local_batch_size=self.batch_size_per_gpu,
                batch_split=self.batch_split,
                shuffle=True,
                seed=0,
                drop_last=False,
            )
        if self.num_workers is None or self.num_workers == -1:
            num_workers = max(
                1,
                int(np.ceil((os.cpu_count() - 16) / torch.cuda.device_count())),
            )
        else:
            num_workers = int(self.num_workers)
        if num_workers < 0:
            raise ValueError("num_workers cannot be negative")
        self.dataloader = DataLoader(
            self.dataset,
            batch_size=self.batch_size_per_gpu,
            num_workers=num_workers,
            pin_memory=True,
            drop_last=True,
            persistent_workers=num_workers > 0,
            collate_fn=functools.partial(
                self.dataset.collate_fn, split_size=self.batch_split
            ),
            sampler=self.data_sampler,
        )
        self.data_iterator = cycle(self.dataloader)

    def _active_direct_parameter_snapshot(self):
        """Copy only 60 null vectors and 30 gates for update diagnostics."""
        result = {}
        for name, parameter in self.models["denoiser"].named_parameters():
            if name.endswith(
                (
                    "global_occlusion_null_embedding",
                    "projected_occlusion_null_embedding",
                    "surface_field_gate",
                )
            ):
                result[name] = parameter.detach().float().clone()
        if len(result) != 90:
            raise RuntimeError("active direct parameter inventory must be 90")
        return result

    def run_step(self, data_list):
        """Aggregate active metrics once per optimizer step and log updates."""
        self._slat_occlusion_step_metric_parts = []
        before = self._active_direct_parameter_snapshot()
        step_log = super().run_step(data_list)
        parts = self._slat_occlusion_step_metric_parts
        if len(parts) != len(data_list) or not parts:
            raise RuntimeError(
                "active variant diagnostics must have one part per microbatch"
            )
        aggregate = torch.stack(parts, dim=0).sum(dim=0)
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.all_reduce(
                aggregate,
                op=torch.distributed.ReduceOp.SUM,
            )
        metric_names = (
            ("complete_shared", "complete_only", "partial")
            if self._uses_slat_two_cohort()
            else ("complete", "partial")
        )
        if aggregate.numel() != 2 * len(metric_names):
            raise RuntimeError("active cohort metric vector length differs")
        sums = {name: aggregate[2 * index] for index, name in enumerate(metric_names)}
        counts = {
            name: int(aggregate[2 * index + 1].item())
            for index, name in enumerate(metric_names)
        }
        if sum(counts.values()) != int(self.batch_size):
            raise RuntimeError(
                "active optimizer-step variant count differs from global batch"
            )
        if self._uses_slat_two_cohort():
            for name in metric_names:
                self._slat_two_cohort_cumulative[name] += counts[name]
        else:
            self._slat_occlusion_cumulative_complete += counts["complete"]
            self._slat_occlusion_cumulative_partial += counts["partial"]
        variant_log: dict[str, Any] = {
            "dino_call_count_step": len(parts),
            "naf_call_count_step": len(parts),
            "dino_calls_per_microbatch": 1,
            "naf_calls_per_microbatch": 1,
        }
        for name in metric_names:
            loss_sum = sums[name]
            count = counts[name]
            variant_log[f"{name}_count"] = count
            variant_log[f"{name}_loss_sum"] = float(loss_sum.item())
            variant_log[f"cumulative_{name}"] = (
                self._slat_two_cohort_cumulative[name]
                if self._uses_slat_two_cohort()
                else (
                    self._slat_occlusion_cumulative_complete
                    if name == "complete"
                    else self._slat_occlusion_cumulative_partial
                )
            )
            if count:
                variant_log[f"{name}_loss_mean"] = float(loss_sum.item()) / count
                variant_log[f"{name}_status"] = "VALID"
            else:
                variant_log[f"{name}_status"] = "PENDING_EMPTY_BIN"
        step_log["slat_occlusion_variants"] = variant_log

        families = {
            "global_null": "global_occlusion_null_embedding",
            "projected_null": "projected_occlusion_null_embedding",
            "surface_gate": "surface_field_gate",
        }
        diagnostics = {}
        parameters = dict(self.models["denoiser"].named_parameters())
        for family, suffix in families.items():
            names = sorted(name for name in before if name.endswith(suffix))
            rows = []
            for name in names:
                parameter = parameters[name]
                current = parameter.detach().float()
                gradient = parameter.grad
                rows.append(
                    (
                        float(current.norm().item()),
                        (
                            float(gradient.detach().float().norm().item())
                            if gradient is not None
                            else 0.0
                        ),
                        float((current - before[name]).norm().item()),
                    )
                )
            values = torch.tensor(rows, dtype=torch.float64)
            diagnostics[family] = {
                "norm_mean": float(values[:, 0].mean()),
                "grad_norm_mean": float(values[:, 1].mean()),
                "update_norm_mean": float(values[:, 2].mean()),
                "nonzero_update_blocks": int((values[:, 2] != 0).sum()),
            }
        step_log["slat_occlusion_parameters"] = diagnostics
        self._slat_occlusion_step_metric_parts = []
        return step_log

    def training_losses(
        self,
        x_0: sp.SparseTensor,
        cond=None,
        variant=None,
        cohort=None,
        **kwargs,
    ):
        """Keep token MSE objective; add sample-first variant diagnostics."""
        terms, status = super().training_losses(
            x_0,
            cond=cond,
            variant=variant,
            **kwargs,
        )
        if not isinstance(variant, list) or len(variant) != int(x_0.shape[0]):
            raise ValueError("active batch must carry one variant label per sample")
        per_instance = getattr(self, "_last_mse_per_instance_tensor", None)
        if not isinstance(per_instance, torch.Tensor) or per_instance.shape != (
            len(variant),
        ):
            raise RuntimeError("sample-first loss diagnostics are unavailable")
        status = dict(status)
        if self._uses_slat_two_cohort():
            if not isinstance(cohort, list) or len(cohort) != len(variant):
                raise ValueError("v2 batch must carry one cohort label per sample")
            metric_names = ("complete_shared", "complete_only", "partial")
            labels = cohort
            for label, variant_label in zip(cohort, variant):
                if (label == "partial") != (variant_label == "partial"):
                    raise ValueError("v2 cohort/variant labels disagree")
        else:
            metric_names = ("complete", "partial")
            labels = variant
        local_values = []
        for name in metric_names:
            selected = torch.tensor(
                [value == name for value in labels],
                device=per_instance.device,
                dtype=torch.bool,
            )
            local_values.extend(
                (
                    per_instance[selected].double().sum(),
                    selected.double().sum(),
                )
            )
        metric_parts = getattr(self, "_slat_occlusion_step_metric_parts", None)
        if not isinstance(metric_parts, list):
            raise RuntimeError("active step metric buffer was not initialized")
        metric_parts.append(torch.stack(local_values).detach())
        conditioner = getattr(self, "_image_cond_module", self.image_cond_model)
        if conditioner.last_dino_call_count != 1 or conditioner.last_naf_call_count != 1:
            raise RuntimeError("active conditioner must run once per microbatch")
        null_debug = [
            block.cross_attn._last_occlusion_debug
            for block in self.models["denoiser"].blocks
        ]
        for key in (
            "global_null_norm",
            "projected_null_norm",
            "global_valid_mean",
            "dino_valid_mean",
            "naf_valid_mean",
        ):
            values = [row.get(key) for row in null_debug]
            if values and all(isinstance(value, torch.Tensor) for value in values):
                status[f"slat_occlusion_{key}_mean"] = torch.stack(values).mean()
        surface_debug = [
            block.cross_attn._last_surface_field_debug
            for block in self.models["denoiser"].blocks
        ]
        for key in ("gate", "raw_delta_rms", "gated_delta_rms", "field_rms"):
            values = [row.get(key) for row in surface_debug]
            if values and all(isinstance(value, torch.Tensor) for value in values):
                status[f"slat_occlusion_surface_{key}_mean"] = torch.stack(
                    [value.float() for value in values]
                ).mean()
        debug = getattr(conditioner, "_last_active_debug", {})
        active_mask = debug.get("active_mask")
        if isinstance(active_mask, torch.Tensor):
            status["slat_occlusion_projection_oob_fraction"] = (
                (~active_mask).float().mean()
            )
        dropped = getattr(self, "_last_slat_occlusion_cfg_dropped", None)
        if isinstance(dropped, torch.Tensor):
            status["slat_occlusion_cfg_dropped_count"] = dropped.sum()
        return terms, status
