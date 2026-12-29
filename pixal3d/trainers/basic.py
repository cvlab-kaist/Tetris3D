from abc import abstractmethod
import os
import time
import json
import copy
import tempfile
import hashlib
from functools import partial
from contextlib import nullcontext
from pathlib import Path

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader
from torch.nn.parallel import DistributedDataParallel as DDP
import numpy as np

from tqdm import tqdm
from torchvision import utils

try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False

from .utils import *
from ..utils.general_utils import *
from ..utils.data_utils import (
    DATASET_EXTENSION_RESET_RESUME_POLICY,
    SAMPLER_RESUME_POLICIES,
    STRICT_SAMPLER_RESUME_POLICY,
    ResumableSampler,
    cycle,
    recursive_to_device,
)
from ..utils.dist_utils import *
from ..utils import grad_clip_utils, elastic_utils
from ..utils.storage_guard import (
    BackgroundWriteCoordinator,
    SpatialControlStorageError,
    ensure_min_free_space,
    estimate_tensor_tree_bytes,
    run_rank_zero_call,
)
from ..modules.spatial_control.config import normalize_projection_finetune_policy
from ..inference.atomic_io import (
    atomic_write_bytes_noreplace,
    configured_atomic_file_mode,
    fsync_directory,
    rename_noreplace,
)


def _allows_strict_native_topology_resume(
    dataset,
    *,
    step,
    sampler_resume_policy,
    prefetch_data,
):
    """Recognize the narrow fixed-grid native-resume exception."""
    return (
        step is not None
        and getattr(
            dataset,
            "allows_strict_native_resume_after_topology_migration",
            False,
        )
        is True
        and getattr(dataset, "requires_exact_unprefetched_resume", False)
        is True
        and sampler_resume_policy in {
            STRICT_SAMPLER_RESUME_POLICY,
            DATASET_EXTENSION_RESET_RESUME_POLICY,
        }
        and prefetch_data is False
    )


def _atomic_torch_save_noreplace(payload, destination):
    """Serialize to a task-owned inode, then publish without replacement."""
    output = Path(destination)
    output.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{output.name}.",
        suffix=".tmp",
        dir=output.parent,
    )
    temporary = Path(temporary_name)
    try:
        try:
            os.fchmod(descriptor, configured_atomic_file_mode(0o600))
        finally:
            os.close(descriptor)
        torch.save(payload, temporary)
        with temporary.open("rb") as handle:
            os.fsync(handle.fileno())
        rename_noreplace(temporary, output)
        fsync_directory(output.parent)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def _conditionwise_cfg_log_events(log_entries):
    """Return exact per-step CFG records for status and W&B publication."""
    events = []
    for step, log in log_entries:
        record = log.get('conditionwise_cfg')
        if record is None:
            continue
        if not isinstance(record, dict):
            raise RuntimeError('condition-wise CFG log record must be a mapping')
        events.append((int(step), copy.deepcopy(record)))
    return events


def _status_log_value(log):
    """Preserve categorical states and CFG counters in status JSON."""
    exact_conditionwise = copy.deepcopy(log.get('conditionwise_cfg'))
    value = dict_foreach(
        copy.deepcopy(log),
        lambda child: child if isinstance(child, str) else float(child),
    )
    if exact_conditionwise is not None:
        value['conditionwise_cfg'] = exact_conditionwise
    return value


def _log_leaf_is_nan(value):
    """Treat categorical audit states as valid, non-NaN log leaves."""
    if isinstance(value, str):
        return False
    try:
        return bool(np.isnan(value))
    except (TypeError, ValueError):
        return False


def _reduce_log_leaves(values):
    """Average numeric metrics and retain the latest categorical state."""
    if all(isinstance(value, str) for value in values):
        return values[-1]
    if any(isinstance(value, str) for value in values):
        raise RuntimeError('log leaf changed numeric/categorical type')
    return np.mean(values)


class BasicTrainer:
    """Trainer for basic training loop."""
    def __init__(self,
        models,
        dataset,
        *,
        output_dir,
        load_dir,
        step,
        max_steps,
        batch_size=None,
        batch_size_per_gpu=None,
        batch_split=None,
        optimizer={},
        lr_scheduler=None,
        elastic=None,
        grad_clip=None,
        ema_rate=0.9999,
        fp16_mode=None,
        mix_precision_mode='inflat_all',
        mix_precision_dtype='float16',
        fp16_scale_growth=1e-3,
        parallel_mode='ddp',
        finetune_ckpt=None,
        finetune_policy=None,
        log_param_stats=False,
        prefetch_data=True,
        sampler_resume_policy=STRICT_SAMPLER_RESUME_POLICY,
        snapshot_batch_size=4,
        snapshot_num_samples=64,
        num_workers=None,
        emit_spatial_inference_receipts=False,
        spatial_parent_receipts=None,
        occluded_amodal_launch_binding=None,
        paired_wandb_identity=None,
        paired_wandb_audit_mode=False,
        slat_occlusion_execution_receipt=None,
        slat_occlusion_wandb_identity=None,
        debug=False,
        i_print=1000,
        i_log=500,
        i_sample=10000,
        i_save=10000,
        checkpoint_keep_last=None,
        i_ddpcheck=10000,
        wandb_run=None,
        **kwargs
    ):
        assert batch_size is not None or batch_size_per_gpu is not None, 'Either batch_size or batch_size_per_gpu must be specified.'

        self.models = models
        self.dataset = dataset
        active_dataset_identity = getattr(
            dataset, 'surface_field_dataset_identity', None
        )
        is_slat_occluded_amodal = (
            isinstance(active_dataset_identity, dict)
            and active_dataset_identity.get('schema_version') in {
                'pixal3d_slat_occluded_amodal_dataset_identity_v1',
                'pixal3d_slat_two_cohort_dataset_identity_v1',
            }
        )
        self.slat_occlusion_execution_receipt = copy.deepcopy(
            slat_occlusion_execution_receipt
        )
        if self.slat_occlusion_execution_receipt is not None:
            from ..utils.slat_occluded_amodal_execution import (
                validate_execution_binding,
            )

            self.slat_occlusion_execution_receipt = (
                validate_execution_binding(
                    self.slat_occlusion_execution_receipt
                )
            )
        if is_slat_occluded_amodal and self.slat_occlusion_execution_receipt is None:
            raise ValueError(
                'active Shape-SLat trainer requires an execution receipt'
            )
        if not is_slat_occluded_amodal and (
            self.slat_occlusion_execution_receipt is not None
        ):
            raise ValueError(
                'Shape-SLat execution receipt supplied to another dataset'
            )
        self.slat_occlusion_wandb_identity = copy.deepcopy(
            slat_occlusion_wandb_identity
        )
        if self.slat_occlusion_wandb_identity is not None:
            from ..utils.slat_occluded_amodal_execution import (
                validate_wandb_identity,
            )

            self.slat_occlusion_wandb_identity = validate_wandb_identity(
                self.slat_occlusion_wandb_identity
            )
        if not is_slat_occluded_amodal and (
            self.slat_occlusion_wandb_identity is not None
        ):
            raise ValueError(
                'Shape-SLat W&B identity supplied to another dataset'
            )
        if not isinstance(paired_wandb_audit_mode, bool):
            raise ValueError('paired_wandb_audit_mode must be bool')
        self.paired_wandb_audit_mode = paired_wandb_audit_mode
        self.paired_wandb_identity = copy.deepcopy(paired_wandb_identity)
        is_complete_partial = callable(
            getattr(dataset, 'build_consumption_receipt', None)
        )
        if self.paired_wandb_identity is not None:
            from ..utils.fixed_grid_complete_partial_provenance import (
                validate_paired_wandb_identity,
            )

            self.paired_wandb_identity = validate_paired_wandb_identity(
                self.paired_wandb_identity
            )
        if (
            is_complete_partial
            and self.paired_wandb_identity is None
            and not self.paired_wandb_audit_mode
        ):
            raise ValueError(
                'paired production trainer requires sealed W&B identity; '
                'offline smoke must set paired_wandb_audit_mode=true'
            )
        if not is_complete_partial and self.paired_wandb_identity is not None:
            raise ValueError(
                'paired W&B identity was supplied to a non-paired dataset'
            )
        self.batch_split = batch_split if batch_split is not None else 1
        self.max_steps = max_steps
        self.debug = debug
        self.optimizer_config = optimizer
        self.lr_scheduler_config = lr_scheduler
        self.elastic_controller_config = elastic
        self.grad_clip = grad_clip
        self.ema_rate = [ema_rate] if isinstance(ema_rate, float) else ema_rate
        if fp16_mode is not None:
            mix_precision_dtype = 'float16'
            mix_precision_mode = fp16_mode
        self.mix_precision_mode = mix_precision_mode
        self.mix_precision_dtype = str_to_dtype(mix_precision_dtype)
        self.fp16_scale_growth = fp16_scale_growth
        self.parallel_mode = parallel_mode
        self.projection_finetune_policy = normalize_projection_finetune_policy(
            finetune_policy
        )
        if (
            self.projection_finetune_policy.topology_migration_mode != "none"
        ):
            if step is not None and not _allows_strict_native_topology_resume(
                dataset,
                step=step,
                sampler_resume_policy=sampler_resume_policy,
                prefetch_data=prefetch_data,
            ):
                raise ValueError(
                    "topology migration is finetune-only; do not resolve a "
                    "resume step (the optimizer and training step must restart)"
                )
            if finetune_ckpt is None:
                raise ValueError(
                    "topology migration requires finetune_ckpt model weights"
                )
        self.log_param_stats = log_param_stats
        self.prefetch_data = prefetch_data
        if sampler_resume_policy not in SAMPLER_RESUME_POLICIES:
            raise ValueError(
                "sampler_resume_policy must be one of "
                f"{sorted(SAMPLER_RESUME_POLICIES)}, got "
                f"{sampler_resume_policy!r}"
            )
        self.sampler_resume_policy = sampler_resume_policy
        self.dataset_extension_resume_history = []
        self._pending_dataset_extension_resume_receipt = None
        if self.prefetch_data and bool(
            getattr(dataset, "requires_exact_unprefetched_resume", False)
        ):
            raise ValueError(
                "this dataset requires prefetch_data=false for exact resume"
            )
        self.snapshot_batch_size = snapshot_batch_size
        self.snapshot_num_samples = snapshot_num_samples
        self.num_workers = num_workers
        self.emit_spatial_inference_receipts = bool(
            emit_spatial_inference_receipts
        )
        self.spatial_parent_receipts = copy.deepcopy(
            spatial_parent_receipts or {}
        )
        self.occluded_amodal_launch_binding = copy.deepcopy(
            occluded_amodal_launch_binding
        )
        self.log = []
        if self.prefetch_data:
            self._data_prefetched = None

        self.output_dir = output_dir
        self.checkpoint_provenance = {
            'load_dir': load_dir,
            'requested_step': step,
            'finetune_ckpt': copy.deepcopy(finetune_ckpt),
        }
        from datetime import datetime
        self._log_file = os.path.join(self.output_dir, f'log_{datetime.now().strftime("%Y%m%d_%H%M%S")}.txt')
        self.i_print = i_print
        self.i_log = i_log
        self.i_sample = i_sample
        if isinstance(i_save, bool) or int(i_save) == 0 or int(i_save) < -1:
            raise ValueError('i_save must be -1 (disabled) or a positive interval')
        self.i_save = i_save
        if checkpoint_keep_last is not None and (
            isinstance(checkpoint_keep_last, bool)
            or not isinstance(checkpoint_keep_last, int)
            or checkpoint_keep_last <= 0
        ):
            raise ValueError("checkpoint_keep_last must be null or positive int")
        self.checkpoint_keep_last = checkpoint_keep_last
        self.i_ddpcheck = i_ddpcheck

        if dist.is_initialized():
            self.world_size = dist.get_world_size()
            self.rank = dist.get_rank()
            self.local_rank = dist.get_rank() % torch.cuda.device_count()
            self.is_master = self.rank == 0
        else:
            self.world_size = 1
            self.rank = 0
            self.local_rank = 0
            self.is_master = True

        self._checkpoint_writer = BackgroundWriteCoordinator()
        self._checkpoint_sync_active = False

        self.batch_size = batch_size if batch_size_per_gpu is None else batch_size_per_gpu * self.world_size
        self.batch_size_per_gpu = batch_size_per_gpu if batch_size_per_gpu is not None else batch_size // self.world_size
        assert self.batch_size % self.world_size == 0, 'Batch size must be divisible by the number of GPUs.'
        assert self.batch_size_per_gpu % self.batch_split == 0, 'Batch size per GPU must be divisible by batch split.'

        self.init_models_and_more(**kwargs)
        self.prepare_dataloader(**kwargs)

        def initialize_output_directory():
            ensure_min_free_space(self.output_dir)
            os.makedirs(os.path.join(self.output_dir, 'ckpts'), exist_ok=True)
            os.makedirs(os.path.join(self.output_dir, 'samples'), exist_ok=True)
            return True

        run_rank_zero_call(
            initialize_output_directory,
            context='trainer output-directory initialization',
        )
        self._spatial_training_start_identity = None
        if self.emit_spatial_inference_receipts:
            from ..inference.checkpoint import capture_spatial_training_identity

            self._spatial_training_start_identity = run_rank_zero_call(
                lambda: capture_spatial_training_identity(
                    repository_root=Path(__file__).resolve().parents[2],
                    resolved_config_path=(
                        Path(self.output_dir) / 'config_resolved.json'
                    ),
                    model_names=list(self.models),
                    ema_rates=list(self.ema_rate),
                    checkpoint_provenance=self.checkpoint_provenance,
                    parent_receipt_paths=self.spatial_parent_receipts,
                ),
                context='spatial training-start identity capture',
            )

        self.step = 0
        if load_dir is not None and step is not None:
            self.load(load_dir, step)
        elif finetune_ckpt is not None:
            if self.occluded_amodal_launch_binding is not None:
                from ..utils.occluded_amodal_training_provenance import (
                    validate_occluded_amodal_launch_binding_current,
                )

                run_rank_zero_call(
                    lambda: validate_occluded_amodal_launch_binding_current(
                        self.occluded_amodal_launch_binding
                    ),
                    context="occluded-amodal pre-load provenance validation",
                )
            self.finetune_from(
                finetune_ckpt,
                projection_policy=self.projection_finetune_policy,
            )
            if self.occluded_amodal_launch_binding is not None:
                run_rank_zero_call(
                    lambda: validate_occluded_amodal_launch_binding_current(
                        self.occluded_amodal_launch_binding,
                        verify_checkpoint=False,
                    ),
                    context="occluded-amodal post-load provenance validation",
                )

        if self._spatial_training_start_identity is not None:
            from ..inference.checkpoint import (
                validate_spatial_training_parent_lineage_current,
            )

            run_rank_zero_call(
                lambda: validate_spatial_training_parent_lineage_current(
                    self._spatial_training_start_identity
                ),
                context='spatial post-load parent-lineage validation',
            )
            if (
                self.is_master
                and not self._spatial_training_start_identity[
                    'training_lineage'
                ]['verified']
            ):
                print(
                    '\033[93m[WARN] Spatial checkpoint parent lineage is not '
                    'trainer-verified; emitted receipts will remain development-'
                    'only until a trainer-grade parent receipt is supplied.\033[0m'
                )
        if self.is_master:
            self.writer = None
            self.wandb_run = wandb_run
            if self.wandb_run is not None:
                print(f'Wandb logging enabled: {self.wandb_run.url}')

        if self.parallel_mode == 'ddp' and self.world_size > 1:
            self.check_ddp()

        if self.is_master:
            print('\n\nTrainer initialized.')
            print(self)

    def __str__(self):
        lines = []
        lines.append(self.__class__.__name__)
        lines.append(f'  - Models:')
        for name, model in self.models.items():
            lines.append(f'    - {name}: {model.__class__.__name__}')
        lines.append(f'  - Dataset: {indent(str(self.dataset), 2)}')
        lines.append(f'  - Dataloader:')
        lines.append(f'    - Sampler: {self.dataloader.sampler.__class__.__name__}')
        lines.append(f'    - Num workers: {self.dataloader.num_workers}')
        lines.append(f'  - Number of steps: {self.max_steps}')
        lines.append(f'  - Number of GPUs: {self.world_size}')
        lines.append(f'  - Batch size: {self.batch_size}')
        lines.append(f'  - Batch size per GPU: {self.batch_size_per_gpu}')
        lines.append(f'  - Batch split: {self.batch_split}')
        lines.append(f'  - Optimizer: {self.optimizer.__class__.__name__}')
        lines.append(f'  - Learning rate: {self.optimizer.param_groups[0]["lr"]}')
        if self.lr_scheduler_config is not None:
            lines.append(f'  - LR scheduler: {self.lr_scheduler.__class__.__name__}')
        if self.elastic_controller_config is not None:
            lines.append(f'  - Elastic memory: {indent(str(self.elastic_controller), 2)}')
        if self.grad_clip is not None:
            lines.append(f'  - Gradient clip: {indent(str(self.grad_clip), 2)}')
        lines.append(f'  - EMA rate: {self.ema_rate}')
        lines.append(f'  - Mixed precision dtype: {self.mix_precision_dtype}')
        lines.append(f'  - Mixed precision mode: {self.mix_precision_mode}')
        if self.mix_precision_mode == 'amp' and self.mix_precision_dtype == torch.float16:
            lines.append(f'  - FP16 scale growth: {self.fp16_scale_growth}')
        lines.append(f'  - Parallel mode: {self.parallel_mode}')
        return '\n'.join(lines)

    @property
    def device(self):
        for _, model in self.models.items():
            if hasattr(model, 'device'):
                return model.device
        return next(list(self.models.values())[0].parameters()).device

    def init_models_and_more(self, **kwargs):
        """
        Initialize models and more.
        """
        if self.world_size > 1:
            self.training_models = {
                name: DDP(
                    model,
                    device_ids=[self.local_rank],
                    output_device=self.local_rank,
                    bucket_cap_mb=128,
                    find_unused_parameters=False
                )
                for name, model in self.models.items()
            }
        else:
            self.training_models = self.models

        self.model_params = sum(
            [[p for p in model.parameters() if p.requires_grad] for model in self.models.values()]
        , [])
        if self.mix_precision_mode == 'amp':
            self.master_params = self.model_params
            if self.mix_precision_dtype == torch.float16:
                self.scaler = torch.GradScaler()
        elif self.mix_precision_mode == 'inflat_all':
            self.master_params = make_master_params(self.model_params)
            if self.mix_precision_dtype == torch.float16:
                self.log_scale = 20.0
        elif self.mix_precision_mode is None:
            self.master_params = self.model_params
        else:
            raise NotImplementedError(f'Mix precision mode {self.mix_precision_mode} is not implemented.')

        if self.is_master:
            self.ema_params = [copy.deepcopy(self.master_params) for _ in self.ema_rate]

        if hasattr(torch.optim, self.optimizer_config['name']):
            self.optimizer = getattr(torch.optim, self.optimizer_config['name'])(self.master_params, **self.optimizer_config['args'])
        else:
            self.optimizer = globals()[self.optimizer_config['name']](self.master_params, **self.optimizer_config['args'])

        if self.lr_scheduler_config is not None:
            if hasattr(torch.optim.lr_scheduler, self.lr_scheduler_config['name']):
                self.lr_scheduler = getattr(torch.optim.lr_scheduler, self.lr_scheduler_config['name'])(self.optimizer, **self.lr_scheduler_config['args'])
            else:
                self.lr_scheduler = globals()[self.lr_scheduler_config['name']](self.optimizer, **self.lr_scheduler_config['args'])
        else:
            print(f"[INFO] No learning rate scheduler used.")


        if self.elastic_controller_config is not None:
            assert any([isinstance(model, (elastic_utils.ElasticModule, elastic_utils.ElasticModuleMixin)) for model in self.models.values()]), \
                'No elastic module found in models, please inherit from ElasticModule or ElasticModuleMixin'
            self.elastic_controller = getattr(elastic_utils, self.elastic_controller_config['name'])(**self.elastic_controller_config['args'])
            for model in self.models.values():
                if isinstance(model, (elastic_utils.ElasticModule, elastic_utils.ElasticModuleMixin)):
                    model.register_memory_controller(self.elastic_controller)

        if self.grad_clip is not None:
            if isinstance(self.grad_clip, (float, int)):
                self.grad_clip = float(self.grad_clip)
            else:
                self.grad_clip = getattr(grad_clip_utils, self.grad_clip['name'])(**self.grad_clip['args'])

    def prepare_dataloader(self, **kwargs):
        """
        Prepare dataloader.
        """
        self.data_sampler = ResumableSampler(
            self.dataset,
            shuffle=True,
            resume_policy=self.sampler_resume_policy,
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
            persistent_workers=num_workers > 0,
            collate_fn=self.dataset.collate_fn if hasattr(self.dataset, 'collate_fn') else None,
            sampler=self.data_sampler,
        )
        self.data_iterator = cycle(self.dataloader)

    def _master_params_to_state_dicts(self, master_params):
        """
        Convert master params to dict of state_dicts.
        """
        if self.mix_precision_mode == 'inflat_all':
            master_params = unflatten_master_params(self.model_params, master_params)
        state_dicts = {name: model.state_dict() for name, model in self.models.items()}
        master_params_names = sum(
            [[(name, n) for n, p in model.named_parameters() if p.requires_grad] for name, model in self.models.items()]
        , [])
        for i, (model_name, param_name) in enumerate(master_params_names):
            state_dicts[model_name][param_name] = master_params[i]
        return state_dicts

    def _state_dicts_to_master_params(self, master_params, state_dicts):
        """
        Convert a state_dict to master params.
        """
        master_params_names = sum(
            [[(name, n) for n, p in model.named_parameters() if p.requires_grad] for name, model in self.models.items()]
        , [])
        params = [state_dicts[name][param_name] for name, param_name in master_params_names]
        if self.mix_precision_mode == 'inflat_all':
            model_params_to_master_params(params, master_params)
        else:
            for i, param in enumerate(params):
                master_params[i].data.copy_(param.data)

    def _validate_paired_training_rng_resume(self, misc_ckpt):
        """Fail closed when a resume changes the paired RNG contract."""
        current_rng_identity = getattr(
            self, 'paired_training_rng_identity', None
        )
        saved_rng_identity = misc_ckpt.get('paired_training_rng')
        if current_rng_identity != saved_rng_identity:
            raise RuntimeError(
                'Paired training RNG resume identity mismatch: '
                f'checkpoint={saved_rng_identity}, current={current_rng_identity}'
            )

    def _validate_paired_wandb_resume(self, misc_ckpt):
        """Reject W&B lineage substitution before model/optimizer mutation."""
        dataset = self._complete_partial_dataset()
        current = getattr(self, 'paired_wandb_identity', None)
        saved = misc_ckpt.get('fixed_grid_complete_partial_wandb_identity')
        if dataset is None:
            if saved is not None:
                raise RuntimeError(
                    'checkpoint has paired W&B identity but dataset is not paired'
                )
            return
        if current is None:
            if getattr(self, 'paired_wandb_audit_mode', False) and saved is None:
                return
            raise RuntimeError(
                'paired native resume lacks the current sealed W&B identity'
            )
        from ..utils.fixed_grid_complete_partial_provenance import (
            validate_paired_wandb_identity,
        )

        current = validate_paired_wandb_identity(current)
        if not isinstance(saved, dict):
            raise RuntimeError(
                'paired checkpoint lacks its original W&B identity'
            )
        saved = validate_paired_wandb_identity(saved)
        if saved != current:
            raise RuntimeError(
                'paired checkpoint W&B identity differs from current original'
            )

    def _validate_slat_execution_resume(self, misc_ckpt):
        """Reject runtime/hardware substitution before checkpoint mutation."""
        current = getattr(self, 'slat_occlusion_execution_receipt', None)
        saved = misc_ckpt.get('slat_occlusion_execution_receipt')
        if current is None:
            if saved is not None:
                raise RuntimeError(
                    'checkpoint has active Shape-SLat execution receipt but '
                    'current trainer does not'
                )
            return
        from ..utils.slat_occluded_amodal_execution import (
            validate_execution_binding,
        )

        current = validate_execution_binding(current)
        if not isinstance(saved, dict):
            raise RuntimeError(
                'active Shape-SLat checkpoint lacks execution receipt'
            )
        saved = validate_execution_binding(saved)
        if saved != current:
            raise RuntimeError(
                'active Shape-SLat checkpoint execution receipt differs'
            )

    def _validate_slat_wandb_resume(self, misc_ckpt):
        current = getattr(self, 'slat_occlusion_wandb_identity', None)
        saved = misc_ckpt.get('slat_occlusion_wandb_identity')
        if current is None:
            if saved is not None:
                raise RuntimeError(
                    'active checkpoint has W&B identity but current run does not'
                )
            return
        from ..utils.slat_occluded_amodal_execution import (
            validate_wandb_identity,
        )

        current = validate_wandb_identity(current)
        if not isinstance(saved, dict) or (
            validate_wandb_identity(saved) != current
        ):
            raise RuntimeError('active checkpoint W&B identity differs')

    def _validate_data_sampler_resume_identity(self, sampler_state):
        """Validate strict sampler identity without breaking legacy samplers."""
        validate = getattr(
            self.data_sampler,
            'validate_state_dict_identity',
            None,
        )
        if callable(validate):
            validate(sampler_state)
            return
        if getattr(
            getattr(self, 'dataset', None),
            'requires_exact_unprefetched_resume',
            False,
        ):
            raise RuntimeError(
                'exact-resume dataset requires a sampler identity validator'
            )

    def _prepare_data_sampler_checkpoint_load(self, misc_ckpt):
        """Validate sampler state and return whether its cursor should load.

        Normal and already-migrated resumes remain exact.  Only the explicit
        ``dataset_extension_reset_v1`` policy may accept a changed dataset,
        and only when the active dataset proves that all old corpora are
        unchanged.  Model, EMA, optimizer, scaler, scheduler, elastic state,
        and global step are unaffected by this decision.
        """
        sampler_state = misc_ckpt.get('data_sampler')
        if not isinstance(sampler_state, dict):
            raise RuntimeError('checkpoint lacks a valid data_sampler state')
        saved_history = misc_ckpt.get(
            'dataset_extension_resume_history', []
        )
        if not isinstance(saved_history, list) or not all(
            isinstance(row, dict) for row in saved_history
        ):
            raise RuntimeError(
                'checkpoint dataset-extension resume history is invalid'
            )

        saved_identity = sampler_state.get('resume_identity')
        resume_identity = getattr(
            self.data_sampler, 'resume_identity', None
        )
        if not callable(resume_identity):
            self._validate_data_sampler_resume_identity(sampler_state)
            self.dataset_extension_resume_history = copy.deepcopy(
                saved_history
            )
            return True
        current_identity = resume_identity()
        if saved_identity == current_identity:
            self._validate_data_sampler_resume_identity(sampler_state)
            self.dataset_extension_resume_history = copy.deepcopy(
                saved_history
            )
            return True

        if (
            self.sampler_resume_policy
            != DATASET_EXTENSION_RESET_RESUME_POLICY
        ):
            self._validate_data_sampler_resume_identity(sampler_state)
            raise RuntimeError('unreachable sampler resume validation state')
        if not isinstance(saved_identity, dict) or not isinstance(
            current_identity, dict
        ):
            raise RuntimeError(
                'dataset-extension resume requires sampler identities'
            )

        variable_fields = {'dataset', 'dataset_length'}
        saved_fixed = {
            key: value
            for key, value in saved_identity.items()
            if key not in variable_fields
        }
        current_fixed = {
            key: value
            for key, value in current_identity.items()
            if key not in variable_fields
        }
        if saved_fixed != current_fixed:
            raise RuntimeError(
                'dataset-extension resume changed sampler/batch topology'
            )
        validator = getattr(
            self.dataset, 'validate_dataset_extension_resume', None
        )
        if not callable(validator):
            raise RuntimeError(
                'active dataset does not authorize dataset-extension resume'
            )
        receipt = validator(
            saved_identity.get('dataset'),
            current_identity.get('dataset'),
        )
        if not isinstance(receipt, dict):
            raise RuntimeError(
                'dataset-extension validator did not return a receipt'
            )
        receipt = {
            **copy.deepcopy(receipt),
            'parent_checkpoint_step': int(misc_ckpt.get('step')),
            'discarded_sampler_epoch': int(sampler_state.get('epoch')),
            'discarded_sampler_idx_per_rank': int(sampler_state.get('idx')),
            'discarded_sampler_global_cursor': int(
                sampler_state.get('global_cursor', 0)
            ),
        }
        self.dataset_extension_resume_history = [
            *copy.deepcopy(saved_history),
            receipt,
        ]
        self._pending_dataset_extension_resume_receipt = copy.deepcopy(
            receipt
        )
        self.data_sampler.epoch = 0
        self.data_sampler.idx = 0
        if self.is_master:
            print(
                '\n[DATASET-EXTENSION-RESUME] authorized model/EMA/optimizer/'
                'step restore; reset only sampler epoch/cursor; added_corpora='
                + ','.join(receipt.get('added_corpora', [])),
                flush=True,
            )
        return False

    def _report_dataset_extension_resume_complete(self):
        """Report success only after every native non-sampler state loaded."""
        receipt = self._pending_dataset_extension_resume_receipt
        if receipt is None:
            return
        if self.is_master:
            print(
                "\n[DATASET-EXTENSION-RESUME][COMPLETE] model/EMA/optimizer/"
                f"step={self.step} restored; sampler starts at epoch=0,cursor=0",
                flush=True,
            )
        self._pending_dataset_extension_resume_receipt = None

    def _complete_partial_dataset(self):
        """Return the opt-in paired dataset without coupling legacy trainers."""
        dataset = getattr(self, 'dataset', None)
        if callable(getattr(dataset, 'build_consumption_receipt', None)):
            return dataset
        return None

    def _reconstruct_complete_partial_consumption(self, sampler_state):
        """Build DDP-global 50:50 evidence from one immutable sampler state."""
        dataset = self._complete_partial_dataset()
        if dataset is None:
            return None
        if not isinstance(sampler_state, dict):
            raise RuntimeError('paired consumption requires sampler state')
        epoch = sampler_state.get('epoch')
        idx = sampler_state.get('idx')
        return dataset.build_consumption_receipt(
            sampler_epoch=epoch,
            idx_per_rank=idx,
        )

    def _all_rank_complete_partial_identity(self, value, *, context):
        """Fail synchronously when ranks derive different immutable metadata."""
        from ..utils.fixed_grid_complete_partial import canonical_sha256

        digest = canonical_sha256(value)
        if self.world_size > 1:
            gathered = [None for _ in range(self.world_size)]
            dist.all_gather_object(gathered, digest)
            if any(item != digest for item in gathered):
                raise RuntimeError(
                    f'{context} differs across ranks: {gathered!r}'
                )
        return digest

    def _prepare_complete_partial_checkpoint_consumption(self):
        dataset = self._complete_partial_dataset()
        if dataset is None:
            self._pending_complete_partial_consumption = None
            return
        sampler_state = self.data_sampler.state_dict()
        state_identity = {
            'epoch': sampler_state.get('epoch'),
            'idx': sampler_state.get('idx'),
            'resume_identity': sampler_state.get('resume_identity'),
        }
        self._all_rank_complete_partial_identity(
            state_identity,
            context='paired sampler checkpoint state',
        )
        receipt = self._reconstruct_complete_partial_consumption(
            sampler_state
        )
        self._all_rank_complete_partial_identity(
            receipt,
            context='paired checkpoint consumption',
        )
        running_complete = getattr(
            self, '_complete_partial_global_complete_count', None
        )
        running_partial = getattr(
            self, '_complete_partial_global_partial_count', None
        )
        if running_complete is not None and (
            running_complete != receipt['global_complete_count']
            or running_partial != receipt['global_partial_count']
        ):
            raise RuntimeError(
                'paired running counts differ from sealed sampler plan: '
                f'running={running_complete}:{running_partial}, '
                f"plan={receipt['global_complete_count']}:"
                f"{receipt['global_partial_count']}"
            )
        self._pending_complete_partial_consumption = copy.deepcopy(receipt)

    def _validate_complete_partial_consumption_resume(self, misc_ckpt):
        """Validate saved next-16 order before any model/optimizer mutation."""
        dataset = self._complete_partial_dataset()
        saved = misc_ckpt.get('fixed_grid_complete_partial_consumption')
        if dataset is None:
            if saved is not None:
                raise RuntimeError(
                    'checkpoint has paired consumption but dataset does not'
                )
            return
        if not isinstance(saved, dict):
            raise RuntimeError(
                'paired checkpoint lacks global consumption receipt'
            )
        expected = self._reconstruct_complete_partial_consumption(
            misc_ckpt.get('data_sampler')
        )
        if saved != expected:
            raise RuntimeError(
                'paired checkpoint consumption/next-global-batch mismatch'
            )
        self._all_rank_complete_partial_identity(
            expected,
            context='paired resume consumption',
        )
        self._complete_partial_global_complete_count = expected[
            'global_complete_count'
        ]
        self._complete_partial_global_partial_count = expected[
            'global_partial_count'
        ]

    def _validate_conditionwise_cfg_resume(self, misc_ckpt):
        """Reject semantic CFG drift before any model/optimizer/RNG mutation."""
        current = getattr(self, 'conditionwise_cfg_identity', None)
        saved = misc_ckpt.get('conditionwise_cfg_identity')
        if current is None:
            if saved is not None:
                raise RuntimeError(
                    'checkpoint uses all-condition CFG but current run does not'
                )
            return
        if not isinstance(saved, dict) or saved != current:
            raise RuntimeError('condition-wise CFG checkpoint identity differs')

    def _prepare_native_model_checkpoint(self, name, state, *, is_ema=False):
        """Identity by default; opt-in successors may extend a sealed schema."""
        return state

    def _prepare_native_misc_checkpoint(self, state):
        """Identity by default; never implicitly reset optimizer state."""
        return state

    def load(self, load_dir, step=0):
        """
        Load a checkpoint.
        Should be called by all processes.
        """
        if self.is_master:
            print(f'\nLoading checkpoint from step {step}...', end='')

        def load_checkpoint_file(path, *, map_location, weights_only):
            if getattr(self, "_native_ss_local_mmap", False):
                return torch.load(path, map_location=map_location, weights_only=weights_only, mmap=True)
            return torch.load(read_file_dist(path), map_location=map_location, weights_only=weights_only)

        misc_ckpt = load_checkpoint_file(
            os.path.join(load_dir, 'ckpts', f'misc_step{step:07d}.pt'),
            map_location=torch.device('cpu'),
            weights_only=False,
        )
        misc_ckpt = self._prepare_native_misc_checkpoint(misc_ckpt)
        self._validate_conditionwise_cfg_resume(misc_ckpt)
        self._validate_paired_wandb_resume(misc_ckpt)
        self._validate_slat_execution_resume(misc_ckpt)
        self._validate_slat_wandb_resume(misc_ckpt)
        self._validate_paired_training_rng_resume(misc_ckpt)
        load_sampler_state = self._prepare_data_sampler_checkpoint_load(
            misc_ckpt
        )
        self._validate_complete_partial_consumption_resume(misc_ckpt)

        model_ckpts = {}
        for name, model in self.models.items():
            model_ckpt = load_checkpoint_file(
                os.path.join(load_dir, 'ckpts', f'{name}_step{step:07d}.pt'),
                map_location=self.device, weights_only=True,
            )
            model_ckpt = self._prepare_native_model_checkpoint(name, model_ckpt)
            model_ckpts[name] = model_ckpt
            model.load_state_dict(model_ckpt)
        self._state_dicts_to_master_params(self.master_params, model_ckpts)
        del model_ckpts

        if self.is_master:
            for i, ema_rate in enumerate(self.ema_rate):
                ema_ckpts = {}
                for name, model in self.models.items():
                    ema_ckpt = torch.load(os.path.join(load_dir, 'ckpts', f'{name}_ema{ema_rate}_step{step:07d}.pt'), map_location=self.device, weights_only=True)
                    ema_ckpt = self._prepare_native_model_checkpoint(name, ema_ckpt, is_ema=True)
                    ema_ckpts[name] = ema_ckpt
                self._state_dicts_to_master_params(self.ema_params[i], ema_ckpts)
                del ema_ckpts

        self.optimizer.load_state_dict(misc_ckpt['optimizer'])
        self.step = misc_ckpt['step']
        if load_sampler_state:
            self.data_sampler.load_state_dict(misc_ckpt['data_sampler'])
        if self.mix_precision_mode == 'amp' and self.mix_precision_dtype == torch.float16:
            self.scaler.load_state_dict(misc_ckpt['scaler'])
        elif self.mix_precision_mode == 'inflat_all' and self.mix_precision_dtype == torch.float16:
            self.log_scale = misc_ckpt['log_scale']
        if self.lr_scheduler_config is not None:
            self.lr_scheduler.load_state_dict(misc_ckpt['lr_scheduler'])
        if self.elastic_controller_config is not None:
            self.elastic_controller.load_state_dict(misc_ckpt['elastic_controller'])
        if self.grad_clip is not None and not isinstance(self.grad_clip, float):
            self.grad_clip.load_state_dict(misc_ckpt['grad_clip'])
        del misc_ckpt
        self._report_dataset_extension_resume_complete()

        if self.world_size > 1:
            dist.barrier()
        if self.is_master:
            print(' Done.')

        if self.world_size > 1:
            self.check_ddp()

    def save(self, non_blocking=True):
        """
        Save a checkpoint.
        Should be called only by the rank 0 process.
        """
        assert self.is_master, 'save() should be called only by the rank 0 process.'
        checkpoint_step = int(self.step)
        print(f'\nSaving checkpoint at step {checkpoint_step}...', end='')
        emit_spatial_receipts = bool(
            getattr(self, 'emit_spatial_inference_receipts', False)
        )
        surface_field_dataset_identity = getattr(
            self, 'surface_field_dataset_identity', None
        )
        surface_field_model_semantics = None
        surface_field_model_semantics_sha = None

        artifacts = []
        model_ckpts = self._master_params_to_state_dicts(self.master_params)
        for name, model_ckpt in model_ckpts.items():
            model_ckpt = {k: v.cpu() for k, v in model_ckpt.items()}
            checkpoint_path = os.path.join(
                self.output_dir, 'ckpts', f'{name}_step{checkpoint_step:07d}.pt'
            )
            artifacts.append((model_ckpt, checkpoint_path))

        for i, ema_rate in enumerate(self.ema_rate):
            ema_ckpts = self._master_params_to_state_dicts(self.ema_params[i])
            for name, ema_ckpt in ema_ckpts.items():
                ema_ckpt = {k: v.cpu() for k, v in ema_ckpt.items()}
                ema_path = os.path.join(
                    self.output_dir,
                    'ckpts',
                    f'{name}_ema{ema_rate}_step{checkpoint_step:07d}.pt',
                )
                artifacts.append((ema_ckpt, ema_path))

        misc_ckpt = {
            'optimizer': self.optimizer.state_dict(),
            'step': checkpoint_step,
            'data_sampler': self.data_sampler.state_dict(),
        }
        if self.dataset_extension_resume_history:
            misc_ckpt['dataset_extension_resume_history'] = copy.deepcopy(
                self.dataset_extension_resume_history
            )
        conditionwise_cfg_identity = getattr(
            self, 'conditionwise_cfg_identity', None
        )
        if conditionwise_cfg_identity is not None:
            misc_ckpt['conditionwise_cfg_identity'] = copy.deepcopy(
                conditionwise_cfg_identity
            )
        slat_execution_receipt = getattr(
            self, 'slat_occlusion_execution_receipt', None
        )
        if slat_execution_receipt is not None:
            from ..utils.slat_occluded_amodal_execution import (
                validate_execution_binding,
            )

            misc_ckpt['slat_occlusion_execution_receipt'] = copy.deepcopy(
                validate_execution_binding(slat_execution_receipt)
            )
            if slat_execution_receipt.get('profile_id') == 'gpu4567_ddp_v1':
                from ..utils.slat_occluded_amodal_execution import (
                    validate_wandb_identity,
                )

                slat_wandb_identity = getattr(
                    self, 'slat_occlusion_wandb_identity', None
                )
                if slat_wandb_identity is None:
                    raise RuntimeError(
                        'production Shape-SLat checkpoint lacks W&B identity'
                    )
                misc_ckpt['slat_occlusion_wandb_identity'] = copy.deepcopy(
                    validate_wandb_identity(slat_wandb_identity)
                )
        dataset = self._complete_partial_dataset()
        if dataset is not None:
            pending = getattr(
                self, '_pending_complete_partial_consumption', None
            )
            if not isinstance(pending, dict):
                raise RuntimeError(
                    'paired save requires all-rank consumption preflight'
                )
            current = self._reconstruct_complete_partial_consumption(
                misc_ckpt['data_sampler']
            )
            if pending != current:
                raise RuntimeError(
                    'paired sampler changed after all-rank save preflight'
                )
            misc_ckpt[
                'fixed_grid_complete_partial_consumption'
            ] = copy.deepcopy(pending)
            paired_wandb_identity = getattr(
                self, 'paired_wandb_identity', None
            )
            if paired_wandb_identity is not None:
                misc_ckpt[
                    'fixed_grid_complete_partial_wandb_identity'
                ] = copy.deepcopy(paired_wandb_identity)
            elif not getattr(self, 'paired_wandb_audit_mode', False):
                raise RuntimeError(
                    'paired production checkpoint lacks sealed W&B identity'
                )
        rng_identity = getattr(self, 'paired_training_rng_identity', None)
        if rng_identity is not None:
            misc_ckpt['paired_training_rng'] = copy.deepcopy(rng_identity)
        if surface_field_dataset_identity is not None:
            denoiser = self.models.get('denoiser')
            if denoiser is None or getattr(
                denoiser, 'surface_field_spec', None
            ) is None:
                raise RuntimeError(
                    'surface-field checkpoint identity requires its denoiser'
                )
            from ..modules.slat_surface_field.checkpoint import (
                validate_surface_field_model_semantic_config,
            )

            semantic_config_path = Path(self.output_dir) / 'config_resolved.json'
            if semantic_config_path.is_symlink() or not semantic_config_path.is_file():
                raise RuntimeError(
                    'surface-field checkpoint requires config_resolved.json'
                )
            with semantic_config_path.open('r', encoding='utf-8') as handle:
                semantic_config = json.load(handle)
            (
                surface_field_model_semantics,
                surface_field_model_semantics_sha,
            ) = validate_surface_field_model_semantic_config(
                semantic_config, denoiser
            )
            misc_ckpt['slat_surface_field_identity'] = {
                'schema_version': 'slat_surface_field_checkpoint_identity_v1',
                'field_contract_digest': denoiser.surface_field_spec.digest_hex,
                'model_nominal_grid_resolution': denoiser.resolution,
                'allowed_runtime_grid_resolutions': list(
                    denoiser.surface_field_spec.allowed_runtime_grid_resolutions
                ),
                'model_semantic_topology': copy.deepcopy(
                    surface_field_model_semantics
                ),
                'model_semantic_topology_sha256': (
                    surface_field_model_semantics_sha
                ),
                'dataset': copy.deepcopy(surface_field_dataset_identity),
            }
        if self.mix_precision_mode == 'amp' and self.mix_precision_dtype == torch.float16:
            misc_ckpt['scaler'] = self.scaler.state_dict()
        elif self.mix_precision_mode == 'inflat_all' and self.mix_precision_dtype == torch.float16:
            misc_ckpt['log_scale'] = self.log_scale
        if self.lr_scheduler_config is not None:
            misc_ckpt['lr_scheduler'] = self.lr_scheduler.state_dict()
        if self.elastic_controller_config is not None:
            misc_ckpt['elastic_controller'] = self.elastic_controller.state_dict()
        if self.grad_clip is not None and not isinstance(self.grad_clip, float):
            misc_ckpt['grad_clip'] = self.grad_clip.state_dict()
        misc_path = os.path.join(
            self.output_dir, 'ckpts', f'misc_step{checkpoint_step:07d}.pt'
        )
        artifacts.append((misc_ckpt, misc_path))

        payload_bytes = sum(
            estimate_tensor_tree_bytes(payload) for payload, _ in artifacts
        )
        serialization_margin = max(
            payload_bytes // 100,
            len(artifacts) * 1024 ** 2,
        )
        transaction_bytes = payload_bytes + serialization_margin
        if emit_spatial_receipts:
            transaction_bytes += 16 * 1024 ** 2
        if surface_field_dataset_identity is not None:
            transaction_bytes += 16 * 1024 ** 2

        def write_transaction():
            published_paths = []
            for payload, path in artifacts:
                _atomic_torch_save_noreplace(payload, path)
                published_paths.append(Path(path).resolve(strict=True))
            if emit_spatial_receipts:
                from ..inference.checkpoint import (
                    build_trainer_spatial_receipt,
                    receipt_sha256,
                )

                ema_denoisers = [
                    path
                    for path in published_paths
                    if path.name.startswith('denoiser_ema')
                ]
                if not ema_denoisers:
                    raise RuntimeError(
                        'spatial receipt emission requires a denoiser EMA artifact'
                    )
                for checkpoint_path in ema_denoisers:
                    receipt = build_trainer_spatial_receipt(
                        checkpoint_path=checkpoint_path,
                        resolved_config_path=(
                            Path(self.output_dir) / 'config_resolved.json'
                        ),
                        repository_root=Path(__file__).resolve().parents[2],
                        transaction_artifact_paths=published_paths,
                        training_start_identity=(
                            self._spatial_training_start_identity
                        ),
                    )
                    receipt['receipt_sha256'] = receipt_sha256(receipt)
                    payload = (
                        json.dumps(
                            receipt,
                            sort_keys=True,
                            separators=(',', ':'),
                            ensure_ascii=False,
                            allow_nan=False,
                        )
                        + '\n'
                    ).encode('utf-8')
                    receipt_path = checkpoint_path.with_suffix('.receipt.json')
                    atomic_write_bytes_noreplace(receipt_path, payload)
            if surface_field_dataset_identity is not None:
                from ..modules.slat_surface_field.checkpoint import (
                    checkpoint_tree_schema_sha256,
                    surface_field_model_semantic_topology_digest,
                    surface_field_model_semantic_topology_from_config,
                )
                from ..modules.spatial_control.state_validation import (
                    state_schema_sha256,
                )

                def file_digest(path):
                    digest = hashlib.sha256()
                    with open(path, 'rb') as handle:
                        for chunk in iter(
                            lambda: handle.read(8 * 1024 * 1024), b''
                        ):
                            digest.update(chunk)
                    return digest.hexdigest()

                config_path = Path(self.output_dir) / 'config_resolved.json'
                if not config_path.is_file():
                    raise RuntimeError(
                        'surface-field family requires config_resolved.json'
                    )
                with config_path.open('r', encoding='utf-8') as handle:
                    committed_config = json.load(handle)
                committed_semantics = (
                    surface_field_model_semantic_topology_from_config(
                        committed_config
                    )
                )
                if (
                    committed_semantics != surface_field_model_semantics
                    or surface_field_model_semantic_topology_digest(
                        committed_semantics
                    ) != surface_field_model_semantics_sha
                ):
                    raise RuntimeError(
                        'resolved config semantics changed during checkpoint write'
                    )
                artifact_payloads = {
                    Path(path).name: payload for payload, path in artifacts
                }
                normal_name = f'denoiser_step{checkpoint_step:07d}.pt'
                normal_schema = state_schema_sha256(
                    artifact_payloads[normal_name]
                )
                ema_schema = {
                    str(rate): state_schema_sha256(
                        artifact_payloads[
                            f'denoiser_ema{rate}_step{checkpoint_step:07d}.pt'
                        ]
                    )
                    for rate in self.ema_rate
                }
                runtime_policy_payload = json.dumps(
                    {
                        'model_nominal_grid_resolution': (
                            denoiser.resolution
                        ),
                        'allowed_runtime_grid_resolutions': list(
                            denoiser.surface_field_spec
                            .allowed_runtime_grid_resolutions
                        ),
                        'allow_runtime_grid_override': (
                            denoiser.surface_field_spec
                            .allow_runtime_grid_override
                        ),
                    },
                    sort_keys=True,
                    separators=(',', ':'),
                    allow_nan=False,
                ).encode('utf-8')
                family_receipt = {
                    'schema_version': 'slat_surface_field_checkpoint_family_v1',
                    'step': checkpoint_step,
                    'config_resolved_sha256': file_digest(config_path),
                    'run_root': str(Path(self.output_dir).resolve()),
                    'ema_rates': list(self.ema_rate),
                    'normal_state_schema_sha256': normal_schema,
                    'ema_state_schema_sha256': ema_schema,
                    'misc_state_schema_sha256': (
                        checkpoint_tree_schema_sha256(misc_ckpt)
                    ),
                    'model_topology_digest': normal_schema,
                    'model_semantic_topology': copy.deepcopy(
                        surface_field_model_semantics
                    ),
                    'model_semantic_topology_sha256': (
                        surface_field_model_semantics_sha
                    ),
                    'runtime_resolution_policy_sha256': hashlib.sha256(
                        runtime_policy_payload
                    ).hexdigest(),
                    'field_identity': copy.deepcopy(
                        misc_ckpt['slat_surface_field_identity']
                    ),
                    'artifacts': [
                        {
                            'name': path.name,
                            'size_bytes': path.stat().st_size,
                            'sha256': file_digest(path),
                        }
                        for path in sorted(
                            published_paths, key=lambda value: value.name
                        )
                    ],
                }
                if 'slat_occlusion_execution_receipt' in misc_ckpt:
                    family_receipt[
                        'slat_occlusion_execution_receipt'
                    ] = copy.deepcopy(
                        misc_ckpt['slat_occlusion_execution_receipt']
                    )
                    family_receipt[
                        'slat_occlusion_wandb_identity'
                    ] = copy.deepcopy(
                        misc_ckpt.get('slat_occlusion_wandb_identity')
                    )
                family_payload = (
                    json.dumps(
                        family_receipt,
                        sort_keys=True,
                        separators=(',', ':'),
                        ensure_ascii=False,
                        allow_nan=False,
                    )
                    + '\n'
                ).encode('utf-8')
                family_path = Path(self.output_dir) / 'ckpts' / (
                    f'surface_field_family_step{checkpoint_step:07d}.receipt.json'
                )
                atomic_write_bytes_noreplace(family_path, family_payload)

            checkpoint_keep_last = getattr(
                self, "checkpoint_keep_last", None
            )
            if checkpoint_keep_last is not None:
                from ..utils.checkpoint_family_retention import (
                    publish_and_prune_checkpoint_families,
                )

                retention = publish_and_prune_checkpoint_families(
                    Path(self.output_dir) / "ckpts",
                    step=checkpoint_step,
                    keep_last=checkpoint_keep_last,
                )
                print(
                    "\n[CHECKPOINT-RETENTION] "
                    f"kept={retention['kept_steps']} "
                    f"removed={retention['removed_steps']}"
                )

        self._checkpoint_writer.submit(
            target_path=os.path.join(self.output_dir, 'ckpts'),
            estimated_write_bytes=transaction_bytes,
            writer=write_transaction,
            non_blocking=non_blocking,
        )
        print(' Done.')

    def save_coordinated(self, non_blocking=True):
        """Start one checkpoint transaction and synchronize preflight failures."""
        self._prepare_complete_partial_checkpoint_consumption()
        try:
            run_rank_zero_call(
                lambda: self.save(non_blocking=non_blocking),
                context=f'checkpoint step {self.step} preflight/write',
            )
            self._checkpoint_sync_active = bool(non_blocking)
        finally:
            self._pending_complete_partial_consumption = None

    def poll_checkpoint_writes(self, *, wait=False):
        """Observe async completion/failure at a point reached by every rank."""
        if not wait and not self._checkpoint_sync_active:
            return

        def poll_rank_zero():
            status = self._checkpoint_writer.poll(wait=wait)
            if status.error is not None:
                raise RuntimeError(f'checkpoint background write failed: {status.error}')
            return status.active_writes

        active_writes = run_rank_zero_call(
            poll_rank_zero,
            context='checkpoint background transaction',
        )
        self._checkpoint_sync_active = int(active_writes) > 0

    def _raise_rank_zero_runtime_errors(self):
        """Raise optional rank-local writer failures without starting a collective."""
        hook = getattr(self, '_raise_pending_spatial_control_debug_error', None)
        if callable(hook):
            hook()

    def _run_rank_zero_phase(self, operation, *, context):
        """Run a master-only phase and report its outcome to every rank.

        Spatial-control review fix: rank-zero snapshots/visualizations may call
        debug hooks, so peers rendezvous here instead of entering an unrelated
        barrier.  The operation result stays rank-local to avoid broadcasting
        sample tensors; only success/failure is synchronized.
        """
        def guarded_operation():
            operation_error = None
            try:
                operation()
            except Exception as exc:
                operation_error = exc

            self._raise_rank_zero_runtime_errors()
            if operation_error is not None:
                raise operation_error
            return True

        return run_rank_zero_call(guarded_operation, context=context)

    def poll_spatial_control_debug_errors(self):
        """Synchronize deferred debug errors at an all-rank trainer safe point."""
        sink = getattr(self, 'spatial_control_debug_sink', None)
        if sink is None or not sink.configured:
            return
        run_rank_zero_call(
            self._raise_rank_zero_runtime_errors,
            context='spatial-control debug trainer rendezvous',
        )

    def poll_runtime_storage_floor(self):
        """Stop every rank before the next step when output free space is <=20 GiB."""
        run_rank_zero_call(
            lambda: ensure_min_free_space(self.output_dir),
            context=f'training runtime storage floor before step {self.step}',
        )

    def _remap_checkpoint_keys(self, model_ckpt, model_state_dict):
        """
        Remap checkpoint keys to match model state dict.

        Handles structural changes like:
        - cross_attn.xxx -> cross_attn.cross_attn_block.xxx (for ProjectAttention wrapper)

        Args:
            model_ckpt: Checkpoint state dict
            model_state_dict: Model state dict

        Returns:
            Remapped checkpoint dict
        """
        remapped_ckpt = {}
        remapped_count = 0

        for ckpt_key, ckpt_value in model_ckpt.items():
            if ckpt_key in model_state_dict:
                remapped_ckpt[ckpt_key] = ckpt_value
                continue

            if '.cross_attn.' in ckpt_key:
                parts = ckpt_key.split('.cross_attn.')
                if len(parts) == 2:
                    new_key = f'{parts[0]}.cross_attn.cross_attn_block.{parts[1]}'
                    if new_key in model_state_dict:
                        remapped_ckpt[new_key] = ckpt_value
                        remapped_count += 1
                        continue

            remapped_ckpt[ckpt_key] = ckpt_value

        if remapped_count > 0 and self.is_master:
            print(f'Info: Remapped {remapped_count} cross_attn keys to cross_attn.cross_attn_block')

        return remapped_ckpt

    def finetune_from(self, finetune_ckpt, projection_policy=None):
        """
        Finetune from a checkpoint.
        Should be called by all processes.
        """
        ALLOWED_MISSING_KEYS = {'rope_phases'}

        if self.is_master:
            print('\nFinetuning from:')
            for name, path in finetune_ckpt.items():
                print(f'  - {name}: {path}')

        model_ckpts = {}
        for name, model in self.models.items():
            model_state_dict = model.state_dict()
            if name in finetune_ckpt:
                model_ckpt = torch.load(read_file_dist(finetune_ckpt[name]), map_location=self.device, weights_only=True)

                model_ckpt = self._remap_checkpoint_keys(model_ckpt, model_state_dict)

                for k, v in model_ckpt.items():
                    if k not in model_state_dict:
                        if self.is_master:
                            print(f'Warning: {k} not found in model_state_dict, skipped.')
                        model_ckpt[k] = None
                    elif model_ckpt[k].shape != model_state_dict[k].shape:
                        if self.is_master:
                            print(f'Warning: {k} shape mismatch, {model_ckpt[k].shape} vs {model_state_dict[k].shape}, skipped.')
                        model_ckpt[k] = model_state_dict[k]
                model_ckpt = {k: v for k, v in model_ckpt.items() if v is not None}

                missing_keys = set(model_state_dict.keys()) - set(model_ckpt.keys())
                unexpected_missing = missing_keys - ALLOWED_MISSING_KEYS
                if unexpected_missing and self.is_master:
                    print(f'Error: Missing keys in checkpoint: {unexpected_missing}')
                    raise RuntimeError(f'Missing keys in checkpoint: {unexpected_missing}')
                if missing_keys & ALLOWED_MISSING_KEYS and self.is_master:
                    print(f'Info: Using model initialized values for: {missing_keys & ALLOWED_MISSING_KEYS}')

                for k in missing_keys:
                    model_ckpt[k] = model_state_dict[k]

                model_ckpts[name] = model_ckpt
                model.load_state_dict(model_ckpt)
            else:
                if self.is_master:
                    print(f'Warning: {name} not found in finetune_ckpt, skipped.')
                model_ckpts[name] = model_state_dict
        self._state_dicts_to_master_params(self.master_params, model_ckpts)
        if self.is_master:
            for i, ema_rate in enumerate(self.ema_rate):
                self._state_dicts_to_master_params(self.ema_params[i], model_ckpts)
        del model_ckpts

        if self.world_size > 1:
            dist.barrier()
        if self.is_master:
            print('Done.')

        if self.world_size > 1:
            self.check_ddp()

    @abstractmethod
    def run_snapshot(self, num_samples, batch_size=4, verbose=False, **kwargs):
        """
        Run a snapshot of the model.
        """
        pass

    @torch.no_grad()
    def visualize_sample(self, sample):
        """
        Convert a sample to an image.
        """
        if hasattr(self.dataset, 'visualize_sample'):
            return self.dataset.visualize_sample(sample)
        else:
            return sample

    @torch.no_grad()
    def snapshot_dataset(self, num_samples=100, batch_size=4):
        """
        Sample images from the dataset.
        """
        dataloader = torch.utils.data.DataLoader(
            self.dataset,
            batch_size=batch_size,
            num_workers=0,
            shuffle=True,
            collate_fn=self.dataset.collate_fn if hasattr(self.dataset, 'collate_fn') else None,
        )
        save_cfg = {}
        for i in range(0, num_samples, batch_size):
            data = next(iter(dataloader))
            data = {k: v[:min(num_samples - i, batch_size)] for k, v in data.items()}
            data = recursive_to_device(data, self.device)
            try:
                vis = self.visualize_sample(data)
            except SpatialControlStorageError:
                raise
            except Exception as e:
                print(f'\033[93m[WARN] snapshot_dataset visualize_sample failed (batch {i}), skipping: {e}\033[0m')
                torch.cuda.empty_cache()
                continue
            if isinstance(vis, dict):
                for k, v in vis.items():
                    if f'dataset_{k}' not in save_cfg:
                        save_cfg[f'dataset_{k}'] = []
                    save_cfg[f'dataset_{k}'].append(v)
            else:
                if 'dataset' not in save_cfg:
                    save_cfg['dataset'] = []
                save_cfg['dataset'].append(vis)
        for name, image in save_cfg.items():
            utils.save_image(
                torch.cat(image, dim=0),
                os.path.join(self.output_dir, 'samples', f'{name}.jpg'),
                nrow=int(np.sqrt(num_samples)),
                normalize=True,
                value_range=self.dataset.value_range,
            )

    @torch.no_grad()
    def snapshot(self, suffix=None, num_samples=64, batch_size=4, verbose=False):
        """
        Sample images from the model.
        NOTE: When num_samples >= 4, this function should be called by all processes.
              When num_samples < 4, only master runs snapshot (other ranks skip via barrier).
        """
        import gc
        gc.collect()
        torch.cuda.empty_cache()

        if self.is_master:
            print(f'\nSampling {num_samples} images...', end='')

        if suffix is None:
            suffix = f'step{self.step:07d}'

        master_only = num_samples < 4

        sample_metadata = None

        if master_only and self.world_size > 1:
            samples = {}

            def prepare_master_snapshot():
                nonlocal samples, sample_metadata
                amp_context = partial(torch.autocast, device_type='cuda', dtype=self.mix_precision_dtype) if self.mix_precision_mode == 'amp' else nullcontext
                with amp_context():
                    samples = self.run_snapshot(
                        num_samples,
                        batch_size=batch_size,
                        verbose=verbose,
                    )

                sample_metadata = samples.pop('_metadata', None)

                torch.cuda.empty_cache()

                for key in list(samples.keys()):
                    if samples[key]['type'] == 'sample':
                        try:
                            vis = self.visualize_sample(samples[key]['value'])
                        except SpatialControlStorageError:
                            raise
                        except RuntimeError as e:
                            print(f"[Snapshot] WARNING: visualize_sample failed for '{key}': {e}")
                            try:
                                torch.cuda.synchronize()
                            except RuntimeError:
                                pass
                            torch.cuda.empty_cache()
                            del samples[key]
                            continue
                        if isinstance(vis, dict):
                            for k, v in vis.items():
                                samples[f'{key}_{k}'] = {'value': v, 'type': 'image'}
                            del samples[key]
                        else:
                            samples[key] = {'value': vis, 'type': 'image'}

            self._run_rank_zero_phase(
                prepare_master_snapshot,
                context=f'master-only snapshot {suffix}',
            )
            if not self.is_master:
                return
        else:
            num_samples_per_process = int(np.ceil(num_samples / self.world_size))
            amp_context = partial(torch.autocast, device_type='cuda', dtype=self.mix_precision_dtype) if self.mix_precision_mode == 'amp' else nullcontext

            with amp_context():
                samples = self.run_snapshot(num_samples_per_process, batch_size=batch_size, verbose=verbose)

            self.poll_spatial_control_debug_errors()

            local_metadata = samples.pop('_metadata', None)

            torch.cuda.empty_cache()

            for key in list(samples.keys()):
                if samples[key]['type'] == 'sample':
                    try:
                        vis = self.visualize_sample(samples[key]['value'])
                    except SpatialControlStorageError:
                        raise
                    except RuntimeError as e:
                        print(f"[Snapshot] WARNING: visualize_sample failed for '{key}': {e}")
                        torch.cuda.synchronize()
                        del samples[key]
                        continue
                    if isinstance(vis, dict):
                        for k, v in vis.items():
                            samples[f'{key}_{k}'] = {'value': v, 'type': 'image'}
                        del samples[key]
                    else:
                        samples[key] = {'value': vis, 'type': 'image'}

            if self.world_size > 1:
                for key in samples.keys():
                    samples[key]['value'] = samples[key]['value'].contiguous()
                    if self.is_master:
                        all_images = [torch.empty_like(samples[key]['value']) for _ in range(self.world_size)]
                    else:
                        all_images = []
                    dist.gather(samples[key]['value'], all_images, dst=0)
                    if self.is_master:
                        samples[key]['value'] = torch.cat(all_images, dim=0)[:num_samples]

                if local_metadata is not None:
                    all_metadata = [None] * self.world_size
                    dist.all_gather_object(all_metadata, local_metadata)
                    if self.is_master:
                        sample_metadata = sum(all_metadata, [])[:num_samples]
                else:
                    sample_metadata = None
            else:
                sample_metadata = local_metadata

        if self.is_master:
            os.makedirs(os.path.join(self.output_dir, 'samples', suffix), exist_ok=True)
            wandb_images = {}
            nrow = int(np.sqrt(num_samples))
            vr = self.dataset.value_range

            metadata_caption = ''
            if sample_metadata:
                metadata_caption = '\n' + ' | '.join(sample_metadata)
                with open(os.path.join(self.output_dir, 'samples', suffix, 'metadata.txt'), 'w') as f:
                    for i, m in enumerate(sample_metadata):
                        f.write(f'{i}: {m}\n')

            def _make_grid(tensor):
                return utils.make_grid(tensor, nrow=nrow, normalize=True, value_range=vr)

            def _resize_to_height(grid, target_h):
                import torch.nn.functional as F
                _, h, w = grid.shape
                if h == target_h:
                    return grid
                target_w = int(round(w * target_h / h))
                return F.interpolate(grid.unsqueeze(0), size=(target_h, target_w), mode='bilinear', align_corners=False).squeeze(0)

            for key in samples.keys():
                if samples[key]['type'] == 'image':
                    image_path = os.path.join(self.output_dir, 'samples', suffix, f'{key}_{suffix}.jpg')
                    utils.save_image(
                        samples[key]['value'],
                        image_path,
                        nrow=nrow,
                        normalize=True,
                        value_range=vr,
                    )
                    if self.wandb_run is not None:
                        grid = _make_grid(samples[key]['value'])
                        grid_np = grid.permute(1, 2, 0).cpu().numpy()
                        grid_np = (grid_np * 255).clip(0, 255).astype(np.uint8)
                        wandb_images[f'samples/{key}'] = wandb.Image(grid_np, caption=f'{key} at step {self.step}{metadata_caption}')
                elif samples[key]['type'] == 'number':
                    val_min = samples[key]['value'].min()
                    val_max = samples[key]['value'].max()
                    images = (samples[key]['value'] - val_min) / (val_max - val_min)
                    images = utils.make_grid(
                        images,
                        nrow=nrow,
                        normalize=False,
                    )
                    save_image_with_notes(
                        images,
                        os.path.join(self.output_dir, 'samples', suffix, f'{key}_{suffix}.jpg'),
                        notes=f'{key} min: {val_min}, max: {val_max}',
                    )

            sample_keys = set(samples.keys())

            gt_view_attrs = set()
            for k in sample_keys:
                if k.startswith('sample_gt_view_'):
                    attr = k[len('sample_gt_view_'):]
                    gt_view_attrs.add(attr)

            if gt_view_attrs:
                for attr in sorted(gt_view_attrs):
                    combo1_keys = ['image', f'sample_gt_view_{attr}', f'sample_gt_gt_view_{attr}']
                    combo1_present = [k for k in combo1_keys if k in sample_keys and samples[k]['type'] == 'image']
                    if len(combo1_present) >= 2:
                        grids = [_make_grid(samples[k]['value']) for k in combo1_present]
                        target_h = max(g.shape[1] for g in grids)
                        grids = [_resize_to_height(g, target_h) for g in grids]
                        combined = torch.cat(grids, dim=2)
                        combined_path = os.path.join(self.output_dir, 'samples', suffix, f'combined_views_{attr}_{suffix}.jpg')
                        utils.save_image(combined, combined_path, normalize=False)
                        if self.wandb_run is not None:
                            grid_np = combined.permute(1, 2, 0).cpu().numpy()
                            grid_np = (grid_np * 255).clip(0, 255).astype(np.uint8)
                            label = ' | '.join(combo1_present)
                            wandb_images[f'samples/combined_views_{attr}'] = wandb.Image(grid_np, caption=f'{label} at step {self.step}{metadata_caption}')
            else:
                combo1_keys = ['image', 'sample_gt_view', 'sample_gt_gt_view']
                combo1_present = [k for k in combo1_keys if k in sample_keys and samples[k]['type'] == 'image']
                if len(combo1_present) >= 2:
                    grids = [_make_grid(samples[k]['value']) for k in combo1_present]
                    target_h = max(g.shape[1] for g in grids)
                    grids = [_resize_to_height(g, target_h) for g in grids]
                    combined = torch.cat(grids, dim=2)
                    combined_path = os.path.join(self.output_dir, 'samples', suffix, f'combined_views_{suffix}.jpg')
                    utils.save_image(combined, combined_path, normalize=False)
                    if self.wandb_run is not None:
                        grid_np = combined.permute(1, 2, 0).cpu().numpy()
                        grid_np = (grid_np * 255).clip(0, 255).astype(np.uint8)
                        label = ' | '.join(combo1_present)
                        wandb_images[f'samples/combined_views'] = wandb.Image(grid_np, caption=f'{label} at step {self.step}{metadata_caption}')

            combo2_keys = ['sample_multiview', 'sample_gt_multiview']
            combo2_present = [k for k in combo2_keys if k in sample_keys and samples[k]['type'] == 'image']
            if len(combo2_present) >= 2:
                grids = [_make_grid(samples[k]['value']) for k in combo2_present]
                target_h = max(g.shape[1] for g in grids)
                grids = [_resize_to_height(g, target_h) for g in grids]
                combined = torch.cat(grids, dim=2)
                combined_path = os.path.join(self.output_dir, 'samples', suffix, f'combined_multiview_{suffix}.jpg')
                utils.save_image(combined, combined_path, normalize=False)
                if self.wandb_run is not None:
                    grid_np = combined.permute(1, 2, 0).cpu().numpy()
                    grid_np = (grid_np * 255).clip(0, 255).astype(np.uint8)
                    label = ' | '.join(combo2_present)
                    wandb_images[f'samples/combined_multiview'] = wandb.Image(grid_np, caption=f'{label} at step {self.step}{metadata_caption}')

            if self.wandb_run is not None and wandb_images:
                self.wandb_run.log(wandb_images, step=self.step)

        if self.is_master:
            print(' Done.')

    def update_ema(self):
        """
        Update exponential moving average.
        Should only be called by the rank 0 process.
        """
        assert self.is_master, 'update_ema() should be called only by the rank 0 process.'
        for i, ema_rate in enumerate(self.ema_rate):
            for master_param, ema_param in zip(self.master_params, self.ema_params[i]):
                ema_param.detach().mul_(ema_rate).add_(master_param, alpha=1.0 - ema_rate)

    def check_ddp(self):
        """
        Check if DDP is working properly.
        Should be called by all process.
        """
        if self.is_master:
            print('\nPerforming DDP check...')

        if self.is_master:
            print('Checking if parameters are consistent across processes...')
        dist.barrier()
        try:
            for p in self.master_params:
                for i in range(0, p.numel(), 10000000):
                    sub_size = min(10000000, p.numel() - i)
                    sub_p = p.detach().view(-1)[i:i+sub_size]
                    sub_p_gather = [torch.empty_like(sub_p) for _ in range(self.world_size)]
                    dist.all_gather(sub_p_gather, sub_p)
                    assert all([torch.equal(sub_p, sub_p_gather[i]) for i in range(self.world_size)]), 'parameters are not consistent across processes'
        except AssertionError as e:
            if self.is_master:
                print(f'\n\033[91mError: {e}\033[0m')
                print('DDP check failed.')
            raise e

        dist.barrier()
        if self.is_master:
            print('Done.')

    def _verify_gradient_sync(self):
        """
        Verify that DDP gradient synchronization is working correctly.
        DDP's backward automatically performs all_reduce on gradients; after sync all ranks should have identical gradients.

        Verification method:
        1. Compute total gradient norm across all parameters
        2. Gather gradient norms from all ranks
        3. If DDP sync is working, all ranks should have identical gradient norms
        4. If not synced, gradient norms will differ (since each rank processes different data)
        """
        total_grad_norm_sq = 0.0
        grad_count = 0
        for p in self.model_params:
            if p.grad is not None:
                total_grad_norm_sq += p.grad.detach().float().norm().item() ** 2
                grad_count += 1

        if grad_count == 0:
            return

        local_grad_norm = total_grad_norm_sq ** 0.5

        dist.barrier()

        grad_norm_tensor = torch.tensor([local_grad_norm], dtype=torch.float64, device=self.device)
        all_grad_norms = [torch.zeros(1, dtype=torch.float64, device=self.device) for _ in range(self.world_size)]
        dist.all_gather(all_grad_norms, grad_norm_tensor)
        all_grad_norms = [g.item() for g in all_grad_norms]

        ref_norm = all_grad_norms[0]
        if ref_norm > 0:
            is_synced = all(abs(g - ref_norm) / ref_norm < 1e-3 for g in all_grad_norms)
        else:
            is_synced = all(abs(g) < 1e-10 for g in all_grad_norms)

        if self.is_master:
            print(f'\n{"="*60}')
            print(f'[Step {self.step}] DDP Gradient Sync Verification:')
            for i, g in enumerate(all_grad_norms):
                print(f'  Rank {i} grad_norm: {g:.8f}')
            if is_synced:
                print(f'  \033[92m✓ PASS: All gradients are synchronized!\033[0m')
            else:
                max_diff = max(abs(g - ref_norm) for g in all_grad_norms)
                print(f'  \033[91m✗ FAIL: Gradients are NOT synchronized! Max diff: {max_diff:.8f}\033[0m')
            print(f'{"="*60}\n')

    @abstractmethod
    def training_losses(**mb_data):
        """
        Compute training losses.
        """
        pass

    def load_data(self):
        """
        Load data.
        """
        if self.prefetch_data:
            if self._data_prefetched is None:
                self._data_prefetched = recursive_to_device(next(self.data_iterator), self.device, non_blocking=True)
            data = self._data_prefetched
            self._data_prefetched = recursive_to_device(next(self.data_iterator), self.device, non_blocking=True)
        else:
            data = recursive_to_device(next(self.data_iterator), self.device, non_blocking=True)

        if isinstance(data, dict):
            if self.batch_split == 1:
                data_list = [data]
            else:
                batch_size = list(data.values())[0].shape[0]
                data_list = [
                    {k: v[i * batch_size // self.batch_split:(i + 1) * batch_size // self.batch_split] for k, v in data.items()}
                    for i in range(self.batch_split)
                ]
        elif isinstance(data, list):
            data_list = data
        else:
            raise ValueError('Data must be a dict or a list of dicts.')

        return data_list

    def run_step(self, data_list):
        """
        Run a training step.
        """
        step_log = {'loss': {}, 'status': {}}
        conditionwise_begin = getattr(
            self, '_conditionwise_cfg_begin_step', None
        )
        if callable(conditionwise_begin):
            conditionwise_begin()
        paired_dataset = self._complete_partial_dataset()
        local_complete = 0
        local_total = 0
        if paired_dataset is not None:
            for microbatch in data_list:
                marker = microbatch.get('complete_partial_is_complete')
                variants = microbatch.get('complete_partial_variant')
                if marker is None or variants is None:
                    raise RuntimeError(
                        'paired batch lacks appearance-variant evidence'
                    )
                tensor = torch.as_tensor(marker)
                if tensor.dtype != torch.bool or tensor.ndim != 1:
                    raise RuntimeError(
                        'paired variant marker must collate to bool [B]'
                    )
                if (
                    not isinstance(variants, (list, tuple))
                    or len(variants) != tensor.numel()
                    or any(
                        value not in ('complete', 'partial')
                        for value in variants
                    )
                ):
                    raise RuntimeError(
                        'paired variant names must collate to complete/partial [B]'
                    )
                expected = torch.tensor(
                    [value == 'complete' for value in variants],
                    device=tensor.device,
                    dtype=torch.bool,
                )
                if not torch.equal(tensor, expected):
                    raise RuntimeError(
                        'paired bool marker disagrees with variant names'
                    )
                local_complete += int(tensor.sum().item())
                local_total += int(tensor.numel())
        amp_context = partial(torch.autocast, device_type='cuda', dtype=self.mix_precision_dtype) if self.mix_precision_mode == 'amp' else nullcontext
        elastic_controller_context = self.elastic_controller.record if self.elastic_controller_config is not None else nullcontext

        losses = []
        statuses = []
        elastic_controller_logs = []
        self._occluded_amodal_step_stats = []
        zero_grad(self.model_params)
        for i, mb_data in enumerate(data_list):
            self._active_microbatch_index = i
            sync_contexts = [self.training_models[name].no_sync for name in self.training_models] if i != len(data_list) - 1 and self.world_size > 1 else [nullcontext]
            with nested_contexts(*sync_contexts), elastic_controller_context():
                with amp_context():
                    loss, status = self.training_losses(**mb_data)
                    l = loss['loss'] / len(data_list)

                    if self.debug:
                        print(f'[Rank {self.rank}/{self.world_size}] Step {self.step} batch {i}: loss={loss["loss"].item():.6f}')

                if self.mix_precision_mode == 'amp' and self.mix_precision_dtype == torch.float16:
                    self.scaler.scale(l).backward()
                elif self.mix_precision_mode == 'inflat_all' and self.mix_precision_dtype == torch.float16:
                    scaled_l = l * (2 ** self.log_scale)
                    scaled_l.backward()
                else:
                    l.backward()
            losses.append(dict_foreach(loss, lambda x: x.item() if isinstance(x, torch.Tensor) else x))
            statuses.append(dict_foreach(status, lambda x: x.item() if isinstance(x, torch.Tensor) else x))
            if self.elastic_controller_config is not None:
                elastic_controller_logs.append(self.elastic_controller.log())
        self._active_microbatch_index = 0

        if self.debug and self.world_size > 1:
            self._verify_gradient_sync()

        if self.grad_clip is not None:
            if self.mix_precision_mode == 'amp' and self.mix_precision_dtype == torch.float16:
                self.scaler.unscale_(self.optimizer)
            elif self.mix_precision_mode == 'inflat_all':
                model_grads_to_master_grads(self.model_params, self.master_params)
                if self.mix_precision_dtype == torch.float16:
                    self.master_params[0].grad.mul_(1.0 / (2 ** self.log_scale))
            if isinstance(self.grad_clip, float):
                grad_norm = torch.nn.utils.clip_grad_norm_(self.master_params, self.grad_clip)
            else:
                grad_norm = self.grad_clip(self.master_params)
            if torch.isfinite(grad_norm):
                statuses[-1]['grad_norm'] = grad_norm.item()

        if self.mix_precision_mode == 'amp' and self.mix_precision_dtype == torch.float16:
            prev_scale = self.scaler.get_scale()
            self.scaler.step(self.optimizer)
            self.scaler.update()
        elif self.mix_precision_mode == 'inflat_all':
            if self.mix_precision_dtype == torch.float16:
                prev_scale = 2 ** self.log_scale
                if not any(not p.grad.isfinite().all() for p in self.model_params):
                    if self.grad_clip is None:
                        model_grads_to_master_grads(self.model_params, self.master_params)
                        self.master_params[0].grad.mul_(1.0 / (2 ** self.log_scale))
                    self.optimizer.step()
                    master_params_to_model_params(self.model_params, self.master_params)
                    self.log_scale += self.fp16_scale_growth
                else:
                    self.log_scale -= 1
            else:
                prev_scale = 1.0
                if self.grad_clip is None:
                    model_grads_to_master_grads(self.model_params, self.master_params)
                if not any(not p.grad.isfinite().all() for p in self.master_params):
                    self.optimizer.step()
                    master_params_to_model_params(self.model_params, self.master_params)
                else:
                    print('\n\033[93mWarning: NaN detected in gradients. Skipping update.\033[0m')
        else:
            prev_scale = 1.0
            if not any(not p.grad.isfinite().all() for p in self.model_params):
                self.optimizer.step()
            else:
                print('\n\033[93mWarning: NaN detected in gradients. Skipping update.\033[0m')
        if self.lr_scheduler_config is not None:
            statuses[-1]['lr'] = self.lr_scheduler.get_last_lr()[0]
            self.lr_scheduler.step()

        step_log['loss'] = dict_reduce(losses, lambda x: np.mean(x))
        step_log['status'] = dict_reduce(statuses, lambda x: np.mean(x), special_func={'min': lambda x: np.min(x), 'max': lambda x: np.max(x)})
        if self.elastic_controller_config is not None:
            step_log['elastic'] = dict_reduce(elastic_controller_logs, lambda x: np.mean(x))
        if self.grad_clip is not None:
            step_log['grad_clip'] = self.grad_clip if isinstance(self.grad_clip, float) else self.grad_clip.log()

        if paired_dataset is not None:
            counts = torch.tensor(
                [local_complete, local_total],
                device=self.device,
                dtype=torch.int64,
            )
            if self.world_size > 1:
                dist.all_reduce(counts, op=dist.ReduceOp.SUM)
            global_complete = int(counts[0].item())
            global_total = int(counts[1].item())
            global_partial = global_total - global_complete
            if global_total != self.batch_size:
                raise RuntimeError(
                    'paired global consumed batch differs from configured batch'
                )
            self._complete_partial_global_complete_count = getattr(
                self, '_complete_partial_global_complete_count', 0
            ) + global_complete
            self._complete_partial_global_partial_count = getattr(
                self, '_complete_partial_global_partial_count', 0
            ) + global_partial
            cumulative = (
                self._complete_partial_global_complete_count
                + self._complete_partial_global_partial_count
            )
            step_log['complete_partial'] = {
                'batch_complete_count': global_complete,
                'batch_partial_count': global_partial,
                'batch_complete_fraction': global_complete / global_total,
                'global_complete_count': (
                    self._complete_partial_global_complete_count
                ),
                'global_partial_count': (
                    self._complete_partial_global_partial_count
                ),
                'global_complete_fraction': (
                    self._complete_partial_global_complete_count / cumulative
                ),
            }

        conditionwise_finalize = getattr(
            self, '_conditionwise_cfg_finalize_step', None
        )
        if callable(conditionwise_finalize):
            conditionwise_finalize(step_log)

        if self.is_master and getattr(self, 'wandb_run', None) is not None:
            gate_logs = {}
            for log_name, parameter_name in (
                ('depth_gate', 'depth_gate'),
                ('preoccupied_gate', 'occupied_gate'),
                ('preoccupied_normal_gate', 'occupied_normal_gate'),
                ('surface_field_gate', 'surface_field_gate'),
            ):
                values = self._collect_spatial_control_scalar_gate_logs(
                    parameter_name
                )
                if values:
                    gate_logs[log_name] = values
            if gate_logs:
                step_log['spatial_control'] = gate_logs

            null_logs = self._collect_spatial_control_occlusion_null_logs(
                prev_scale
            )
            if null_logs:
                step_log.setdefault('spatial_control', {})[
                    'occlusion_null_embedding'
                ] = null_logs

            occlusion_stats = self._collect_occluded_amodal_step_stats()
            if occlusion_stats:
                step_log.setdefault('spatial_control', {})[
                    'occluded_amodal'
                ] = occlusion_stats

        if self.log_param_stats:
            param_norms = {}
            param_grads = {}
            for model_name, model in self.models.items():
                for name, param in model.named_parameters():
                    if param.requires_grad:
                        param_norms[f'{model_name}.{name}'] = param.norm().item()
                        if param.grad is not None and torch.isfinite(param.grad).all():
                            param_grads[f'{model_name}.{name}'] = param.grad.norm().item() / prev_scale
            step_log['param_norms'] = param_norms
            step_log['param_grads'] = param_grads

        if self.is_master:
            self.update_ema()

        return step_log

    @torch.no_grad()
    def _collect_spatial_control_scalar_gate_logs(self, gate_name):
        """Return per-block and aggregate values for one scalar gate family."""
        allowed = {
            'depth_gate',
            'occupied_gate',
            'occupied_normal_gate',
            'surface_field_gate',
        }
        if gate_name not in allowed:
            raise ValueError(f'unsupported spatial-control gate: {gate_name}')
        suffix = f'.cross_attn.{gate_name}'
        result = {}
        for model_name, model in self.models.items():
            gates = []
            for parameter_name, parameter in model.named_parameters():
                if not parameter_name.endswith(suffix):
                    continue
                parts = parameter_name.split('.')
                try:
                    block_index = int(parts[parts.index('blocks') + 1])
                except (ValueError, IndexError):
                    raise RuntimeError(
                        f'{gate_name} parameter must belong to '
                        'blocks.<index>.cross_attn'
                    )
                if parameter.numel() != 1:
                    raise RuntimeError(
                        f'{gate_name} must remain a scalar parameter'
                    )
                if gate_name == 'surface_field_gate' and (
                    parameter.shape != torch.Size([])
                    or parameter.dtype != torch.float32
                    or not bool(torch.isfinite(parameter.detach()))
                ):
                    raise RuntimeError(
                        'surface_field_gate must remain one finite scalar FP32'
                    )
                gates.append((block_index, parameter.detach().float().reshape(())))
            if not gates:
                continue
            gates.sort(key=lambda item: item[0])
            if len({index for index, _ in gates}) != len(gates):
                raise RuntimeError(f'{gate_name} block indices must be unique')
            if gate_name == 'surface_field_gate':
                expected_count = getattr(model, 'num_blocks', None)
                expected_indices = (
                    list(range(int(expected_count)))
                    if isinstance(expected_count, int) and expected_count > 0
                    else None
                )
                actual_indices = [index for index, _ in gates]
                if expected_indices is None or actual_indices != expected_indices:
                    raise RuntimeError(
                        'surface_field_gate must cover every denoiser block in order'
                    )
            values = torch.stack([value for _, value in gates]).cpu()
            model_log = {
                f'block_{index:02d}': float(value)
                for (index, _), value in zip(gates, values.tolist())
            }
            model_log['mean'] = float(values.mean())
            model_log['abs_mean'] = float(values.abs().mean())
            model_log['max_abs'] = float(values.abs().max())
            result[str(model_name)] = model_log
        return result

    @torch.no_grad()
    def _collect_spatial_control_depth_gate_logs(self):
        """Backward-compatible depth-gate collector used by existing audits."""
        return self._collect_spatial_control_scalar_gate_logs('depth_gate')

    @torch.no_grad()
    def _collect_spatial_control_preoccupied_gate_logs(self):
        """Collect the binary preoccupied-field gate for W&B/log JSON."""
        return self._collect_spatial_control_scalar_gate_logs('occupied_gate')

    @torch.no_grad()
    def _collect_spatial_control_preoccupied_normal_gate_logs(self):
        """Collect the preoccupied surface-normal gate for W&B/log JSON."""
        return self._collect_spatial_control_scalar_gate_logs(
            'occupied_normal_gate'
        )

    @torch.no_grad()
    def _collect_spatial_control_occlusion_null_logs(self, grad_scale=1.0):
        """Return per-block null-vector and gradient norms for W&B."""
        if not isinstance(grad_scale, (int, float)) or grad_scale <= 0:
            raise ValueError('occlusion-null grad_scale must be positive')
        suffix = '.cross_attn.occlusion_null_embedding'
        result = {}
        for model_name, model in self.models.items():
            entries = []
            for parameter_name, parameter in model.named_parameters():
                if not parameter_name.endswith(suffix):
                    continue
                parts = parameter_name.split('.')
                try:
                    block_index = int(parts[parts.index('blocks') + 1])
                except (ValueError, IndexError) as exc:
                    raise RuntimeError(
                        'occlusion null must belong to '
                        'blocks.<index>.cross_attn'
                    ) from exc
                if parameter.ndim != 1 or parameter.numel() == 0:
                    raise RuntimeError(
                        'occlusion null must remain a non-empty vector'
                    )
                value_norm = parameter.detach().float().norm()
                if parameter.grad is None:
                    grad_norm = None
                else:
                    gradient = parameter.grad.detach().float()
                    if not bool(torch.isfinite(gradient).all()):
                        raise RuntimeError(
                            'occlusion-null gradient contains NaN or infinity'
                        )
                    grad_norm = gradient.norm() / float(grad_scale)
                entries.append((block_index, value_norm, grad_norm))
            if not entries:
                continue
            entries.sort(key=lambda item: item[0])
            if len({item[0] for item in entries}) != len(entries):
                raise RuntimeError('occlusion-null block indices must be unique')
            value_norms = torch.stack([item[1] for item in entries]).cpu()
            model_log = {}
            grad_norms = []
            for block_index, value_norm, grad_norm in entries:
                block_log = {'l2': float(value_norm.cpu())}
                if grad_norm is not None:
                    block_log['grad_l2'] = float(grad_norm.cpu())
                    grad_norms.append(grad_norm)
                model_log[f'block_{block_index:02d}'] = block_log
            model_log['l2_mean'] = float(value_norms.mean())
            model_log['l2_max'] = float(value_norms.max())
            model_log['grad_present_fraction'] = (
                float(len(grad_norms)) / float(len(entries))
            )
            if grad_norms:
                stacked_grads = torch.stack(grad_norms).cpu()
                model_log['grad_l2_mean'] = float(stacked_grads.mean())
                model_log['grad_l2_max'] = float(stacked_grads.max())
            result[str(model_name)] = model_log
        return result

    @torch.no_grad()
    def _collect_occluded_amodal_step_stats(self):
        """Average detached masking/DINO QA scalars over microbatches."""
        buffered = getattr(self, '_occluded_amodal_step_stats', None)
        if not buffered:
            return {}
        expected = set(buffered[0])
        if any(set(values) != expected for values in buffered):
            raise RuntimeError('occluded-amodal QA scalar schema changed in-step')
        result = {}
        for name in sorted(expected):
            values = [torch.as_tensor(item[name]).detach().float() for item in buffered]
            if any(value.numel() != 1 for value in values):
                raise RuntimeError('occluded-amodal QA values must be scalar')
            stacked = torch.stack([value.reshape(()) for value in values])
            if not bool(torch.isfinite(stacked).all()):
                raise RuntimeError('occluded-amodal QA contains NaN or infinity')
            result[name] = float(stacked.mean().cpu())
        return result

    def save_logs(self):
        log_str = '\n'.join([
            f'{step}: {json.dumps(_status_log_value(log))}' for step, log in self.log
        ])

        if not hasattr(self, '_log_buffer'):
            self._log_buffer = []
        self._log_buffer.append(log_str)
        try:
            payload = '\n'.join(self._log_buffer) + '\n'
            ensure_min_free_space(
                self._log_file,
                estimated_write_bytes=len(payload.encode('utf-8')),
            )
            with open(self._log_file, 'w') as log_file:
                log_file.write(payload)
        except SpatialControlStorageError:
            raise
        except Exception as e:
            print(f'\033[93m[WARN] Failed to write log file: {e}\033[0m')

        log_show = [
            log for _, log in self.log
            if not dict_any(log, _log_leaf_is_nan)
        ]
        log_show = dict_reduce(log_show, _reduce_log_leaves)
        log_show = dict_flatten(log_show, sep='/')
        if self.writer is not None:
            for key, value in log_show.items():
                self.writer.add_scalar(key, value, self.step)

        if self.wandb_run is not None:
            wandb_log = {
                key: value
                for key, value in log_show.items()
                if not key.startswith('conditionwise_cfg/')
            }
            wandb_log['step'] = self.step
            self.wandb_run.log(wandb_log, step=self.step)

        self.log = []

    def publish_conditionwise_cfg_wandb_step(self, step, log):
        """Publish one exact CFG record before any same-step snapshot."""
        events = _conditionwise_cfg_log_events([(step, log)])
        if not events or self.wandb_run is None:
            return
        if len(events) != 1 or events[0][0] != int(step):
            raise RuntimeError('condition-wise CFG step publication differs')
        event_step, record = events[0]
        event = dict_flatten({'conditionwise_cfg': record}, sep='/')
        event['step'] = event_step
        self.wandb_run.log(event, step=event_step)

    def check_abort(self):
        """
        Check if training should be aborted due to certain conditions.
        """
        if self.mix_precision_dtype == torch.float16 and \
           self.mix_precision_mode == 'inflat_all' and \
           self.log_scale < 0:
            if self.is_master:
                print ('\n\n\033[91m')
                print (f'ABORT: log_scale in inflat_all mode is less than 0 at step {self.step}.')
                print ('This indicates that the model is diverging. You should look into the model and the data.')
                print ('\033[0m')
            self.save_coordinated(non_blocking=False)
            self._run_rank_zero_phase(
                self.save_logs,
                context=f'abort log write at step {self.step}',
            )
            raise ValueError('ABORT: log_scale in inflat_all mode is less than 0.')

    def run(self):
        """
        Run training.
        """
        if self.is_master:
            print('\nStarting training...')
        if self.i_sample != -1:
            try:
                self._run_rank_zero_phase(
                    lambda: self.snapshot_dataset(
                        num_samples=self.snapshot_num_samples,
                        batch_size=self.snapshot_batch_size,
                    ),
                    context='dataset snapshot',
                )
            except SpatialControlStorageError:
                raise
            except Exception as e:
                if self.is_master:
                    print(f'\033[93m[WARN] snapshot_dataset failed, skipping: {e}\033[0m')
                    torch.cuda.empty_cache()
        elif self.is_master:
            print('[INFO] i_sample=-1, all snapshots disabled.')

        if self.i_sample != -1:
            if self.step == 0:
                try:
                    self.snapshot(suffix='init', num_samples=self.snapshot_num_samples, batch_size=self.snapshot_batch_size)
                except SpatialControlStorageError:
                    raise
                except Exception as e:
                    if self.is_master:
                        print(f'\033[93m[WARN] snapshot (init) failed, skipping: {e}\033[0m')
                        torch.cuda.empty_cache()
            else:
                try:
                    self.snapshot(suffix=f'resume_step{self.step:07d}', num_samples=self.snapshot_num_samples, batch_size=self.snapshot_batch_size)
                except SpatialControlStorageError:
                    raise
                except Exception as e:
                    if self.is_master:
                        print(f'\033[93m[WARN] snapshot (resume) failed, skipping: {e}\033[0m')
                        torch.cuda.empty_cache()

        time_last_print = 0.0
        time_elapsed = 0.0


        pbar = tqdm(
                    total=self.max_steps,
                    initial=self.step,
                    disable=not self.is_master,
                    dynamic_ncols=True,
                    desc='Training',
                    unit='step',
                )


        while self.step < self.max_steps:
            time_start = time.time()

            self.poll_runtime_storage_floor()
            data_list = self.load_data()

            step_log = self.run_step(data_list)
            self.poll_spatial_control_debug_errors()

            time_end = time.time()
            time_elapsed += time_end - time_start

            self.step += 1

            if self.is_master:
                self.log.append((self.step, {}))
                self.log[-1][1]['time'] = {
                    'step': time_end - time_start,
                    'elapsed': time_elapsed,
                }
                if step_log is not None:
                    self.log[-1][1].update(step_log)
                if self.mix_precision_dtype == torch.float16:
                    if self.mix_precision_mode == 'amp':
                        self.log[-1][1]['scale'] = self.scaler.get_scale()
                    elif self.mix_precision_mode == 'inflat_all':
                        self.log[-1][1]['log_scale'] = self.log_scale

            if self.is_master and step_log is not None:
                self.publish_conditionwise_cfg_wandb_step(
                    self.step, self.log[-1][1]
                )

            if self.is_master:
                pbar.update(1)

                if step_log is not None:
                    pbar.set_postfix({
                        "Loss": step_log['loss']['loss']
                    })
                else:
                    print(f"No logging report exist!")


            if self.parallel_mode == 'ddp' and self.world_size > 1 and self.i_ddpcheck is not None and self.step % self.i_ddpcheck == 0:
                self.check_ddp()

            if self.i_sample != -1 and self.step % self.i_sample == 0:
                try:
                    self.snapshot(num_samples=self.snapshot_num_samples, batch_size=self.snapshot_batch_size)
                except SpatialControlStorageError:
                    raise
                except Exception as e:
                    if self.is_master:
                        pbar.write(f'\033[93m[WARN] snapshot at step {self.step} failed, skipping: {e}\033[0m')
                    try:
                        torch.cuda.empty_cache()
                    except Exception:
                        pass

            should_save = self.i_save != -1 and self.step % self.i_save == 0

            if self.step % self.i_log == 0:
                self._run_rank_zero_phase(
                    self.save_logs,
                    context=f'training log write at step {self.step}',
                )

            if should_save:
                self.save_coordinated()
            self.poll_checkpoint_writes()

            smoke_stop = os.environ.get(
                'SLAT_OCCLUSION_SMOKE_EXIT_AFTER_SAVE_STEP', ''
            )
            if smoke_stop:
                receipt = getattr(
                    self, 'slat_occlusion_execution_receipt', None
                )
                if (
                    not isinstance(receipt, dict)
                    or receipt.get('profile_id') != 'gpu0_smoke_v1'
                    or not smoke_stop.isdigit()
                ):
                    raise RuntimeError(
                        'SLAT smoke stop hook is valid only for gpu0_smoke_v1'
                    )
                if self.step == int(smoke_stop):
                    if not should_save:
                        raise RuntimeError(
                            'SLAT smoke stop step must be a checkpoint step'
                        )
                    self.poll_checkpoint_writes(wait=True)
                    break

            self.check_abort()

        if self.is_master:
            pbar.close()

        if self.i_sample != -1:
                try:
                    self.snapshot(suffix='final', num_samples=self.snapshot_num_samples, batch_size=self.snapshot_batch_size)
                except SpatialControlStorageError:
                    raise
                except Exception as e:
                    if self.is_master:
                        print(f'\033[93m[WARN] snapshot (final) failed, skipping: {e}\033[0m')
                torch.cuda.empty_cache()

        self.poll_checkpoint_writes(wait=True)
        if self.world_size > 1:
            dist.barrier()
        if self.is_master:
            if self.writer is not None:
                self.writer.close()
            print('Training finished.')

    def profile(self, wait=2, warmup=3, active=5):
        """
        Profile the training loop.
        """
        with torch.profiler.profile(
            schedule=torch.profiler.schedule(wait=wait, warmup=warmup, active=active, repeat=1),
            on_trace_ready=torch.profiler.tensorboard_trace_handler(os.path.join(self.output_dir, 'profile')),
            profile_memory=True,
            with_stack=True,
        ) as prof:
            for _ in range(wait + warmup + active):
                self.run_step()
                prof.step()
