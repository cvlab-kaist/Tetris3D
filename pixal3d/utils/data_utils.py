from typing import *
import copy
import math
import torch
import numpy as np
from torch.utils.data import Sampler, Dataset, DataLoader, DistributedSampler
import torch.distributed as dist


STRICT_SAMPLER_RESUME_POLICY = "strict"
ELASTIC_GLOBAL_CURSOR_RESUME_POLICY = "elastic_global_cursor_v1"
DATASET_EXTENSION_RESET_RESUME_POLICY = "dataset_extension_reset_v1"
SAMPLER_RESUME_POLICIES = frozenset(
    {
        STRICT_SAMPLER_RESUME_POLICY,
        ELASTIC_GLOBAL_CURSOR_RESUME_POLICY,
        DATASET_EXTENSION_RESET_RESUME_POLICY,
    }
)


def recursive_to_device(
    data: Any,
    device: torch.device,
    non_blocking: bool = False,
) -> Any:
    """
    Recursively move all tensors in a data structure to a device.
    """
    if hasattr(data, "to"):
        return data.to(device, non_blocking=non_blocking)
    elif isinstance(data, (list, tuple)):
        return type(data)(recursive_to_device(d, device, non_blocking) for d in data)
    elif isinstance(data, dict):
        return {k: recursive_to_device(v, device, non_blocking) for k, v in data.items()}
    else:
        return data


def load_balanced_group_indices(
    load: List[int],
    num_groups: int,
    equal_size: bool = False,
) -> List[List[int]]:
    """
    Split indices into groups with balanced load.
    """
    if equal_size:
        group_size = len(load) // num_groups
    indices = np.argsort(load)[::-1]
    groups = [[] for _ in range(num_groups)]
    group_load = np.zeros(num_groups)
    for idx in indices:
        min_group_idx = np.argmin(group_load)
        groups[min_group_idx].append(idx)
        if equal_size and len(groups[min_group_idx]) == group_size:
            group_load[min_group_idx] = float('inf')
        else:
            group_load[min_group_idx] += load[idx]
    return groups


def cycle(data_loader: DataLoader) -> Iterator:
    while True:
        for data in data_loader:
            if isinstance(data_loader.sampler, ResumableSampler):
                data_loader.sampler.idx += data_loader.batch_size   # type: ignore[attr-defined]
            yield data
        if isinstance(data_loader.sampler, DistributedSampler):
            data_loader.sampler.epoch += 1
        if isinstance(data_loader.sampler, ResumableSampler):
            data_loader.sampler.epoch += 1
            data_loader.sampler.idx = 0


class ResumableSampler(Sampler):
    """Distributed sampler that is resumable."""

    def __init__(
        self,
        dataset: Dataset,
        shuffle: bool = True,
        seed: int = 0,
        drop_last: bool = False,
        resume_policy: str = STRICT_SAMPLER_RESUME_POLICY,
    ) -> None:
        self.dataset = dataset
        self.epoch = 0
        self.idx = 0
        self.drop_last = drop_last
        self.world_size = dist.get_world_size() if dist.is_initialized() else 1
        self.rank = dist.get_rank() if dist.is_initialized() else 0
        if self.drop_last and len(self.dataset) % self.world_size != 0:  # type: ignore[arg-type]
            self.num_samples = math.ceil(
                (len(self.dataset) - self.world_size) / self.world_size  # type: ignore[arg-type]
            )
        else:
            self.num_samples = math.ceil(len(self.dataset) / self.world_size)  # type: ignore[arg-type]
        self.total_size = self.num_samples * self.world_size
        self.shuffle = shuffle
        self.seed = seed
        if resume_policy not in SAMPLER_RESUME_POLICIES:
            raise ValueError(
                "resume_policy must be one of "
                f"{sorted(SAMPLER_RESUME_POLICIES)}, got {resume_policy!r}"
            )
        self.resume_policy = resume_policy
        self.last_resume_migration: Optional[dict[str, Any]] = None
        self._resume_migration_history: list[dict[str, Any]] = []
        self._resume_context = None

    def set_resume_context(
        self,
        *,
        batch_size_per_gpu: int,
        batch_split: int,
        dataloader_drop_last: bool,
    ) -> None:
        """Attach trainer fields that determine an exact COMOB resume stream."""
        if (
            isinstance(batch_size_per_gpu, bool)
            or not isinstance(batch_size_per_gpu, int)
            or batch_size_per_gpu <= 0
        ):
            raise ValueError("batch_size_per_gpu must be a positive integer")
        if (
            isinstance(batch_split, bool)
            or not isinstance(batch_split, int)
            or batch_split <= 0
        ):
            raise ValueError("batch_split must be a positive integer")
        if not isinstance(dataloader_drop_last, bool):
            raise TypeError("dataloader_drop_last must be bool")
        self._resume_context = {
            "batch_size_per_gpu": batch_size_per_gpu,
            "batch_split": batch_split,
            "dataloader_drop_last": dataloader_drop_last,
        }

    def _global_epoch_indices(self, epoch: Optional[int] = None) -> List[int]:
        """Return the deterministic padded/dropped global epoch order."""
        epoch = self.epoch if epoch is None else epoch
        if isinstance(epoch, bool) or not isinstance(epoch, int) or epoch < 0:
            raise ValueError("epoch must be a non-negative integer")
        if self.shuffle:
            generator = torch.Generator()
            generator.manual_seed(self.seed + epoch)
            indices = torch.randperm(
                len(self.dataset), generator=generator
            ).tolist()  # type: ignore[arg-type]
        else:
            indices = list(range(len(self.dataset)))  # type: ignore[arg-type]
        if not self.drop_last:
            padding_size = self.total_size - len(indices)
            if padding_size <= len(indices):
                indices += indices[:padding_size]
            else:
                indices += (
                    indices * math.ceil(padding_size / len(indices))
                )[:padding_size]
        else:
            indices = indices[: self.total_size]
        if len(indices) != self.total_size:
            raise RuntimeError("sampler global epoch order has an invalid size")
        return indices

    def rank_epoch_indices(self, epoch: Optional[int] = None) -> List[int]:
        """Return this rank's full expected partition before resume slicing."""
        indices = self._global_epoch_indices(epoch)
        return indices[self.rank : self.total_size : self.world_size]

    def resume_identity(self) -> Optional[dict[str, Any]]:
        """Return fail-closed identity only for datasets that opt into it."""
        dataset_identity = getattr(self.dataset, "resume_identity", None)
        if callable(dataset_identity):
            dataset_identity = dataset_identity()
        if dataset_identity is None:
            return None
        if self._resume_context is None:
            raise RuntimeError(
                "dataset requires sampler resume identity, but trainer context "
                "was not attached"
            )
        identity = {
            "version": "pixal3d-resumable-sampler-v2",
            "sampler_class": self.__class__.__name__,
            "dataset": dataset_identity,
            "dataset_length": len(self.dataset),
            "seed": self.seed,
            "shuffle": self.shuffle,
            "sampler_drop_last": self.drop_last,
            "world_size": self.world_size,
            **self._resume_context,
        }
        if isinstance(self, BalancedResumableSampler):
            identity["balanced_batch_size"] = self.batch_size
        return identity

    def __iter__(self) -> Iterator:
        indices = self.rank_epoch_indices()

        indices = indices[self.idx:]

        return iter(indices)

    def __len__(self) -> int:
        return self.num_samples

    def state_dict(self) -> dict[str, Any]:
        state: dict[str, Any] = {
            'epoch': self.epoch,
            'idx': self.idx,
        }
        identity = self.resume_identity()
        if identity is not None:
            state["resume_identity"] = identity
            state["global_cursor"] = self.idx * self.world_size
            if self._resume_migration_history:
                state["resume_migration_history"] = copy.deepcopy(
                    self._resume_migration_history
                )
        return state

    @staticmethod
    def _num_samples_for_identity(identity: Mapping[str, Any]) -> int:
        dataset_length = identity.get("dataset_length")
        world_size = identity.get("world_size")
        drop_last = identity.get("sampler_drop_last")
        if (
            isinstance(dataset_length, bool)
            or not isinstance(dataset_length, int)
            or dataset_length <= 0
            or isinstance(world_size, bool)
            or not isinstance(world_size, int)
            or world_size <= 0
            or not isinstance(drop_last, bool)
        ):
            raise RuntimeError("sampler resume identity has invalid sizing fields")
        if drop_last and dataset_length % world_size != 0:
            return math.ceil((dataset_length - world_size) / world_size)
        return math.ceil(dataset_length / world_size)

    @staticmethod
    def _elastic_identity_difference(
        saved: Mapping[str, Any],
        current: Mapping[str, Any],
    ) -> dict[str, tuple[Any, Any]]:
        """Return allowed runtime-topology differences after strict fields match."""
        elastic_fields = {
            "world_size",
            "batch_size_per_gpu",
            "batch_split",
        }
        saved_strict = {
            key: value for key, value in saved.items() if key not in elastic_fields
        }
        current_strict = {
            key: value for key, value in current.items() if key not in elastic_fields
        }
        if saved_strict != current_strict:
            raise RuntimeError(
                "COMOB elastic sampler resume strict identity mismatch: "
                f"saved={saved_strict!r}, current={current_strict!r}"
            )
        return {
            key: (saved.get(key), current.get(key))
            for key in sorted(elastic_fields)
            if saved.get(key) != current.get(key)
        }

    def _validated_state_dict(self, state_dict):
        """Validate resume state and return normalized values without mutation."""
        if not isinstance(state_dict, Mapping):
            raise TypeError("sampler state_dict must be a mapping")
        current_identity = self.resume_identity()
        saved_identity = state_dict.get("resume_identity")
        if current_identity is not None:
            if saved_identity is None:
                raise RuntimeError(
                    "COMOB resume checkpoint lacks required sampler identity"
                )
            if not isinstance(saved_identity, Mapping):
                raise RuntimeError("COMOB sampler resume identity must be a mapping")
        elif saved_identity is not None:
            raise RuntimeError(
                "checkpoint has a dataset resume identity but current dataset does not"
            )
        epoch = state_dict.get("epoch")
        idx = state_dict.get("idx")
        if isinstance(epoch, bool) or not isinstance(epoch, int) or epoch < 0:
            raise ValueError("sampler checkpoint epoch is invalid")
        if isinstance(idx, bool) or not isinstance(idx, int) or idx < 0:
            raise ValueError("sampler checkpoint idx is invalid")

        migration: Optional[dict[str, Any]] = None
        comparison_saved_identity = saved_identity
        if current_identity is not None and saved_identity != current_identity:
            saved_dataset_identity = saved_identity.get("dataset")
            current_dataset_identity = current_identity.get("dataset")
            compatibility_validator = getattr(
                self.dataset,
                "validate_sampler_resume_identity_compatibility",
                None,
            )
            if (
                saved_dataset_identity != current_dataset_identity
                and callable(compatibility_validator)
                and compatibility_validator(
                    saved_dataset_identity,
                    current_dataset_identity,
                )
                is True
            ):
                comparison_saved_identity = copy.deepcopy(saved_identity)
                comparison_saved_identity["dataset"] = copy.deepcopy(
                    current_dataset_identity
                )

        if (
            current_identity is not None
            and comparison_saved_identity != current_identity
        ):
            if self.resume_policy != ELASTIC_GLOBAL_CURSOR_RESUME_POLICY:
                raise RuntimeError(
                    "COMOB sampler resume identity mismatch: "
                    f"saved={saved_identity!r}, current={current_identity!r}"
                )
            if type(self) is not ResumableSampler:
                raise RuntimeError(
                    "elastic global-cursor resume supports ResumableSampler only"
                )
            differences = self._elastic_identity_difference(
                comparison_saved_identity,
                current_identity,
            )
            saved_num_samples = self._num_samples_for_identity(saved_identity)
            if idx > saved_num_samples:
                raise ValueError(
                    "sampler checkpoint idx is outside the saved rank partition"
                )
            saved_world_size = int(saved_identity["world_size"])
            derived_global_cursor = idx * saved_world_size
            global_cursor = state_dict.get(
                "global_cursor", derived_global_cursor
            )
            if (
                isinstance(global_cursor, bool)
                or not isinstance(global_cursor, int)
                or global_cursor != derived_global_cursor
            ):
                raise RuntimeError(
                    "sampler checkpoint global_cursor is inconsistent with "
                    "idx and saved world_size"
                )
            dataset_length = int(saved_identity["dataset_length"])
            if global_cursor > dataset_length:
                raise RuntimeError(
                    "elastic sampler resume cannot migrate a cursor inside "
                    "world-size-dependent padding"
                )
            if global_cursor % self.world_size != 0:
                raise RuntimeError(
                    "elastic sampler global cursor is not divisible by the new "
                    f"world_size: cursor={global_cursor}, world_size={self.world_size}"
                )
            new_idx = global_cursor // self.world_size
            if new_idx > self.num_samples:
                raise RuntimeError(
                    "elastic sampler cursor is outside the new rank partition"
                )
            migration = {
                "version": ELASTIC_GLOBAL_CURSOR_RESUME_POLICY,
                "epoch": epoch,
                "global_cursor": global_cursor,
                "differences": {
                    key: {"saved": values[0], "current": values[1]}
                    for key, values in differences.items()
                },
                "saved_idx_per_rank": idx,
                "current_idx_per_rank": new_idx,
                "saved_global_batch_size": (
                    int(saved_identity["world_size"])
                    * int(saved_identity["batch_size_per_gpu"])
                ),
                "current_global_batch_size": (
                    int(current_identity["world_size"])
                    * int(current_identity["batch_size_per_gpu"])
                ),
            }
            idx = new_idx
        elif idx > self.num_samples:
            raise ValueError("sampler checkpoint idx is outside this rank partition")

        history = state_dict.get("resume_migration_history", [])
        if not isinstance(history, list) or not all(
            isinstance(row, Mapping) for row in history
        ):
            raise RuntimeError("sampler resume migration history is invalid")
        return epoch, idx, migration, copy.deepcopy(history)

    def validate_state_dict_identity(self, state_dict) -> None:
        """Fail before any trainer state is mutated by an incompatible resume."""
        self._validated_state_dict(state_dict)

    def load_state_dict(self, state_dict):
        epoch, idx, migration, history = self._validated_state_dict(state_dict)
        self.epoch = epoch
        self.idx = idx
        self._resume_migration_history = history
        self.last_resume_migration = migration
        if migration is not None:
            self._resume_migration_history.append(copy.deepcopy(migration))
            if self.rank == 0:
                print(
                    "[INFO] Elastic sampler resume applied: "
                    f"global_cursor={migration['global_cursor']}, "
                    f"idx_per_rank={migration['saved_idx_per_rank']}->"
                    f"{migration['current_idx_per_rank']}, "
                    f"global_batch={migration['saved_global_batch_size']}->"
                    f"{migration['current_global_batch_size']}",
                    flush=True,
                )

class BalancedResumableSampler(ResumableSampler):
    """Distributed sampler that is resumable and balances the load among the processes."""

    def __init__(
        self,
        dataset: Dataset,
        shuffle: bool = True,
        seed: int = 0,
        drop_last: bool = False,
        batch_size: int = 1,
    ) -> None:
        assert hasattr(dataset, 'loads'), 'Dataset must have "loads" attribute to use BalancedResumableSampler'
        super().__init__(dataset, shuffle, seed, drop_last)
        self.batch_size = batch_size
        self.loads = dataset.loads

    def __iter__(self) -> Iterator:
        if self.shuffle:
            g = torch.Generator()
            g.manual_seed(self.seed + self.epoch)
            indices = torch.randperm(len(self.dataset), generator=g).tolist()  # type: ignore[arg-type]
        else:
            indices = list(range(len(self.dataset)))  # type: ignore[arg-type]

        if not self.drop_last:
            padding_size = self.total_size - len(indices)
            if padding_size <= len(indices):
                indices += indices[:padding_size]
            else:
                indices += (indices * math.ceil(padding_size / len(indices)))[
                    :padding_size
                ]
        else:
            indices = indices[: self.total_size]
        assert len(indices) == self.total_size

        num_batches = len(indices) // (self.batch_size * self.world_size)
        balanced_indices = []
        for i in range(num_batches):
            start_idx = i * self.batch_size * self.world_size
            end_idx = (i + 1) * self.batch_size * self.world_size
            batch_indices = indices[start_idx:end_idx]
            batch_loads = [self.loads[idx] for idx in batch_indices]
            groups = load_balanced_group_indices(batch_loads, self.world_size, equal_size=True)
            balanced_indices.extend([batch_indices[j] for j in groups[self.rank]])

        indices = balanced_indices[self.idx:]

        return iter(indices)
