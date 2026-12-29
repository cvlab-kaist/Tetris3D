"""Task-local load-balanced sampler for exact Shape-SLat 3:7 streams."""

from __future__ import annotations

import hashlib
import json
from typing import Any, Iterator, Mapping

import torch

from .data_utils import ResumableSampler


SAMPLER_SCHEMA = "slat-occluded-amodal-balanced-resumable-sampler-v1"


class SlatOccludedAmodalSamplerError(RuntimeError):
    """Raised before stream mutation when the active sampler contract differs."""


class SlatOccludedAmodalBalancedResumableSamplerV1(ResumableSampler):
    """Balance each global batch with a stable, quota-aware total order."""

    def __init__(
        self,
        dataset,
        *,
        local_batch_size: int,
        batch_split: int,
        shuffle: bool = True,
        seed: int = 0,
        drop_last: bool = False,
    ) -> None:
        if not hasattr(dataset, "loads") or not hasattr(dataset, "sample_key_at"):
            raise SlatOccludedAmodalSamplerError(
                "active dataset must expose loads and sample_key_at"
            )
        if (
            isinstance(local_batch_size, bool)
            or int(local_batch_size) <= 0
            or isinstance(batch_split, bool)
            or int(batch_split) <= 0
        ):
            raise SlatOccludedAmodalSamplerError(
                "local_batch_size and batch_split must be positive"
            )
        if drop_last:
            raise SlatOccludedAmodalSamplerError(
                "active sampler forbids sampler-level tail dropping"
            )
        super().__init__(
            dataset,
            shuffle=shuffle,
            seed=seed,
            drop_last=False,
        )
        self.local_batch_size = int(local_batch_size)
        self.batch_split = int(batch_split)
        self.global_batch_size = self.local_batch_size * self.world_size
        if len(dataset) % self.global_batch_size:
            raise SlatOccludedAmodalSamplerError(
                "dataset length must divide the exact global batch"
            )
        if self.num_samples != len(dataset) // self.world_size:
            raise SlatOccludedAmodalSamplerError("sampler would pad the stream")
        self.loads = tuple(int(value) for value in dataset.loads)
        if len(self.loads) != len(dataset) or any(value <= 0 for value in self.loads):
            raise SlatOccludedAmodalSamplerError("dataset load inventory differs")
        self.set_resume_context(
            batch_size_per_gpu=self.local_batch_size,
            batch_split=self.batch_split,
            dataloader_drop_last=True,
        )

    def _global_permutation(self, epoch: int | None = None) -> list[int]:
        selected_epoch = self.epoch if epoch is None else int(epoch)
        if selected_epoch < 0:
            raise SlatOccludedAmodalSamplerError("epoch must be non-negative")
        if not self.shuffle:
            return list(range(len(self.dataset)))
        generator = torch.Generator()
        generator.manual_seed(self.seed + selected_epoch)
        return torch.randperm(len(self.dataset), generator=generator).tolist()

    def all_rank_epoch_indices(self, epoch: int | None = None) -> list[list[int]]:
        permutation = self._global_permutation(epoch)
        rank_streams = [[] for _ in range(self.world_size)]
        for chunk_start in range(0, len(permutation), self.global_batch_size):
            chunk = permutation[chunk_start : chunk_start + self.global_batch_size]
            if len(chunk) != self.global_batch_size:
                raise SlatOccludedAmodalSamplerError("global chunk has a tail")
            ordered = sorted(
                enumerate(chunk),
                key=lambda item: (-self.loads[item[1]], item[0]),
            )
            assigned_count = [0] * self.world_size
            assigned_load = [0] * self.world_size
            chunk_ranks = [[] for _ in range(self.world_size)]
            for _, dataset_index in ordered:
                candidates = [
                    rank
                    for rank in range(self.world_size)
                    if assigned_count[rank] < self.local_batch_size
                ]
                if not candidates:
                    raise SlatOccludedAmodalSamplerError(
                        "quota-aware assignment exhausted ranks early"
                    )
                rank = min(candidates, key=lambda item: (assigned_load[item], item))
                chunk_ranks[rank].append(dataset_index)
                assigned_count[rank] += 1
                assigned_load[rank] += self.loads[dataset_index]
            if assigned_count != [self.local_batch_size] * self.world_size:
                raise SlatOccludedAmodalSamplerError("rank quota was not exact")
            for rank in range(self.world_size):
                rank_streams[rank].extend(chunk_ranks[rank])
        expected = len(self.dataset) // self.world_size
        if any(len(stream) != expected for stream in rank_streams):
            raise SlatOccludedAmodalSamplerError("rank stream lengths differ")
        flattened = [value for stream in rank_streams for value in stream]
        if len(flattened) != len(set(flattened)) or set(flattened) != set(permutation):
            raise SlatOccludedAmodalSamplerError("rank partition is not bijective")
        return rank_streams

    def rank_epoch_indices(self, epoch: int | None = None) -> list[int]:
        return self.all_rank_epoch_indices(epoch)[self.rank]

    def __iter__(self) -> Iterator[int]:
        return iter(self.rank_epoch_indices()[self.idx :])

    def resume_identity(self) -> Mapping[str, Any]:
        dataset_identity = self.dataset.resume_identity()
        if not isinstance(dataset_identity, Mapping):
            raise SlatOccludedAmodalSamplerError("dataset resume identity is missing")
        return {
            "version": SAMPLER_SCHEMA,
            "sampler_class": self.__class__.__name__,
            "dataset": dict(dataset_identity),
            "dataset_length": len(self.dataset),
            "seed": self.seed,
            "shuffle": self.shuffle,
            "sampler_drop_last": False,
            "world_size": self.world_size,
            "batch_size_per_gpu": self.local_batch_size,
            "batch_split": self.batch_split,
            "dataloader_drop_last": True,
            "global_batch_size": self.global_batch_size,
            "balance_item_order": ["negative_load", "global_chunk_position"],
            "destination_order": ["current_load", "rank_index"],
            "destination_candidates": "assigned_count_lt_local_batch_size",
        }

    @staticmethod
    def _digest_strings(values: list[str]) -> str:
        payload = "".join(f"{len(value.encode('utf-8'))}:" + value for value in values)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def epoch_receipt(self, epoch: int | None = None) -> dict[str, Any]:
        """Describe the exact permutation and rank streams for audits/resume."""
        selected_epoch = self.epoch if epoch is None else int(epoch)
        permutation = self._global_permutation(selected_epoch)
        streams = self.all_rank_epoch_indices(selected_epoch)
        sample_key = self.dataset.sample_key_at
        permutation_keys = [sample_key(index) for index in permutation]
        receipt = {
            "schema_version": "slat-occluded-amodal-sampler-epoch-receipt-v1",
            "epoch": selected_epoch,
            "sampler_identity": dict(self.resume_identity()),
            "permutation_index_sha256": hashlib.sha256(
                json.dumps(permutation, separators=(",", ":")).encode("ascii")
            ).hexdigest(),
            "permutation_sample_key_sha256": self._digest_strings(permutation_keys),
            "first_global_16_sample_keys": permutation_keys[:16],
            "rank_streams": [],
        }
        for rank, stream in enumerate(streams):
            keys = [sample_key(index) for index in stream]
            variants = [self.dataset.variant_at(index) for index in stream]
            receipt["rank_streams"].append(
                {
                    "rank": rank,
                    "sample_count": len(stream),
                    "sample_key_sha256": self._digest_strings(keys),
                    "load_sum": sum(self.loads[index] for index in stream),
                    "variant_count": {
                        "complete": variants.count("complete"),
                        "partial": variants.count("partial"),
                    },
                    "first_16_sample_keys": keys[:16],
                }
            )
        return receipt

    def _cursor_receipt(self, *, epoch: int, idx: int) -> dict[str, Any]:
        streams = self.all_rank_epoch_indices(epoch)
        if idx < 0 or any(idx > len(stream) for stream in streams):
            raise SlatOccludedAmodalSamplerError(
                "active sampler cursor lies outside a rank stream"
            )
        physical_pairs = len(self.dataset) // 10
        complete = int(epoch) * physical_pairs * 3
        partial = int(epoch) * physical_pairs * 7
        rank_rows = []
        for rank, stream in enumerate(streams):
            keys = [self.dataset.sample_key_at(index) for index in stream]
            consumed = stream[:idx]
            variants = [self.dataset.variant_at(index) for index in consumed]
            complete += variants.count("complete")
            partial += variants.count("partial")
            rank_rows.append(
                {
                    "rank": rank,
                    "ordered_stream_sha256": self._digest_strings(keys),
                    "next_16_sample_keys": keys[idx : idx + 16],
                }
            )
        return {
            "schema_version": "slat-occluded-amodal-sampler-cursor-v1",
            "epoch": int(epoch),
            "idx_per_rank": int(idx),
            "global_consumed_variant_count": {
                "complete": complete,
                "partial": partial,
            },
            "rank_streams": rank_rows,
        }

    def state_dict(self) -> dict[str, Any]:
        """Bind next keys and 3:7 cumulative counts into native checkpoints."""
        state = super().state_dict()
        state["active_cursor_receipt"] = self._cursor_receipt(
            epoch=self.epoch, idx=self.idx
        )
        return state

    def _validate_active_state(self, state_dict: Mapping[str, Any]) -> None:
        super().validate_state_dict_identity(state_dict)
        epoch = state_dict.get("epoch")
        idx = state_dict.get("idx")
        expected = self._cursor_receipt(epoch=int(epoch), idx=int(idx))
        if state_dict.get("active_cursor_receipt") != expected:
            raise SlatOccludedAmodalSamplerError(
                "active sampler next-key/count receipt differs"
            )

    def validate_state_dict_identity(self, state_dict) -> None:
        self._validate_active_state(state_dict)

    def load_state_dict(self, state_dict) -> None:
        self._validate_active_state(state_dict)
        super().load_state_dict(state_dict)


__all__ = [
    "SAMPLER_SCHEMA",
    "SlatOccludedAmodalBalancedResumableSamplerV1",
    "SlatOccludedAmodalSamplerError",
]
