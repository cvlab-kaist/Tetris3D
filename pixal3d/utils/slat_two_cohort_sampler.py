"""Epoch-aware load-balanced sampler for the Shape-SLat two-cohort stream."""

from __future__ import annotations

import hashlib
import struct
from typing import Any, Iterator, Mapping, Sequence

import torch

from .data_utils import ResumableSampler
from .slat_occluded_amodal_contract import canonical_sha256
from .slat_two_cohort_contract import (
    CURSOR_RECEIPT_SCHEMA,
    EPOCH_RECEIPT_SCHEMA,
    SAMPLER_IDENTITY_SCHEMA,
)


PROBE_OVERRIDE_ALGORITHM = (
    "stable-front-listed-logical-indices-preserve-relative-order-v1"
)


class SLatTwoCohortSamplerError(RuntimeError):
    """Fail-closed sampler contract error raised before cursor mutation."""


def _u64_digest(values: Sequence[int]) -> str:
    digest = hashlib.sha256()
    for value in values:
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise SLatTwoCohortSamplerError("u64 receipt value is invalid")
        digest.update(struct.pack(">Q", value))
    return digest.hexdigest()


def _framed_key_digest(values: Sequence[str]) -> str:
    digest = hashlib.sha256()
    for value in values:
        payload = value.encode("utf-8")
        digest.update(str(len(payload)).encode("ascii"))
        digest.update(b":")
        digest.update(payload)
    return digest.hexdigest()


class SLatTwoCohortBalancedResumableSampler(ResumableSampler):

    def __init__(
        self,
        dataset,
        *,
        local_batch_size: int,
        batch_split: int,
        execution_identity_sha256: str,
        shuffle: bool = True,
        seed: int = 20260815,
        drop_last: bool = False,
    ) -> None:
        required = (
            "token_load_at", "sample_key_at", "variant_at", "cohort_at",
            "resume_identity",
        )
        if any(not callable(getattr(dataset, name, None)) for name in required):
            raise SLatTwoCohortSamplerError("v2 dataset API is incomplete")
        if hasattr(dataset, "loads"):
            raise SLatTwoCohortSamplerError("v2 dataset must not expose static loads")
        if (
            isinstance(local_batch_size, bool)
            or not isinstance(local_batch_size, int)
            or local_batch_size <= 0
            or isinstance(batch_split, bool)
            or not isinstance(batch_split, int)
            or batch_split <= 0
        ):
            raise SLatTwoCohortSamplerError("batch size/split must be positive")
        if drop_last:
            raise SLatTwoCohortSamplerError("sampler-level tail dropping is forbidden")
        if (
            not isinstance(execution_identity_sha256, str)
            or len(execution_identity_sha256) != 64
        ):
            raise SLatTwoCohortSamplerError("execution identity is not SHA-256")
        try:
            bytes.fromhex(execution_identity_sha256)
        except ValueError as exc:
            raise SLatTwoCohortSamplerError(
                "execution identity is not SHA-256"
            ) from exc
        super().__init__(dataset, shuffle=shuffle, seed=seed, drop_last=False)
        self.local_batch_size = local_batch_size
        self.batch_split = batch_split
        self.execution_identity_sha256 = execution_identity_sha256
        self.global_batch_size = self.world_size * self.local_batch_size
        if len(dataset) % self.global_batch_size:
            raise SLatTwoCohortSamplerError("logical epoch has a global-batch tail")
        if self.num_samples != len(dataset) // self.world_size:
            raise SLatTwoCohortSamplerError("sampler would pad the logical epoch")
        self.set_resume_context(
            batch_size_per_gpu=local_batch_size,
            batch_split=batch_split,
            dataloader_drop_last=True,
        )
        self.gpu0_probe_sequence = tuple(
            dict(row) for row in getattr(dataset, "gpu0_probe_sequence", ())
        )
        self.probe_override_algorithm = getattr(
            dataset, "probe_override_algorithm", None
        )
        if self.gpu0_probe_sequence:
            if (
                self.world_size != 1
                or self.local_batch_size != 1
                or self.probe_override_algorithm != PROBE_OVERRIDE_ALGORITHM
            ):
                raise SLatTwoCohortSamplerError("GPU0 probe override profile differs")
            if len(self.gpu0_probe_sequence) != 2:
                raise SLatTwoCohortSamplerError("GPU0 probe must contain two rows")
            for step, row in enumerate(self.gpu0_probe_sequence, start=1):
                if set(row) != {
                    "step", "epoch", "logical_index", "pair_key", "sample_key",
                    "variant", "partial_eligible", "selection_category",
                } or row["step"] != step or row["epoch"] != 0:
                    raise SLatTwoCohortSamplerError("GPU0 probe row schema differs")
                logical = int(row["logical_index"])
                if dataset.sample_key_at(logical, 0) != row["sample_key"]:
                    raise SLatTwoCohortSamplerError("GPU0 expected sample key differs")
        elif self.probe_override_algorithm is not None:
            raise SLatTwoCohortSamplerError("probe algorithm lacks a sequence")
        self._epoch_cache: dict[int, tuple[tuple[int, ...], ...]] = {}
        self._cohort_epoch_count_cache: dict[int, dict[str, int]] = {}

    def _global_permutation(self, epoch: int | None = None) -> list[int]:
        selected_epoch = self.epoch if epoch is None else int(epoch)
        if selected_epoch < 0:
            raise SLatTwoCohortSamplerError("epoch must be non-negative")
        if self.shuffle:
            generator = torch.Generator()
            generator.manual_seed(self.seed + selected_epoch)
            result = torch.randperm(len(self.dataset), generator=generator).tolist()
        else:
            result = list(range(len(self.dataset)))
        if selected_epoch == 0 and self.gpu0_probe_sequence:
            front = [int(row["logical_index"]) for row in self.gpu0_probe_sequence]
            if len(set(front)) != len(front) or any(
                index < 0 or index >= len(self.dataset) for index in front
            ):
                raise SLatTwoCohortSamplerError("GPU0 probe logical indices differ")
            selected = set(front)
            result = front + [index for index in result if index not in selected]
        return result

    def all_rank_epoch_indices(self, epoch: int | None = None) -> list[list[int]]:
        selected_epoch = self.epoch if epoch is None else int(epoch)
        cached = self._epoch_cache.get(selected_epoch)
        if cached is not None:
            return [list(stream) for stream in cached]
        permutation = self._global_permutation(selected_epoch)
        rank_streams: list[list[int]] = [[] for _ in range(self.world_size)]
        for start in range(0, len(permutation), self.global_batch_size):
            chunk = permutation[start : start + self.global_batch_size]
            if len(chunk) != self.global_batch_size:
                raise SLatTwoCohortSamplerError("global chunk has a tail")
            ordered = sorted(
                enumerate(chunk),
                key=lambda item: (
                    -int(self.dataset.token_load_at(item[1], selected_epoch)),
                    item[0],
                ),
            )
            assigned_count = [0] * self.world_size
            assigned_load = [0] * self.world_size
            chunk_ranks: list[list[int]] = [[] for _ in range(self.world_size)]
            for _, logical_index in ordered:
                candidates = [
                    rank
                    for rank in range(self.world_size)
                    if assigned_count[rank] < self.local_batch_size
                ]
                if not candidates:
                    raise SLatTwoCohortSamplerError("rank quota exhausted early")
                rank = min(candidates, key=lambda item: (assigned_load[item], item))
                chunk_ranks[rank].append(logical_index)
                assigned_count[rank] += 1
                assigned_load[rank] += int(
                    self.dataset.token_load_at(logical_index, selected_epoch)
                )
            if assigned_count != [self.local_batch_size] * self.world_size:
                raise SLatTwoCohortSamplerError("rank quota is not exact")
            for rank in range(self.world_size):
                rank_streams[rank].extend(chunk_ranks[rank])
        expected = len(self.dataset) // self.world_size
        if any(len(stream) != expected for stream in rank_streams):
            raise SLatTwoCohortSamplerError("rank stream lengths differ")
        flattened = [index for stream in rank_streams for index in stream]
        if len(set(flattened)) != len(self.dataset) or set(flattened) != set(
            permutation
        ):
            raise SLatTwoCohortSamplerError("rank partition is not bijective")
        frozen = tuple(tuple(stream) for stream in rank_streams)
        self._epoch_cache = {selected_epoch: frozen}
        return [list(stream) for stream in frozen]

    def rank_epoch_indices(self, epoch: int | None = None) -> list[int]:
        return self.all_rank_epoch_indices(epoch)[self.rank]

    def __iter__(self) -> Iterator[tuple[int, int]]:
        epoch, idx = self._normalized_cursor(self.epoch, self.idx)
        stream = self.rank_epoch_indices(epoch)
        return iter((epoch, logical_index) for logical_index in stream[idx:])

    def resume_identity(self) -> Mapping[str, Any]:
        dataset_identity = self.dataset.resume_identity()
        value = {
            "schema_version": SAMPLER_IDENTITY_SCHEMA,
            "sampler_class": self.__class__.__name__,
            "dataset_identity": dict(dataset_identity),
            "schedule_identity_sha256": self.dataset.schedule.identity_sha256,
            "dataset_length": len(self.dataset),
            "seed": self.seed,
            "shuffle": self.shuffle,
            "sampler_drop_last": False,
            "world_size": self.world_size,
            "batch_size_per_gpu": self.local_batch_size,
            "batch_split": self.batch_split,
            "dataloader_drop_last": True,
            "global_batch_size": self.global_batch_size,
            "execution_identity_sha256": self.execution_identity_sha256,
            "gpu0_probe_sequence": [dict(row) for row in self.gpu0_probe_sequence],
            "probe_override_algorithm": self.probe_override_algorithm,
        }
        return value

    def epoch_receipt(self, epoch: int | None = None) -> dict[str, Any]:
        selected_epoch = self.epoch if epoch is None else int(epoch)
        permutation = self._global_permutation(selected_epoch)
        streams = self.all_rank_epoch_indices(selected_epoch)
        permutation_keys = [
            self.dataset.sample_key_at(index, selected_epoch) for index in permutation
        ]
        body: dict[str, Any] = {
            "schema_version": EPOCH_RECEIPT_SCHEMA,
            "epoch": selected_epoch,
            "schedule_identity_sha256": self.dataset.schedule.identity_sha256,
            "sampler_identity": dict(self.resume_identity()),
            "complete_offset": self.dataset.schedule.offset_at(
                selected_epoch, variant="complete"
            ),
            "partial_offset": self.dataset.schedule.offset_at(
                selected_epoch, variant="partial"
            ),
            "permutation_index_u64be_sha256": _u64_digest(permutation),
            "permutation_sample_key_framed_sha256": _framed_key_digest(
                permutation_keys
            ),
            "first_global_16_sample_keys": permutation_keys[:16],
            "rank_streams": [],
        }
        for rank, stream in enumerate(streams):
            keys = [
                self.dataset.sample_key_at(index, selected_epoch) for index in stream
            ]
            loads = [
                int(self.dataset.token_load_at(index, selected_epoch))
                for index in stream
            ]
            variants = [self.dataset.variant_at(index) for index in stream]
            body["rank_streams"].append(
                {
                    "rank": rank,
                    "sample_count": len(stream),
                    "sample_key_framed_sha256": _framed_key_digest(keys),
                    "token_load_u64be_sha256": _u64_digest(loads),
                    "load_sum": sum(loads),
                    "variant_counts": {
                        "complete": variants.count("complete"),
                        "partial": variants.count("partial"),
                    },
                    "first_16_sample_keys": keys[:16],
                }
            )
        return {**body, "identity_sha256": canonical_sha256(body)}

    def _normalized_cursor(self, epoch: int, idx: int) -> tuple[int, int]:
        if epoch < 0 or idx < 0:
            raise SLatTwoCohortSamplerError("cursor is negative")
        rank_length = len(self.dataset) // self.world_size
        if idx > rank_length:
            raise SLatTwoCohortSamplerError("cursor exceeds rank stream")
        return (epoch + 1, 0) if idx == rank_length else (epoch, idx)

    def cursor_receipt(self, *, epoch: int, idx: int) -> dict[str, Any]:
        selected_epoch, selected_idx = self._normalized_cursor(int(epoch), int(idx))
        streams = self.all_rank_epoch_indices(selected_epoch)
        complete = selected_epoch * int(self.dataset.schedule.Sc)
        partial = selected_epoch * int(self.dataset.schedule.Sp)
        rows = []
        for rank, stream in enumerate(streams):
            consumed = stream[:selected_idx]
            variants = [self.dataset.variant_at(index) for index in consumed]
            complete += variants.count("complete")
            partial += variants.count("partial")
            keys = [
                self.dataset.sample_key_at(index, selected_epoch) for index in stream
            ]
            loads = [
                int(self.dataset.token_load_at(index, selected_epoch))
                for index in stream
            ]
            rows.append(
                {
                    "rank": rank,
                    "ordered_stream_sample_key_framed_sha256": _framed_key_digest(keys),
                    "ordered_stream_token_load_u64be_sha256": _u64_digest(loads),
                    "next_16_sample_keys": keys[selected_idx : selected_idx + 16],
                    "next_16_token_loads": loads[selected_idx : selected_idx + 16],
                }
            )
        body = {
            "schema_version": CURSOR_RECEIPT_SCHEMA,
            "epoch": selected_epoch,
            "idx_per_rank": selected_idx,
            "schedule_identity_sha256": self.dataset.schedule.identity_sha256,
            "complete_offset": self.dataset.schedule.offset_at(
                selected_epoch, variant="complete"
            ),
            "partial_offset": self.dataset.schedule.offset_at(
                selected_epoch, variant="partial"
            ),
            "global_consumed_variant_counts": {
                "complete": complete,
                "partial": partial,
            },
            "rank_streams": rows,
        }
        return {**body, "identity_sha256": canonical_sha256(body)}

    def global_consumed_cohort_counts(self, *, epoch: int, idx: int) -> dict[str, int]:
        selected_epoch, selected_idx = self._normalized_cursor(epoch, idx)
        counts = {"complete_shared": 0, "complete_only": 0, "partial": 0}
        for completed_epoch in range(selected_epoch):
            epoch_counts = self._cohort_epoch_count_cache.get(completed_epoch)
            if epoch_counts is None:
                schedule = self.dataset.schedule
                complete_offset = schedule.offset_at(
                    completed_epoch, variant="complete"
                )
                shared_complete = int(schedule.Np)
                for ordinal in range(int(schedule.Nc), int(schedule.Sc)):
                    pool_position = (
                        ordinal + complete_offset
                    ) % int(schedule.Nc)
                    physical_index = schedule.complete_order[pool_position]
                    shared_complete += int(
                        self.dataset.partial_membership[physical_index]
                    )
                epoch_counts = {
                    "complete_shared": shared_complete,
                    "complete_only": int(schedule.Sc) - shared_complete,
                    "partial": int(schedule.Sp),
                }
                self._cohort_epoch_count_cache[completed_epoch] = epoch_counts
            for name, value in epoch_counts.items():
                counts[name] += value
        for stream in self.all_rank_epoch_indices(selected_epoch):
            for logical_index in stream[:selected_idx]:
                counts[self.dataset.cohort_at(logical_index, selected_epoch)] += 1
        return counts

    def state_dict(self) -> dict[str, Any]:
        epoch, idx = self._normalized_cursor(self.epoch, self.idx)
        return {
            "epoch": epoch,
            "idx": idx,
            "resume_identity": dict(self.resume_identity()),
            "active_epoch_receipt": self.epoch_receipt(epoch),
            "active_cursor_receipt": self.cursor_receipt(epoch=epoch, idx=idx),
            "consumed_cohort_counts": self.global_consumed_cohort_counts(
                epoch=epoch, idx=idx
            ),
        }

    def _validated_state(self, state_dict: Mapping[str, Any]) -> tuple[int, int]:
        if not isinstance(state_dict, Mapping) or set(state_dict) != {
            "epoch", "idx", "resume_identity", "active_epoch_receipt",
            "active_cursor_receipt", "consumed_cohort_counts",
        }:
            raise SLatTwoCohortSamplerError("sampler checkpoint fields differ")
        epoch, idx = self._normalized_cursor(
            int(state_dict["epoch"]), int(state_dict["idx"])
        )
        if state_dict["resume_identity"] != self.resume_identity():
            raise SLatTwoCohortSamplerError("sampler resume identity differs")
        if state_dict["active_epoch_receipt"] != self.epoch_receipt(epoch):
            raise SLatTwoCohortSamplerError("sampler epoch receipt differs")
        if state_dict["active_cursor_receipt"] != self.cursor_receipt(
            epoch=epoch, idx=idx
        ):
            raise SLatTwoCohortSamplerError("sampler cursor receipt differs")
        if state_dict["consumed_cohort_counts"] != self.global_consumed_cohort_counts(
            epoch=epoch, idx=idx
        ):
            raise SLatTwoCohortSamplerError("sampler cohort counts differ")
        return epoch, idx

    def validate_state_dict_identity(self, state_dict) -> None:
        self._validated_state(state_dict)

    def load_state_dict(self, state_dict) -> None:
        epoch, idx = self._validated_state(state_dict)
        self.epoch = epoch
        self.idx = idx


__all__ = [
    "PROBE_OVERRIDE_ALGORITHM",
    "SLatTwoCohortBalancedResumableSampler",
    "SLatTwoCohortSamplerError",
]
