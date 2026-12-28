"""Compressed deterministic priority flood for cavity-v2 occupancy grids."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import heapq
import struct
from typing import Iterable

import numpy as np
from scipy import ndimage

from comob_v2.contracts.errors import ContractError
from comob_v2.contracts.rational import Rational, encode_signed_big_rational


INF_U16 = 0xFFFF
_XY_NEIGHBORS = ((-1, 0), (0, -1), (0, 1), (1, 0))
_XYZ_NEIGHBORS = (
    (-1, 0, 0),
    (0, -1, 0),
    (0, 0, -1),
    (0, 0, 1),
    (0, 1, 0),
    (1, 0, 0),
)


@dataclass(frozen=True, slots=True, order=True)
class FreeRun:
    y: int
    x: int
    lo: int
    hi: int


@dataclass(frozen=True, slots=True)
class FloodNodeCertificate:
    """One canonical interval-flood proof row.

    ``seed_kind`` is the closed bit set ``lateral=1, top=2``.  An absent
    seed/cost/predecessor is encoded with a zero presence flag, empty rational
    bytes, and (for the predecessor) four ``uint64_max`` run indices.  Present
    rational values use ``signed-big-rational`` bytes.  This makes the proof
    independently replayable without relying on grid-index-to-Z conversion.
    """

    run: FreeRun
    seed_kind: int
    seed_cost: Fraction | None
    cost: Fraction | None
    predecessor: FreeRun | None
    crossing_z: Fraction | None

    def __post_init__(self) -> None:
        if self.seed_kind not in {0, 1, 2, 3}:
            raise ContractError("flood certificate has an invalid seed kind")
        if (self.seed_kind == 0) != (self.seed_cost is None):
            raise ContractError("flood certificate seed presence is inconsistent")
        if (self.predecessor is None) != (self.crossing_z is None):
            raise ContractError("flood predecessor/crossing presence is inconsistent")

    @staticmethod
    def _rational(value: Fraction | None) -> bytes:
        if value is None:
            return b""
        return encode_signed_big_rational(Rational.from_fraction(value))

    def row_bytes(self) -> bytes:
        sentinel = (1 << 64) - 1
        predecessor = self.predecessor
        predecessor_fields = (
            (sentinel, sentinel, sentinel, sentinel)
            if predecessor is None
            else (predecessor.y, predecessor.x, predecessor.lo, predecessor.hi)
        )
        seed = self._rational(self.seed_cost)
        cost = self._rational(self.cost)
        crossing = self._rational(self.crossing_z)
        return b"".join(
            (
                struct.pack(
                    ">QQQQQQ", self.run.y, self.run.x, self.run.lo, self.run.hi,
                    self.seed_kind, int(self.seed_cost is not None)
                ),
                struct.pack(">I", len(seed)),
                seed,
                struct.pack(">Q", int(self.cost is not None)),
                struct.pack(">I", len(cost)),
                cost,
                struct.pack(">Q", int(predecessor is not None)),
                struct.pack(">QQQQ", *predecessor_fields),
                struct.pack(">I", len(crossing)),
                crossing,
            )
        )


@dataclass(frozen=True, slots=True)
class FloodResult:
    costs: np.ndarray
    components: np.ndarray
    openings: tuple[tuple[int, int, frozenset[tuple[int, int]]], ...]
    node_costs: tuple[tuple[FreeRun, int], ...]
    certificate: tuple[FloodNodeCertificate, ...]

    def cost_u16be(self) -> bytes:
        return self.costs.astype(">u2", copy=False).tobytes(order="C")

    def component_u16be(self) -> bytes:
        return self.components.astype(">u2", copy=False).tobytes(order="C")

    def opening_bytes(self) -> bytes:
        _, ny, nx = self.costs.shape
        payload = bytearray(struct.pack(">H", len(self.openings)))
        for rank, spill, mask in self.openings:
            packed = bytearray((ny * nx + 7) // 8)
            for y, x in mask:
                ordinal = y * nx + x
                packed[ordinal // 8] |= 1 << (7 - ordinal % 8)
            payload.extend(struct.pack(">HHI", rank, spill, len(packed)))
            payload.extend(packed)
        return bytes(payload)

    def certificate_bytes(self) -> bytes:
        """Return the frozen sorted proof serialization.

        Layout is ``HFV2FC2\\0``, a big-endian uint64 row count, then the
        concatenated :meth:`FloodNodeCertificate.row_bytes` values in
        ``(y,x,lo,hi)`` order.
        """

        if tuple(sorted(self.certificate, key=lambda row: row.run)) != self.certificate:
            raise ContractError("flood certificate rows are not canonical")
        return b"HFV2FC2\0" + struct.pack(">Q", len(self.certificate)) + b"".join(
            row.row_bytes() for row in self.certificate
        )


def pack_occupied_bitmap(occupied: np.ndarray) -> bytes:
    values = np.asarray(occupied, dtype=np.bool_)
    if values.ndim != 3 or 0 in values.shape:
        raise ContractError("occupied bitmap must be a nonempty ZYX array")
    return np.packbits(values.reshape(-1), bitorder="big").tobytes()


def unpack_occupied_bitmap(
    payload: bytes, dimensions_zyx: tuple[int, int, int]
) -> np.ndarray:
    nz, ny, nx = dimensions_zyx
    if min(dimensions_zyx) <= 0 or max(dimensions_zyx) >= INF_U16:
        raise ContractError("cavity bitmap dimensions are outside uint16 bounds")
    bit_count = nz * ny * nx
    if len(payload) != (bit_count + 7) // 8:
        raise ContractError("cavity bitmap byte count does not match its dimensions")
    unpacked = np.unpackbits(np.frombuffer(payload, dtype=np.uint8), bitorder="big")
    if np.any(unpacked[bit_count:]):
        raise ContractError("cavity bitmap has nonzero padding bits")
    return unpacked[:bit_count].astype(np.bool_).reshape((nz, ny, nx))


def _free_runs(occupied: np.ndarray) -> tuple[tuple[FreeRun, ...], ...]:
    nz, ny, nx = occupied.shape
    columns: list[tuple[FreeRun, ...]] = []
    for y in range(ny):
        for x in range(nx):
            rows: list[FreeRun] = []
            z = 0
            while z < nz:
                if occupied[z, y, x]:
                    z += 1
                    continue
                lo = z
                z += 1
                while z < nz and not occupied[z, y, x]:
                    z += 1
                rows.append(FreeRun(y, x, lo, z - 1))
            columns.append(tuple(rows))
    return tuple(columns)


def interval_priority_flood(
    occupied: np.ndarray,
    *,
    minimum_depth_cells: int = 4,
    z_centers: tuple[Fraction, ...] | None = None,
) -> FloodResult:
    """Run the approved minimax flood on maximal vertical free intervals."""

    occupied = np.asarray(occupied, dtype=np.bool_)
    if occupied.ndim != 3 or 0 in occupied.shape:
        raise ContractError("occupied grid must be a nonempty ZYX array")
    nz, ny, nx = occupied.shape
    if max(occupied.shape) >= INF_U16:
        raise ContractError("occupied grid dimensions exceed uint16 certificate bounds")
    if isinstance(minimum_depth_cells, bool) or minimum_depth_cells < 0:
        raise ContractError("minimum cavity depth must be a nonnegative integer")
    if z_centers is None:
        exact_z = tuple(Fraction(index) for index in range(nz))
    else:
        exact_z = tuple(z_centers)
        if len(exact_z) != nz or tuple(sorted(exact_z)) != exact_z:
            raise ContractError("flood Z centers must be ordered and match the grid")

    columns = _free_runs(occupied)
    nodes = tuple(run for column in columns for run in column)
    node_index = {run: index for index, run in enumerate(nodes)}
    costs = [INF_U16] * len(nodes)
    predecessors: list[tuple[FreeRun, int] | None] = [None] * len(nodes)
    seed_kinds = [0] * len(nodes)
    seed_costs: list[int | None] = [None] * len(nodes)
    queue: list[tuple[int, FreeRun]] = []

    for index, run in enumerate(nodes):
        seed_kind = 0
        if run.y in (0, ny - 1) or run.x in (0, nx - 1):
            seed_kind |= 1
        if run.hi == nz - 1:
            seed_kind |= 2
        if seed_kind:
            seed = run.lo if seed_kind & 1 else nz - 1
            seed_kinds[index] = seed_kind
            seed_costs[index] = seed
            costs[index] = seed
            heapq.heappush(queue, (costs[index], run))

    def neighbors(run: FreeRun) -> Iterable[tuple[FreeRun, int]]:
        for dy, dx in _XY_NEIGHBORS:
            yy, xx = run.y + dy, run.x + dx
            if not (0 <= yy < ny and 0 <= xx < nx):
                continue
            for other in columns[yy * nx + xx]:
                crossing = max(run.lo, other.lo)
                if crossing <= min(run.hi, other.hi):
                    yield other, crossing

    while queue:
        cost, run = heapq.heappop(queue)
        index = node_index[run]
        if costs[index] != cost:
            continue
        for other, crossing in neighbors(run):
            other_index = node_index[other]
            new_cost = max(cost, crossing)
            candidate_predecessor = (run, crossing)
            if new_cost < costs[other_index] or (
                new_cost == costs[other_index]
                and seed_kinds[other_index] == 0
                and (
                    predecessors[other_index] is None
                    or candidate_predecessor < predecessors[other_index]
                )
            ):
                costs[other_index] = new_cost
                predecessors[other_index] = candidate_predecessor
                heapq.heappush(queue, (new_cost, other))

    cell_costs = np.full(occupied.shape, INF_U16, dtype=np.uint16)
    basin = np.zeros(occupied.shape, dtype=np.bool_)
    occupied_below = np.zeros(occupied.shape, dtype=np.bool_)
    if nz > 1:
        occupied_below[1:] = np.maximum.accumulate(occupied[:-1], axis=0)
    for run, node_cost in zip(nodes, costs, strict=True):
        if node_cost == INF_U16:
            continue
        z_values = np.arange(run.lo, run.hi + 1, dtype=np.uint16)
        run_costs = np.maximum(z_values, np.uint16(node_cost))
        cell_costs[run.lo : run.hi + 1, run.y, run.x] = run_costs
        basin[run.lo : run.hi + 1, run.y, run.x] = (
            (run_costs.astype(np.int32) - z_values.astype(np.int32) >= minimum_depth_cells)
            & occupied_below[run.lo : run.hi + 1, run.y, run.x]
        )

    connectivity = ndimage.generate_binary_structure(3, 1)
    labels, label_count = ndimage.label(basin, structure=connectivity)
    label_order: list[tuple[int, int]] = []
    for label in range(1, label_count + 1):
        flat = np.flatnonzero(labels == label)
        if flat.size:
            label_order.append((int(flat[0]), label))
    label_order.sort()
    components = np.full(occupied.shape, INF_U16, dtype=np.uint16)
    component_masks: list[np.ndarray] = []
    for rank, (_, label) in enumerate(label_order):
        mask = labels == label
        components[mask] = rank
        component_masks.append(mask)

    openings: list[tuple[int, int, frozenset[tuple[int, int]]]] = []
    for rank, component in enumerate(component_masks):
        eroded = ndimage.binary_erosion(
            component, structure=connectivity, border_value=0
        )
        boundary = component & ~eroded
        spill = int(np.min(cell_costs[boundary]))
        columns = np.any(component, axis=0)
        opening: set[tuple[int, int]] = set()
        for y, x in np.argwhere(columns):
            start_z = int(np.flatnonzero(component[:, y, x])[0])
            stop_z = min(spill, nz - 1)
            free_until_spill = np.all(
                cell_costs[start_z : stop_z + 1, y, x] != INF_U16
            )
            if free_until_spill and (
                component[max(0, spill - 1), y, x]
                or component[min(spill, nz - 1), y, x]
                or start_z <= spill
            ):
                opening.add((int(y), int(x)))
        openings.append((rank, spill, frozenset(opening)))

    certificate = tuple(
        FloodNodeCertificate(
            run=run,
            seed_kind=seed_kinds[index],
            seed_cost=(
                None if seed_costs[index] is None else exact_z[seed_costs[index]]
            ),
            cost=None if costs[index] == INF_U16 else exact_z[costs[index]],
            predecessor=(
                None if predecessors[index] is None else predecessors[index][0]
            ),
            crossing_z=(
                None
                if predecessors[index] is None
                else exact_z[predecessors[index][1]]
            ),
        )
        for index, run in enumerate(nodes)
    )
    return FloodResult(
        costs=cell_costs,
        components=components,
        openings=tuple(openings),
        node_costs=tuple((run, cost) for run, cost in zip(nodes, costs, strict=True)),
        certificate=certificate,
    )


__all__ = [
    "FloodResult",
    "FloodNodeCertificate",
    "FreeRun",
    "INF_U16",
    "interval_priority_flood",
    "pack_occupied_bitmap",
    "unpack_occupied_bitmap",
]
