"""Exact procedural-grid cavity/opening/floor authority utilities.

This module is deliberately data-source agnostic.  Slice C may feed canonical
occupancy and authoritative triangles into it, while Slice B tests it only with
bounded procedural grids.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import heapq
from typing import Iterable, Mapping

import numpy as np

from comob_v2.contracts.errors import ContractError
from comob_v2.geometry.exact import Point2, Point3, Triangle, distance_squared3
from comob_v2.geometry.polygons import canonical_loop, point_in_loop_closed, polygon_signed_area2
from comob_v2.geometry.triangles import closest_point_on_triangle


Cell = tuple[int, int, int]  # z, y, x
NEIGHBORS: tuple[Cell, ...] = (
    (-1, 0, 0),
    (0, -1, 0),
    (0, 0, -1),
    (0, 0, 1),
    (0, 1, 0),
    (1, 0, 0),
)


@dataclass(frozen=True, slots=True)
class ExactCavityGrid:
    size: int
    center: Point3
    pitch: Fraction
    occupied: frozenset[Cell]

    def __post_init__(self) -> None:
        if isinstance(self.size, bool) or not isinstance(self.size, int) or self.size < 3:
            raise ContractError("cavity grid size must be at least three")
        if self.pitch <= 0:
            raise ContractError("cavity grid pitch must be positive")
        if any(not self.in_bounds(cell) for cell in self.occupied):
            raise ContractError("occupied cell is outside the cavity grid")

    def in_bounds(self, cell: Cell) -> bool:
        return all(0 <= coordinate < self.size for coordinate in cell)

    def cell_center(self, cell: Cell) -> Point3:
        z, y, x = cell
        half = Fraction(self.size, 2)
        return (
            self.center[0] + (Fraction(2 * x + 1, 2) - half) * self.pitch,
            self.center[1] + (Fraction(2 * y + 1, 2) - half) * self.pitch,
            self.center[2] + (Fraction(2 * z + 1, 2) - half) * self.pitch,
        )

    def free_cells(self) -> tuple[Cell, ...]:
        return tuple(
            (z, y, x)
            for z in range(self.size)
            for y in range(self.size)
            for x in range(self.size)
            if (z, y, x) not in self.occupied
        )


@dataclass(frozen=True, slots=True)
class EscapeField:
    costs: Mapping[Cell, Fraction]
    predecessors: Mapping[Cell, Cell | None]


def minimax_escape_field(grid: ExactCavityGrid) -> EscapeField:
    free = set(grid.free_cells())
    costs: dict[Cell, Fraction] = {}
    predecessors: dict[Cell, Cell | None] = {}
    queue: list[tuple[Fraction, int, int, int]] = []
    for cell in sorted(free):
        z, y, x = cell
        seed = z == grid.size - 1 or x in {0, grid.size - 1} or y in {0, grid.size - 1}
        if not seed:
            continue
        cost = grid.cell_center(cell)[2]
        costs[cell] = cost
        predecessors[cell] = None
        heapq.heappush(queue, (cost, z, y, x))
    while queue:
        cost, z, y, x = heapq.heappop(queue)
        cell = (z, y, x)
        if costs.get(cell) != cost:
            continue
        for dz, dy, dx in NEIGHBORS:
            neighbor = (z + dz, y + dy, x + dx)
            if neighbor not in free:
                continue
            new_cost = max(cost, grid.cell_center(neighbor)[2])
            old = costs.get(neighbor)
            old_predecessor = predecessors.get(neighbor)
            if old is None or new_cost < old or (
                new_cost == old and (old_predecessor is None or cell < old_predecessor)
            ):
                costs[neighbor] = new_cost
                predecessors[neighbor] = cell
                heapq.heappush(queue, (new_cost, *neighbor))
    return EscapeField(costs, predecessors)


def basin_cells(grid: ExactCavityGrid, field: EscapeField) -> frozenset[Cell]:
    result: set[Cell] = set()
    for cell, cost in field.costs.items():
        z, y, x = cell
        center_z = grid.cell_center(cell)[2]
        occupied_below = any((lower, y, x) in grid.occupied for lower in range(z))
        if occupied_below and cost - center_z >= 4 * grid.pitch:
            result.add(cell)
    return frozenset(result)


def connected_components(cells: Iterable[Cell]) -> tuple[tuple[Cell, ...], ...]:
    remaining = set(cells)
    components: list[tuple[Cell, ...]] = []
    while remaining:
        seed = min(remaining)
        remaining.remove(seed)
        queue = [seed]
        component: list[Cell] = []
        while queue:
            cell = queue.pop(0)
            component.append(cell)
            for delta in NEIGHBORS:
                neighbor = tuple(cell[index] + delta[index] for index in range(3))
                if neighbor in remaining:
                    remaining.remove(neighbor)  # type: ignore[arg-type]
                    queue.append(neighbor)  # type: ignore[arg-type]
        components.append(tuple(sorted(component)))
    return tuple(components)


def spill_slice_mask(
    grid: ExactCavityGrid,
    field: EscapeField,
    component: Iterable[Cell],
) -> tuple[Fraction, frozenset[tuple[int, int]]]:
    rows = tuple(sorted(set(component)))
    if not rows:
        raise ContractError("cannot form an opening from an empty component")
    if any(cell not in field.costs for cell in rows):
        raise ContractError("cavity component contains a cell outside the escape field")
    row_set = set(rows)
    boundary = tuple(
        cell
        for cell in rows
        if any(
            tuple(cell[index] + delta[index] for index in range(3)) not in row_set
            for delta in NEIGHBORS
        )
    )
    spill_cost = min(field.costs[cell] for cell in boundary)
    z_centers = tuple(grid.cell_center((z, 0, 0))[2] for z in range(grid.size))
    eligible = tuple(z for z, value in enumerate(z_centers) if value <= spill_cost)
    if not eligible:
        raise ContractError("cavity spill cost lies below the grid")
    spill_index = max(eligible)
    associated = associated_component_cells(
        grid,
        field,
        rows,
        spill_index=spill_index,
    )
    mask = frozenset(
        (y, x)
        for z, y, x in associated
        if z in {spill_index, spill_index - 1}
    )
    if not mask:
        raise ContractError("cavity component has no free column at its spill slice")
    return z_centers[spill_index], mask


def associated_component_cells(
    grid: ExactCavityGrid,
    field: EscapeField,
    component: Iterable[Cell],
    *,
    spill_index: int,
) -> tuple[Cell, ...]:
    """Extend basin columns through contiguous free cells up to the spill slice."""

    rows = tuple(sorted(set(component)))
    if not rows or not 0 <= spill_index < grid.size:
        raise ContractError("invalid cavity component or spill index")
    lowest: dict[tuple[int, int], int] = {}
    for z, y, x in rows:
        lowest[(y, x)] = min(z, lowest.get((y, x), z))
    associated: set[Cell] = set()
    for (y, x), start_z in sorted(lowest.items()):
        for z in range(start_z, spill_index + 1):
            cell = (z, y, x)
            if cell not in field.costs:
                break
            associated.add(cell)
    if not set(rows).issubset(associated):
        raise ContractError("basin component is not vertically connected to its spill slice")
    return tuple(sorted(associated))


# Case bits are bottom-left, bottom-right, top-right, top-left.
_MARCHING_SEGMENTS: dict[int, tuple[tuple[str, str], ...]] = {
    0: (),
    1: (("left", "bottom"),),
    2: (("bottom", "right"),),
    3: (("left", "right"),),
    4: (("right", "top"),),
    5: (("left", "bottom"), ("right", "top")),
    6: (("bottom", "top"),),
    7: (("left", "top"),),
    8: (("top", "left"),),
    9: (("top", "bottom"),),
    10: (("bottom", "right"), ("top", "left")),
    11: (("top", "right"),),
    12: (("right", "left"),),
    13: (("right", "bottom"),),
    14: (("bottom", "left"),),
    15: (),
}


def marching_squares_loops(
    mask: Iterable[tuple[int, int]],
    *,
    pitch: Fraction = Fraction(1),
    origin_xy: Point2 = (Fraction(), Fraction()),
) -> tuple[tuple[Point2, ...], ...]:
    """Trace the approved midpoint table with 4-connected foreground saddles."""

    foreground = frozenset(mask)
    if not foreground or pitch <= 0:
        raise ContractError("marching squares needs a nonempty mask and positive pitch")
    min_y = min(y for y, _ in foreground) - 1
    max_y = max(y for y, _ in foreground)
    min_x = min(x for _, x in foreground) - 1
    max_x = max(x for _, x in foreground)

    def sample(y: int, x: int) -> bool:
        return (y, x) in foreground

    def center(y: int, x: int) -> Point2:
        return origin_xy[0] + x * pitch, origin_xy[1] + y * pitch

    def edge_point(y: int, x: int, edge: str) -> Point2:
        bl = center(y, x)
        if edge == "bottom":
            return bl[0] + pitch / 2, bl[1]
        if edge == "right":
            return bl[0] + pitch, bl[1] + pitch / 2
        if edge == "top":
            return bl[0] + pitch / 2, bl[1] + pitch
        if edge == "left":
            return bl[0], bl[1] + pitch / 2
        raise ContractError("unknown marching-squares edge")

    segments: list[tuple[Point2, Point2]] = []
    for y in range(min_y, max_y + 1):
        for x in range(min_x, max_x + 1):
            case = (
                int(sample(y, x))
                | (int(sample(y, x + 1)) << 1)
                | (int(sample(y + 1, x + 1)) << 2)
                | (int(sample(y + 1, x)) << 3)
            )
            for first, second in _MARCHING_SEGMENTS[case]:
                a = edge_point(y, x, first)
                b = edge_point(y, x, second)
                if a != b:
                    segments.append(tuple(sorted((a, b))))  # type: ignore[arg-type]
    adjacency: dict[Point2, set[Point2]] = {}
    for start, end in sorted(set(segments)):
        adjacency.setdefault(start, set()).add(end)
        adjacency.setdefault(end, set()).add(start)
    if any(len(neighbors) != 2 for neighbors in adjacency.values()):
        raise ContractError("marching-squares contour is open or branching")
    unused = set(tuple(sorted(edge)) for edge in segments)
    raw_loops: list[tuple[Point2, ...]] = []
    while unused:
        start_edge = min(unused)
        start, current = start_edge
        previous = start
        loop = [start]
        unused.remove(start_edge)
        while current != start:
            loop.append(current)
            candidates = sorted(adjacency[current] - {previous})
            if len(candidates) != 1:
                raise ContractError("ambiguous marching-squares traversal")
            following = candidates[0]
            edge = tuple(sorted((current, following)))
            if edge not in unused and following != start:
                raise ContractError("marching-squares contour repeats an edge")
            unused.discard(edge)
            previous, current = current, following
        if len(loop) < 3 or polygon_signed_area2(loop) == 0:
            raise ContractError("marching-squares contour has zero area")
        raw_loops.append(tuple(loop))

    # Nesting depth chooses outer CCW versus hole CW independent of traversal.
    ordered = sorted(raw_loops, key=lambda loop: (-abs(polygon_signed_area2(loop)), loop))
    canonical: list[tuple[Point2, ...]] = []
    for index, loop in enumerate(ordered):
        probe = loop[0]
        depth = sum(point_in_loop_closed(probe, parent) for parent in ordered[:index])
        canonical.append(canonical_loop(loop, ccw=(depth % 2 == 0)))
    return tuple(sorted(canonical, key=lambda loop: (-abs(polygon_signed_area2(loop)), loop)))


def vertical_floor_intersection(point_xy: Point2, triangle: Triangle) -> Fraction | None:
    """Exact vertical-line intersection with an upward-facing closed triangle."""

    normal = triangle.normal
    if normal[2] <= 0:
        return None
    projected = tuple((point[0], point[1]) for point in triangle.vertices)
    area = polygon_signed_area2(projected)
    if area == 0 or not point_in_loop_closed(point_xy, projected):
        return None
    anchor = triangle.vertices[0]
    return anchor[2] - (
        normal[0] * (point_xy[0] - anchor[0])
        + normal[1] * (point_xy[1] - anchor[1])
    ) / normal[2]


@dataclass(frozen=True, slots=True)
class FloorAuthority:
    floor_map: Mapping[tuple[int, int], Fraction]
    face_map: Mapping[tuple[int, int], int]
    floor_z: Fraction
    floor_face_ids: tuple[int, ...]
    floor_face_ties: Mapping[tuple[int, int], tuple[int, ...]] | None = None


def build_floor_authority(
    grid: ExactCavityGrid,
    component: Iterable[Cell],
    triangles: Iterable[Triangle],
) -> FloorAuthority:
    rows = tuple(component)
    faces = tuple(sorted(triangles, key=lambda row: row.face_id))
    if not rows or not faces:
        raise ContractError("floor authority needs a component and triangles")
    columns: dict[tuple[int, int], int] = {}
    for z, y, x in rows:
        columns[(y, x)] = min(z, columns.get((y, x), z))
    floor_map: dict[tuple[int, int], Fraction] = {}
    face_map: dict[tuple[int, int], int] = {}
    face_ties: dict[tuple[int, int], tuple[int, ...]] = {}
    for column, free_z in sorted(columns.items()):
        y, x = column
        center = grid.cell_center((free_z, y, x))
        candidates = tuple(
            (height, triangle.face_id)
            for triangle in faces
            if (height := vertical_floor_intersection((center[0], center[1]), triangle)) is not None
            and height <= center[2]
        )
        if not candidates:
            raise ContractError("cavity column has no authoritative floor intersection")
        height = max(row[0] for row in candidates)
        tied_ids = tuple(sorted(row[1] for row in candidates if row[0] == height))
        face_id = tied_ids[0]
        floor_map[column] = height
        face_map[column] = face_id
        face_ties[column] = tied_ids
    floor_z = max(floor_map.values())
    return FloorAuthority(
        floor_map,
        face_map,
        floor_z,
        tuple(sorted({face_id for values in face_ties.values() for face_id in values})),
        face_ties,
    )


@dataclass(frozen=True, slots=True)
class GridCavityAuthority:
    """One canonical occupancy-to-opening authority at a single resolution."""

    component: tuple[Cell, ...]
    associated_cells: tuple[Cell, ...]
    grid_pitch: Fraction
    grid_origin_xy: Point2
    spill_z: Fraction
    spill_mask: frozenset[tuple[int, int]]
    opening_loops: tuple[tuple[Point2, ...], ...]
    floor: FloorAuthority
    wall_face_ids: tuple[int, ...]
    boundary_face_ids: tuple[int, ...]

    def __post_init__(self) -> None:
        if not self.component or tuple(sorted(set(self.component))) != self.component:
            raise ContractError("grid cavity component is not canonical")
        if (
            not self.associated_cells
            or tuple(sorted(set(self.associated_cells))) != self.associated_cells
            or not set(self.component).issubset(self.associated_cells)
        ):
            raise ContractError("grid cavity associated free-cell set is not canonical")
        if self.grid_pitch <= 0 or not self.spill_mask or not self.opening_loops:
            raise ContractError("grid cavity lacks a positive pitch, spill mask, or opening")
        if self.spill_z <= self.floor.floor_z:
            raise ContractError("grid cavity spill height does not exceed its floor")
        for label, face_ids in (
            ("floor", self.floor.floor_face_ids),
            ("wall", self.wall_face_ids),
            ("boundary", self.boundary_face_ids),
        ):
            if not face_ids or tuple(sorted(set(face_ids))) != face_ids:
                raise ContractError(f"grid cavity {label} face authority is not canonical")


def _nearest_face_id(point: Point3, triangles: tuple[Triangle, ...]) -> int:
    return min(
        (
            distance_squared3(point, closest_point_on_triangle(point, triangle)),
            triangle.face_id,
        )
        for triangle in triangles
    )[1]


def build_grid_cavity_authority(
    grid: ExactCavityGrid,
    field: EscapeField,
    component: Iterable[Cell],
    triangles: Iterable[Triangle],
) -> GridCavityAuthority:
    """Build the approved basin -> spill -> opening -> role-face chain."""

    rows = tuple(sorted(set(component)))
    faces = tuple(sorted(triangles, key=lambda row: row.face_id))
    if not rows or not faces:
        raise ContractError("grid cavity authority needs a component and triangles")
    if len({face.face_id for face in faces}) != len(faces):
        raise ContractError("grid cavity triangles contain duplicate face IDs")
    if connected_components(rows) != (rows,):
        raise ContractError("grid cavity input is not one 6-connected component")
    spill_z, mask = spill_slice_mask(grid, field, rows)
    z_centers = tuple(grid.cell_center((z, 0, 0))[2] for z in range(grid.size))
    spill_index = z_centers.index(spill_z)
    associated = associated_component_cells(
        grid,
        field,
        rows,
        spill_index=spill_index,
    )
    origin_xy = (
        grid.center[0] - Fraction(grid.size - 1, 2) * grid.pitch,
        grid.center[1] - Fraction(grid.size - 1, 2) * grid.pitch,
    )
    loops = marching_squares_loops(mask, pitch=grid.pitch, origin_xy=origin_xy)
    floor = build_floor_authority(grid, rows, faces)

    wall_queries: list[Point3] = []
    boundary_queries: list[Point3] = []
    for cell in associated:
        center = grid.cell_center(cell)
        is_boundary = False
        z, y, x = cell
        for dz, dy, dx in NEIGHBORS:
            neighbor = (z + dz, y + dy, x + dx)
            if neighbor not in grid.occupied:
                continue
            is_boundary = True
            if dz == 0:
                shared = (
                    center[0] + Fraction(dx, 2) * grid.pitch,
                    center[1] + Fraction(dy, 2) * grid.pitch,
                    center[2],
                )
                if floor.floor_z <= shared[2] <= spill_z:
                    wall_queries.append(shared)
        if is_boundary:
            boundary_queries.append(center)
    if not wall_queries or not boundary_queries:
        raise ContractError("grid cavity has empty wall or boundary queries")
    wall_face_ids = tuple(sorted({_nearest_face_id(point, faces) for point in wall_queries}))
    boundary_face_ids = tuple(
        sorted({_nearest_face_id(point, faces) for point in boundary_queries})
    )
    return GridCavityAuthority(
        rows,
        associated,
        grid.pitch,
        origin_xy,
        spill_z,
        mask,
        loops,
        floor,
        wall_face_ids,
        boundary_face_ids,
    )


def _mask_boxes(authority: GridCavityAuthority) -> tuple[tuple[Fraction, ...], ...]:
    half = authority.grid_pitch / 2
    return tuple(
        (
            authority.grid_origin_xy[0] + x * authority.grid_pitch - half,
            authority.grid_origin_xy[0] + x * authority.grid_pitch + half,
            authority.grid_origin_xy[1] + y * authority.grid_pitch - half,
            authority.grid_origin_xy[1] + y * authority.grid_pitch + half,
        )
        for y, x in sorted(authority.spill_mask)
    )


def _mask_intersection_area(
    first: GridCavityAuthority, second: GridCavityAuthority
) -> Fraction:
    """Exact overlap of two regular-grid masks without a quadratic product."""

    def floor_fraction(value: Fraction) -> int:
        return value.numerator // value.denominator

    def ceil_fraction(value: Fraction) -> int:
        return -((-value.numerator) // value.denominator)

    area = Fraction()
    second_cells = set(second.spill_mask)
    first_half = first.grid_pitch / 2
    second_half = second.grid_pitch / 2
    for first_y, first_x in sorted(first.spill_mask):
        first_center_x = first.grid_origin_xy[0] + first_x * first.grid_pitch
        first_center_y = first.grid_origin_xy[1] + first_y * first.grid_pitch
        first_min_x, first_max_x = first_center_x - first_half, first_center_x + first_half
        first_min_y, first_max_y = first_center_y - first_half, first_center_y + first_half
        x_lower = (first_min_x - second.grid_origin_xy[0]) / second.grid_pitch - Fraction(1, 2)
        x_upper = (first_max_x - second.grid_origin_xy[0]) / second.grid_pitch + Fraction(1, 2)
        y_lower = (first_min_y - second.grid_origin_xy[1]) / second.grid_pitch - Fraction(1, 2)
        y_upper = (first_max_y - second.grid_origin_xy[1]) / second.grid_pitch + Fraction(1, 2)
        for second_y in range(floor_fraction(y_lower) - 1, ceil_fraction(y_upper) + 2):
            for second_x in range(floor_fraction(x_lower) - 1, ceil_fraction(x_upper) + 2):
                if (second_y, second_x) not in second_cells:
                    continue
                second_center_x = second.grid_origin_xy[0] + second_x * second.grid_pitch
                second_center_y = second.grid_origin_xy[1] + second_y * second.grid_pitch
                width = min(first_max_x, second_center_x + second_half) - max(
                    first_min_x, second_center_x - second_half
                )
                height = min(first_max_y, second_center_y + second_half) - max(
                    first_min_y, second_center_y - second_half
                )
                if width > 0 and height > 0:
                    area += width * height
    return area


def _point_segment_distance_squared_2d(
    point: Point2, start: Point2, end: Point2
) -> Fraction:
    direction = (end[0] - start[0], end[1] - start[1])
    denominator = direction[0] ** 2 + direction[1] ** 2
    if denominator == 0:
        return (point[0] - start[0]) ** 2 + (point[1] - start[1]) ** 2
    parameter = (
        (point[0] - start[0]) * direction[0]
        + (point[1] - start[1]) * direction[1]
    ) / denominator
    parameter = max(Fraction(), min(Fraction(1), parameter))
    closest = (
        start[0] + parameter * direction[0],
        start[1] + parameter * direction[1],
    )
    return (point[0] - closest[0]) ** 2 + (point[1] - closest[1]) ** 2


def _opening_boundary_distance_squared(
    first: GridCavityAuthority, second: GridCavityAuthority
) -> Fraction:
    def directed(
        source: tuple[tuple[Point2, ...], ...],
        target: tuple[tuple[Point2, ...], ...],
    ) -> Fraction:
        segments = tuple(
            (loop[index], loop[(index + 1) % len(loop)])
            for loop in target
            for index in range(len(loop))
        )
        minimum = np.asarray(
            [
                (float(min(start[0], end[0])), float(min(start[1], end[1])))
                for start, end in segments
            ],
            dtype=np.float64,
        )
        maximum = np.asarray(
            [
                (float(max(start[0], end[0])), float(max(start[1], end[1])))
                for start, end in segments
            ],
            dtype=np.float64,
        )
        directed_maximum = Fraction()
        for loop in source:
            for point in loop:
                query = np.asarray((float(point[0]), float(point[1])), dtype=np.float64)
                delta = np.maximum(np.maximum(minimum - query, query - maximum), 0.0)
                lower = np.einsum("ij,ij->i", delta, delta)
                order = np.argsort(lower, kind="stable")
                best: Fraction | None = None
                for segment_index in order:
                    if best is not None and lower[segment_index] > float(best) + 1e-12:
                        break
                    start, end = segments[int(segment_index)]
                    distance = _point_segment_distance_squared_2d(point, start, end)
                    if best is None or distance < best:
                        best = distance
                if best is None:
                    raise ContractError("opening boundary comparison has no target segment")
                directed_maximum = max(directed_maximum, best)
        return directed_maximum

    return max(
        directed(first.opening_loops, second.opening_loops),
        directed(second.opening_loops, first.opening_loops),
    )


def match_cavity_resolutions(
    coarse: Iterable[GridCavityAuthority],
    fine: Iterable[GridCavityAuthority],
    *,
    fine_pitch: Fraction,
) -> tuple[tuple[int, int], ...]:
    """Greedily match every coarse/fine component or fail with the named outcome."""

    coarse_rows = tuple(coarse)
    fine_rows = tuple(fine)
    if fine_pitch <= 0 or not coarse_rows or not fine_rows:
        raise ContractError("cavity_resolution_mismatch")
    # The production resolutions use h=L/(N-2): h_96=L/94 and
    # h_192=L/190.  They are deliberately not an exact 2:1 pair.
    if any(row.grid_pitch != fine_pitch for row in fine_rows) or any(
        row.grid_pitch <= fine_pitch for row in coarse_rows
    ):
        raise ContractError("cavity_resolution_mismatch")
    candidates = sorted(
        (
            (-area, coarse_index, fine_index)
            for coarse_index, coarse_row in enumerate(coarse_rows)
            for fine_index, fine_row in enumerate(fine_rows)
            if (area := _mask_intersection_area(coarse_row, fine_row)) > 0
        )
    )
    consumed_coarse: set[int] = set()
    consumed_fine: set[int] = set()
    matches: list[tuple[int, int]] = []
    for _, coarse_index, fine_index in candidates:
        if coarse_index in consumed_coarse or fine_index in consumed_fine:
            continue
        consumed_coarse.add(coarse_index)
        consumed_fine.add(fine_index)
        matches.append((coarse_index, fine_index))
    if len(consumed_coarse) != len(coarse_rows) or len(consumed_fine) != len(fine_rows):
        raise ContractError("cavity_resolution_mismatch")
    for coarse_index, fine_index in matches:
        coarse_row = coarse_rows[coarse_index]
        fine_row = fine_rows[fine_index]
        topology_matches = tuple(
            polygon_signed_area2(loop) > 0 for loop in coarse_row.opening_loops
        ) == tuple(polygon_signed_area2(loop) > 0 for loop in fine_row.opening_loops)
        if (
            not topology_matches
            or abs(coarse_row.spill_z - fine_row.spill_z) > fine_pitch
            or abs(coarse_row.floor.floor_z - fine_row.floor.floor_z) > fine_pitch
            or _opening_boundary_distance_squared(coarse_row, fine_row)
            > (2 * fine_pitch) ** 2
        ):
            raise ContractError("cavity_resolution_mismatch")
    return tuple(matches)
