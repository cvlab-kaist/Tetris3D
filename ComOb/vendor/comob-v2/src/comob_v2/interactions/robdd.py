"""Pure-Python ROBDD proof of five-way primary-predicate exclusivity.

The variable order is frozen by the approved user amendment: GROUND bits by
node ID, then every unordered pair's OBSERVED_CONTACT, LATERAL, OBLIQUE, and
both directed SUPPORT, LEAN_EDGE, FULL_CONTAINS, and RIM_HELD bits.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from itertools import combinations, permutations
from pathlib import Path
from typing import Callable, Iterable

from comob_v2.contracts.errors import ContractError
from comob_v2.interactions.relations import SceneRelations


FALSE = 0
TRUE = 1


@dataclass(frozen=True, slots=True)
class BDDNode:
    variable: int
    low: int
    high: int


class BDDManager:
    def __init__(self, variable_names: Iterable[str]) -> None:
        self.variable_names = tuple(variable_names)
        if len(set(self.variable_names)) != len(self.variable_names):
            raise ContractError("ROBDD variable names must be unique")
        self.nodes: list[BDDNode | None] = [None, None]
        self.unique: dict[tuple[int, int, int], int] = {}
        self.apply_cache: dict[tuple[str, int, int], int] = {}
        self.not_cache: dict[int, int] = {FALSE: TRUE, TRUE: FALSE}
        self.variables = tuple(self.make(variable, FALSE, TRUE) for variable in range(len(self.variable_names)))

    def make(self, variable: int, low: int, high: int) -> int:
        if low == high:
            return low
        key = (variable, low, high)
        current = self.unique.get(key)
        if current is not None:
            return current
        node_id = len(self.nodes)
        self.nodes.append(BDDNode(variable, low, high))
        self.unique[key] = node_id
        return node_id

    def variable(self, name: str) -> int:
        try:
            return self.variables[self.variable_names.index(name)]
        except ValueError as exc:
            raise ContractError(f"unknown ROBDD variable: {name}") from exc

    def _node_variable(self, node_id: int) -> int:
        if node_id in (FALSE, TRUE):
            return len(self.variable_names)
        node = self.nodes[node_id]
        assert node is not None
        return node.variable

    def negate(self, root: int) -> int:
        cached = self.not_cache.get(root)
        if cached is not None:
            return cached
        node = self.nodes[root]
        assert node is not None
        result = self.make(node.variable, self.negate(node.low), self.negate(node.high))
        self.not_cache[root] = result
        return result

    def apply(self, operation: str, left: int, right: int) -> int:
        if operation not in {"and", "or", "xor"}:
            raise ContractError("unsupported ROBDD operation")
        if left > right:
            left, right = right, left
        if operation == "and":
            if left == FALSE or right == FALSE:
                return FALSE
            if left == TRUE:
                return right
            if right == TRUE or left == right:
                return left
        elif operation == "or":
            if left == TRUE or right == TRUE:
                return TRUE
            if left == FALSE:
                return right
            if right == FALSE or left == right:
                return left
        else:
            if left == right:
                return FALSE
            if left == FALSE:
                return right
            if right == FALSE:
                return left
            if left == TRUE:
                return self.negate(right)
            if right == TRUE:
                return self.negate(left)
        key = (operation, left, right)
        cached = self.apply_cache.get(key)
        if cached is not None:
            return cached
        top = min(self._node_variable(left), self._node_variable(right))

        def branch(root: int) -> tuple[int, int]:
            if self._node_variable(root) != top:
                return root, root
            node = self.nodes[root]
            assert node is not None
            return node.low, node.high

        left_low, left_high = branch(left)
        right_low, right_high = branch(right)
        low = self.apply(operation, left_low, right_low)
        high = self.apply(operation, left_high, right_high)
        result = self.make(top, low, high)
        self.apply_cache[key] = result
        return result

    def and_all(self, roots: Iterable[int]) -> int:
        result = TRUE
        for root in roots:
            result = self.apply("and", result, root)
            if result == FALSE:
                break
        return result

    def or_all(self, roots: Iterable[int]) -> int:
        result = FALSE
        for root in roots:
            result = self.apply("or", result, root)
            if result == TRUE:
                break
        return result

    def implies(self, premise: int, conclusion: int) -> int:
        return self.apply("or", self.negate(premise), conclusion)

    def equivalent(self, left: int, right: int) -> int:
        return self.negate(self.apply("xor", left, right))

    def evaluate(self, root: int, assignment: dict[str, bool]) -> bool:
        current = root
        while current not in (FALSE, TRUE):
            node = self.nodes[current]
            assert node is not None
            name = self.variable_names[node.variable]
            if name not in assignment:
                raise ContractError(f"missing ROBDD assignment for {name}")
            current = node.high if assignment[name] else node.low
        return current == TRUE

    def smallest_assignment(self, root: int) -> dict[str, bool] | None:
        if root == FALSE:
            return None
        result = {name: False for name in self.variable_names}
        current = root
        while current not in (FALSE, TRUE):
            node = self.nodes[current]
            assert node is not None
            if node.low != FALSE:
                result[self.variable_names[node.variable]] = False
                current = node.low
            else:
                result[self.variable_names[node.variable]] = True
                current = node.high
        return result if current == TRUE else None

    def reachable_node_count(self, root: int) -> int:
        pending = [root]
        seen: set[int] = set()
        while pending:
            node_id = pending.pop()
            if node_id in seen:
                continue
            seen.add(node_id)
            if node_id not in (FALSE, TRUE):
                node = self.nodes[node_id]
                assert node is not None
                pending.extend((node.low, node.high))
        return len(seen)

    def root_digest(self, root: int) -> str:
        cache: dict[int, bytes] = {
            FALSE: hashlib.sha256(b"robdd-terminal-v1\x00").digest(),
            TRUE: hashlib.sha256(b"robdd-terminal-v1\x01").digest(),
        }

        def visit(node_id: int) -> bytes:
            if node_id in cache:
                return cache[node_id]
            node = self.nodes[node_id]
            assert node is not None
            name = self.variable_names[node.variable].encode("utf-8")
            payload = (
                b"robdd-node-v1\x00"
                + len(name).to_bytes(4, "big")
                + name
                + visit(node.low)
                + visit(node.high)
            )
            cache[node_id] = hashlib.sha256(payload).digest()
            return cache[node_id]

        return visit(root).hex()


PAIR_FIELDS = (
    "observed",
    "lateral",
    "oblique",
    "support",
    "lean",
    "full_contains",
    "rim_held",
)


def frozen_variable_order(arity: int) -> tuple[str, ...]:
    if not 2 <= arity <= 5:
        raise ContractError("ROBDD arity must be 2--5")
    names = [f"ground:{node}" for node in range(arity)]
    for left in range(arity):
        for right in range(left + 1, arity):
            names.extend(
                (
                    f"observed:{left}:{right}",
                    f"lateral:{left}:{right}",
                    f"oblique:{left}:{right}",
                    f"support:{left}:{right}",
                    f"support:{right}:{left}",
                    f"lean:{left}:{right}",
                    f"lean:{right}:{left}",
                    f"full_contains:{left}:{right}",
                    f"full_contains:{right}:{left}",
                    f"rim_held:{left}:{right}",
                    f"rim_held:{right}:{left}",
                )
            )
    return tuple(names)


class SymbolicClassifier:
    FORMULA_SERIALIZATION = {
        "touching": "n=2;all-ground;lateral;no-support;no-lean;no-cavity",
        "leaning": "n=2;all-ground;exists-directed-lean;no-support;no-cavity",
        "stacking": "n=2..5;exists-permutation;only-root-ground;exact-support-and-observed-path;no-lean;no-cavity",
        "containing": "n=2..5;exists-container;only-container-ground;every-other-direct-cavity;no-payload-contact;no-lean;support-container-only",
        "piled": "n=3..5;at-least-one-non-ground;observed-connected;support-dag-nonempty;ground-reachable;not-clean-covering-path;no-cavity",
    }

    def __init__(self, arity: int) -> None:
        self.arity = arity
        self.manager = BDDManager(frozen_variable_order(arity))
        self.pairs = tuple(combinations(range(arity), 2))
        self.constraints = self._consistency_constraints()
        self.formulas = {
            "leaning": self._leaning(),
            "stacking": self._stacking(),
            "containing": self._containing(),
            "touching": self._touching(),
            "piled": self._piled(),
        }

    def var(self, name: str, *indices: int) -> int:
        return self.manager.variable(":".join((name, *(str(index) for index in indices))))

    def literal(self, name: str, *indices: int, value: bool = True) -> int:
        root = self.var(name, *indices)
        return root if value else self.manager.negate(root)

    def _all_directed(self, relation: str) -> tuple[tuple[int, int, int], ...]:
        return tuple(
            (left, right, self.var(relation, left, right))
            for left, right in permutations(range(self.arity), 2)
        )

    def _exact_directed(
        self, relation: str, expected: frozenset[tuple[int, int]]
    ) -> int:
        return self.manager.and_all(
            self.literal(relation, source, target, value=(source, target) in expected)
            for source, target in permutations(range(self.arity), 2)
        )
    def _exact_observed(self, expected: frozenset[frozenset[int]]) -> int:
        return self.manager.and_all(
            self.literal("observed", left, right, value=frozenset((left, right)) in expected)
            for left, right in self.pairs
        )

    def _no_cavity(self) -> int:
        return self.manager.and_all(
            self.literal(relation, source, target, value=False)
            for relation in ("full_contains", "rim_held")
            for source, target in permutations(range(self.arity), 2)
        )

    def _consistency_constraints(self) -> int:
        constraints: list[int] = []
        for left, right in self.pairs:
            observed = self.var("observed", left, right)
            lateral = self.var("lateral", left, right)
            oblique = self.var("oblique", left, right)
            directed = tuple(
                self.var(relation, source, target)
                for relation in ("support", "lean", "full_contains", "rim_held")
                for source, target in ((left, right), (right, left))
            )
            ordinary = self.manager.or_all((lateral, *directed))
            for relation in (lateral, *directed):
                constraints.append(self.manager.implies(relation, observed))
            constraints.append(
                self.manager.equivalent(
                    oblique,
                    self.manager.and_all((observed, self.manager.negate(ordinary))),
                )
            )
            for source, target in ((left, right), (right, left)):
                full = self.var("full_contains", source, target)
                rim = self.var("rim_held", source, target)
                lean = self.var("lean", source, target)
                support = self.var("support", source, target)
                constraints.append(self.manager.negate(self.manager.apply("and", full, rim)))
                constraints.append(self.manager.implies(lean, lateral))
                constraints.append(self.manager.negate(self.manager.apply("and", support, lateral)))
        return self.manager.and_all(constraints)

    def _touching(self) -> int:
        if self.arity != 2:
            return FALSE
        return self.manager.and_all(
            (
                self.literal("ground", 0),
                self.literal("ground", 1),
                self.literal("observed", 0, 1),
                self.literal("lateral", 0, 1),
                self._exact_directed("support", frozenset()),
                self._exact_directed("lean", frozenset()),
                self._no_cavity(),
            )
        )

    def _leaning(self) -> int:
        if self.arity != 2:
            return FALSE
        role_maps = []
        for reference, subject in ((0, 1), (1, 0)):
            role_maps.append(
                self.manager.and_all(
                    (
                        self.literal("ground", reference),
                        self.literal("ground", subject),
                        self._exact_directed("lean", frozenset(((reference, subject),))),
                        self._exact_directed("support", frozenset()),
                        self._no_cavity(),
                    )
                )
            )
        return self.manager.or_all(role_maps)

    def _path_formula(self, order: tuple[int, ...], *, include_ground: bool) -> int:
        path = frozenset(zip(order[:-1], order[1:], strict=True))
        observed = frozenset(frozenset(edge) for edge in path)
        rows = [
            self._exact_directed("support", path),
            self._exact_observed(observed),
        ]
        if include_ground:
            rows.extend(
                self.literal("ground", node, value=(node == order[0]))
                for node in range(self.arity)
            )
        return self.manager.and_all(rows)

    def _clean_path(self) -> int:
        return self.manager.or_all(
            self._path_formula(order, include_ground=False)
            for order in permutations(range(self.arity))
        )

    def _stacking(self) -> int:
        if not 2 <= self.arity <= 5:
            return FALSE
        role_maps = tuple(
            self.manager.and_all(
                (
                    self._path_formula(order, include_ground=True),
                    self._exact_directed("lean", frozenset()),
                    self._no_cavity(),
                )
            )
            for order in permutations(range(self.arity))
        )
        return self.manager.or_all(role_maps)

    def _containing(self) -> int:
        if not 2 <= self.arity <= 5:
            return FALSE
        role_maps: list[int] = []
        for container in range(self.arity):
            payloads = tuple(node for node in range(self.arity) if node != container)
            rows = [
                self.literal("ground", node, value=(node == container))
                for node in range(self.arity)
            ]
            rows.append(self._exact_directed("lean", frozenset()))
            for source, target in permutations(range(self.arity), 2):
                full = self.var("full_contains", source, target)
                rim = self.var("rim_held", source, target)
                if source == container and target in payloads:
                    rows.append(self.manager.apply("or", full, rim))
                else:
                    rows.extend((self.manager.negate(full), self.manager.negate(rim)))
            for left, right in combinations(payloads, 2):
                rows.append(self.literal("observed", min(left, right), max(left, right), value=False))
            for source, target in permutations(range(self.arity), 2):
                if source != container or target not in payloads:
                    rows.append(self.literal("support", source, target, value=False))
            role_maps.append(self.manager.and_all(rows))
        return self.manager.or_all(role_maps)

    def _observed_connected(self) -> int:
        # Every nontrivial cut with node 0 on the left has an observed crossing.
        cuts: list[int] = []
        tail = tuple(range(1, self.arity))
        for mask in range(1 << len(tail)):
            left = {0}
            left.update(tail[index] for index in range(len(tail)) if mask & (1 << index))
            if len(left) == self.arity:
                continue
            crossing = tuple(
                self.var("observed", min(a, b), max(a, b))
                for a in left
                for b in range(self.arity)
                if b not in left
            )
            cuts.append(self.manager.or_all(crossing))
        return self.manager.and_all(cuts)

    def _support_acyclic(self) -> int:
        constraints: list[int] = []
        for length in range(2, self.arity + 1):
            seen: set[tuple[tuple[int, int], ...]] = set()
            for cycle in permutations(range(self.arity), length):
                edges = tuple(
                    (cycle[index], cycle[(index + 1) % length]) for index in range(length)
                )
                rotations = tuple(edges[offset:] + edges[:offset] for offset in range(length))
                canonical = min(rotations)
                if canonical in seen:
                    continue
                seen.add(canonical)
                constraints.append(
                    self.manager.negate(
                        self.manager.and_all(self.var("support", source, target) for source, target in edges)
                    )
                )
        return self.manager.and_all(constraints)

    def _simple_paths(self, source: int, target: int) -> tuple[tuple[int, ...], ...]:
        middle = tuple(node for node in range(self.arity) if node not in {source, target})
        paths: list[tuple[int, ...]] = [(source, target)]
        for length in range(1, len(middle) + 1):
            paths.extend((source, *route, target) for route in permutations(middle, length))
        return tuple(paths)

    def _ground_reachable(self) -> int:
        node_constraints: list[int] = []
        for target in range(self.arity):
            alternatives = [self.var("ground", target)]
            for source in range(self.arity):
                if source == target:
                    continue
                for path in self._simple_paths(source, target):
                    alternatives.append(
                        self.manager.and_all(
                            (
                                self.var("ground", source),
                                *(
                                    self.var("support", path[index], path[index + 1])
                                    for index in range(len(path) - 1)
                                ),
                            )
                        )
                    )
            node_constraints.append(self.manager.or_all(alternatives))
        return self.manager.and_all(node_constraints)

    def _piled(self) -> int:
        if not 3 <= self.arity <= 5:
            return FALSE
        support_bits = tuple(
            self.var("support", source, target)
            for source, target in permutations(range(self.arity), 2)
        )
        return self.manager.and_all(
            (
                self.manager.or_all(
                    self.literal("ground", node, value=False)
                    for node in range(self.arity)
                ),
                self._observed_connected(),
                self.manager.or_all(support_bits),
                self._support_acyclic(),
                self._ground_reachable(),
                self.manager.negate(self._clean_path()),
                self._no_cavity(),
            )
        )


def assignment_from_relations(relations: SceneRelations) -> dict[str, bool]:
    """Project a complete runtime graph into the frozen symbolic variables."""

    ids = relations.object_ids
    index = {object_id: position for position, object_id in enumerate(ids)}
    assignment = {name: False for name in frozen_variable_order(len(ids))}
    for node in relations.nodes:
        assignment[f"ground:{index[node.object_id]}"] = node.ground
    for pair in relations.pairs:
        left = index[pair.source]
        right = index[pair.target]
        assignment[f"observed:{left}:{right}"] = pair.observed_contact
        assignment[f"lateral:{left}:{right}"] = pair.lateral
        assignment[f"oblique:{left}:{right}"] = pair.oblique
        for relation, attribute in (
            ("support", "support"),
            ("lean", "lean"),
            ("full_contains", "full_contains"),
            ("rim_held", "rim_held"),
        ):
            assignment[f"{relation}:{left}:{right}"] = bool(
                getattr(pair, attribute)(pair.source, pair.target)
            )
            assignment[f"{relation}:{right}:{left}"] = bool(
                getattr(pair, attribute)(pair.target, pair.source)
            )
    return assignment


def symbolic_matching_primary_predicates(relations: SceneRelations) -> tuple[str, ...]:
    symbolic = SymbolicClassifier(len(relations.nodes))
    assignment = assignment_from_relations(relations)
    if not symbolic.manager.evaluate(symbolic.constraints, assignment):
        raise ContractError("runtime relation graph violates symbolic primitive constraints")
    order = ("leaning", "stacking", "containing", "touching", "piled")
    return tuple(
        name
        for name in order
        if symbolic.manager.evaluate(symbolic.formulas[name], assignment)
    )


def verify_exclusivity(*, source_root: Path | None = None) -> dict[str, object]:
    """Build every arity proof and return canonical JSON-compatible evidence."""

    if source_root is None:
        source_root = Path(__file__).resolve().parents[3]
    classifier_path = source_root / "src/comob_v2/interactions/classifier.py"
    robdd_path = source_root / "src/comob_v2/interactions/robdd.py"
    source_digest = hashlib.sha256(
        classifier_path.read_bytes() + b"\x00" + robdd_path.read_bytes()
    ).hexdigest()
    arities: dict[str, object] = {}
    primary_order = ("leaning", "stacking", "containing", "touching", "piled")
    for arity in range(2, 6):
        symbolic = SymbolicClassifier(arity)
        manager = symbolic.manager
        pairwise: dict[str, object] = {}
        for left, right in combinations(primary_order, 2):
            overlap = manager.and_all(
                (symbolic.constraints, symbolic.formulas[left], symbolic.formulas[right])
            )
            counterexample = manager.smallest_assignment(overlap)
            pairwise[f"{left}__{right}"] = {
                "false_terminal": overlap == FALSE,
                "counterexample": counterexample,
            }
            if overlap != FALSE:
                raise ContractError(f"ROBDD exclusivity counterexample: {left}/{right}/{arity}")
        roots = {
            name: {
                "root_digest": manager.root_digest(root),
                "reachable_node_count": manager.reachable_node_count(root),
                "satisfiable_under_constraints": manager.and_all((symbolic.constraints, root)) != FALSE,
            }
            for name, root in symbolic.formulas.items()
        }
        arities[str(arity)] = {
            "variable_order": list(manager.variable_names),
            "constraint_root_digest": manager.root_digest(symbolic.constraints),
            "constraint_node_count": manager.reachable_node_count(symbolic.constraints),
            "formula_roots": roots,
            "pairwise_exclusivity": pairwise,
        }
    return {
        "schema": "slice-b-robdd-proof-v1",
        "source_sha256": source_digest,
        "formula_serialization": SymbolicClassifier.FORMULA_SERIALIZATION,
        "arities": arities,
    }
