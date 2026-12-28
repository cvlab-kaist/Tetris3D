"""The single exact ``balance-policy-v1`` evaluator."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Context, Decimal, ROUND_CEILING, ROUND_FLOOR
from fractions import Fraction
from math import ceil
from typing import Iterable, Mapping

from comob_v2.contracts.errors import ContractError
from comob_v2.contracts.rational import ceil_fraction


def nearest_rank(values: Iterable[int], numerator: int, denominator: int = 100) -> int:
    if not 0 < numerator <= denominator or denominator <= 0:
        raise ContractError("invalid percentile")
    positive = sorted(value for value in values if value > 0)
    if not positive:
        raise ContractError("nearest-rank percentile has no positive uses")
    index = ceil_fraction(Fraction(numerator * len(positive), denominator)) - 1
    return positive[index]


def exact_gini(all_eligible_counts: Iterable[int]) -> Fraction:
    values = sorted(all_eligible_counts)
    if not values or any(isinstance(value, bool) or not isinstance(value, int) or value < 0 for value in values):
        raise ContractError("Gini input must be nonempty nonnegative integer counts")
    total = sum(values)
    if total == 0:
        raise ContractError("zero-use Gini denominator")
    population = len(values)
    numerator = sum((2 * index - population - 1) * value for index, value in enumerate(values, 1))
    return Fraction(numerator, population * total)


def set_duplicate_rate(scene_count: int, unique_unordered_sets: int) -> Fraction:
    if scene_count <= 0 or not 0 <= unique_unordered_sets <= scene_count:
        raise ContractError("invalid scene/set counts")
    return Fraction(scene_count - unique_unordered_sets, scene_count)


def pair_repeat_rate(pair_occurrences: int, unique_pair_keys: int) -> Fraction:
    if pair_occurrences < 0 or not 0 <= unique_pair_keys <= pair_occurrences:
        raise ContractError("invalid pair counts")
    if pair_occurrences == 0:
        return Fraction(0, 1)
    return Fraction(pair_occurrences - unique_pair_keys, pair_occurrences)


def maximum_pair_multiplicity(target_scenes: int) -> int:
    if target_scenes <= 0:
        raise ContractError("target scene count must be positive")
    return max(2, ceil_fraction(Fraction(3 * target_scenes, 100_000)))


def _quantiles_at_precision(n: int, p: Fraction, precision: int) -> tuple[int, int] | None:
    lower = Context(prec=precision, rounding=ROUND_FLOOR, Emin=-999_999_999, Emax=999_999_999)
    upper = Context(prec=precision, rounding=ROUND_CEILING, Emin=-999_999_999, Emax=999_999_999)
    da, db = Decimal(p.numerator), Decimal(p.denominator)
    p_lo, p_hi = lower.divide(da, db), upper.divide(da, db)
    q_num = p.denominator - p.numerator
    q_lo = lower.divide(Decimal(q_num), db)
    q_hi = upper.divide(Decimal(q_num), db)
    term_lo = lower.power(q_lo, n)
    term_hi = upper.power(q_hi, n)
    cdf_lo, cdf_hi = term_lo, term_hi
    low_target = Decimal(1) / Decimal(200)
    high_target = Decimal(199) / Decimal(200)
    low_quantile: int | None = None
    high_quantile: int | None = None
    for k in range(n + 1):
        if low_quantile is None:
            if cdf_lo >= low_target:
                low_quantile = k
            elif cdf_hi >= low_target:
                return None
        if high_quantile is None:
            if cdf_lo >= high_target:
                high_quantile = k
            elif cdf_hi >= high_target:
                return None
        if high_quantile is not None:
            if low_quantile is None:
                raise ContractError("binomial quantile ordering failure")
            return low_quantile, high_quantile
        if k == n:
            break
        factor_num = n - k
        factor_den = k + 1
        ratio_lo = lower.divide(lower.multiply(Decimal(factor_num), p_lo), lower.multiply(Decimal(factor_den), q_hi))
        ratio_hi = upper.divide(upper.multiply(Decimal(factor_num), p_hi), upper.multiply(Decimal(factor_den), q_lo))
        term_lo = lower.multiply(term_lo, ratio_lo)
        term_hi = upper.multiply(term_hi, ratio_hi)
        cdf_lo = lower.add(cdf_lo, term_lo)
        cdf_hi = upper.add(cdf_hi, term_hi)
    raise ContractError("binomial CDF did not reach its required thresholds")


def central_binomial_99_interval(n: int, p: Fraction) -> tuple[int, int]:
    if isinstance(n, bool) or not isinstance(n, int) or n < 0:
        raise ContractError("binomial trial count must be nonnegative")
    if not Fraction(0, 1) <= p <= Fraction(1, 1):
        raise ContractError("binomial probability outside [0,1]")
    if p == 0:
        return 0, 0
    if p == 1:
        return n, n
    for precision in (80, 160, 320, 640):
        result = _quantiles_at_precision(n, p, precision)
        if result is not None:
            return result
    raise ContractError("binomial CDF comparison could not be certified")


def source_balance_pass(
    *, eligible: int, source_eligible: int, slots: int, source_slots: int
) -> tuple[bool, tuple[int, int]]:
    if eligible <= 0 or slots <= 0 or not 0 <= source_eligible <= eligible or not 0 <= source_slots <= slots:
        raise ContractError("invalid source-balance population")
    expected = Fraction(source_eligible, eligible)
    observed = Fraction(source_slots, slots)
    interval = central_binomial_99_interval(slots, expected)
    passed = abs(observed - expected) <= Fraction(1, 50) or interval[0] <= source_slots <= interval[1]
    return passed, interval


@dataclass(frozen=True, slots=True)
class PopulationEvaluation:
    eligible: int
    slots: int
    unique_used: int
    reuse_ratio: int
    p99_reuse: int
    maximum_reuse: int
    gini: Fraction
    passed: bool
    failures: tuple[str, ...]


def evaluate_population(all_eligible_counts: Iterable[int], slots: int) -> PopulationEvaluation:
    counts = tuple(all_eligible_counts)
    eligible = len(counts)
    if eligible == 0 or slots <= 0 or sum(counts) != slots:
        raise ContractError("population counts/slots are empty or inconsistent")
    unique_used = sum(value > 0 for value in counts)
    ratio = ceil_fraction(Fraction(slots, eligible))
    p99 = nearest_rank(counts, 99)
    maximum = max(counts)
    gini = exact_gini(counts)
    failures: list[str] = []
    if eligible < min(slots, 1000):
        failures.append("eligible_pool")
    if ratio > 20:
        failures.append("reuse_ratio")
    if 10 * unique_used < 9 * min(eligible, slots):
        failures.append("unique_coverage")
    if p99 > min(max(2, 2 * ratio), 40):
        failures.append("p99_reuse")
    if maximum > min(max(3, 3 * ratio), 60):
        failures.append("maximum_reuse")
    if gini > Fraction(1, 4):
        failures.append("gini")
    return PopulationEvaluation(
        eligible=eligible,
        slots=slots,
        unique_used=unique_used,
        reuse_ratio=ratio,
        p99_reuse=p99,
        maximum_reuse=maximum,
        gini=gini,
        passed=not failures,
        failures=tuple(failures),
    )


def evaluate_duplicate_gates(
    *,
    target_scenes: int,
    unique_unordered_sets: int,
    pair_occurrences: int,
    unique_pair_keys: int,
    observed_max_pair_multiplicity: int,
    identical_full_recipe_duplicates: int,
) -> Mapping[str, bool]:
    return {
        "set_duplicate": set_duplicate_rate(target_scenes, unique_unordered_sets) <= Fraction(1, 1000),
        "pair_repeat": pair_repeat_rate(pair_occurrences, unique_pair_keys) <= Fraction(1, 200),
        "pair_multiplicity": observed_max_pair_multiplicity <= maximum_pair_multiplicity(target_scenes),
        "full_recipe_duplicates": identical_full_recipe_duplicates == 0,
    }

