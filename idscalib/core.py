"""Exact small-scale model of an IDS threshold calibrated on its own non-alerts.

Reconstruction (from the abstract of arXiv:2612.33675 only; the full text was
not used): negative scores are mapped through their population CDF, so a
negative score is U ~ Uniform(0, 1) and a threshold is its population
quantile T.  The initial threshold is T0 = 1 - alpha (population FPR alpha).
Only non-alerts (U <= current threshold) are admitted to the buffer.
Updating begins after ``start`` admissions; with ``n`` admitted scores the
threshold is the r_n-th smallest buffer entry, where the rank schedule is

    r_n = ceil((1 - alpha) * (n + 1)),     a_n = n - r_n  (allowance).

Exact expectation recursion.  Invariant: conditional on the current
threshold T, the buffer entries below T are i.i.d. Uniform(0, T).  This
holds at the first update (order statistics of i.i.d. Uniform(0, T0)
samples), is preserved by interim admissions (Uniform(0, T)), and is
preserved at a drop: when the allowance a_n increments, the new threshold
is the maximum of the below-threshold pool plus the triggering admission,
B i.i.d. Uniform(0, T) candidates in total, so

    E[T' | T] = T * B / (B + 1),   E[T'^k | T] = T^k * B / (B + k),
    E[1 / T' | T] = (1 / T) * B / (B - 1)   (B >= 2).

Between allowance increments the threshold is constant.  Two timing
conventions are implemented: ``lag=0`` applies an allowance increment at
the admission that triggers it (B = r_n); ``lag=1`` applies it one
admission later, so one extra below-threshold admission joins the pool
(B = r_n + 1).  For alpha = 2%, buffer 720, start 120, lag=1 reproduces
the abstract's 6.9854% and start=720 reproduces its sharp 3.9029% bound.

All exact quantities are fractions.Fraction.  Monte Carlo helpers use only
the standard library and are for cross-checking, not for headline numbers.
"""

from __future__ import annotations

import bisect
import itertools
import math
import random
from fractions import Fraction


def _check_alpha(alpha: Fraction) -> None:
    if not (Fraction(0) < alpha < Fraction(1)):
        raise ValueError("alpha must lie in (0, 1)")


def rank(n: int, alpha: Fraction) -> int:
    """Rank schedule r_n = ceil((1-alpha)(n+1)), capped at n."""
    _check_alpha(alpha)
    if n < 1:
        raise ValueError("n must be >= 1")
    return min(n, math.ceil((1 - alpha) * (n + 1)))


def allowance(n: int, alpha: Fraction) -> int:
    """Number of buffer entries allowed above the threshold, a_n = n - r_n."""
    return n - rank(n, alpha)


def drop_schedule(start: int, m: int, alpha: Fraction, lag: int = 1):
    """Allowance increments in (start, m] as (n, B) pairs.

    ``n`` is the admission count at which the allowance increments and
    ``B`` is the candidate-pool size for the threshold drop.
    """
    if lag not in (0, 1):
        raise ValueError("lag must be 0 or 1")
    if not (1 <= start <= m):
        raise ValueError("need 1 <= start <= m")
    drops = []
    for n in range(start + 1, m + 1):
        if allowance(n, alpha) > allowance(n - 1, alpha):
            drops.append((n, rank(n, alpha) + lag))
    return drops


def expected_threshold_power(
    start: int, m: int, alpha: Fraction, lag: int = 1, power: int = 1
) -> Fraction:
    """Exact E[T_m ** power] for integer power >= 1.

    First update: T_start / (1-alpha) is the r_start-th order statistic of
    ``start`` i.i.d. uniforms, i.e. Beta(r_start, a_start + 1), whose
    ``power``-th moment is prod_{j<power} (r_start+j)/(start+1+j).
    Each drop multiplies the moment by B/(B+power).
    """
    if power < 1:
        raise ValueError("power must be >= 1")
    r0 = rank(start, alpha)
    moment = (1 - alpha) ** power
    for j in range(power):
        moment *= Fraction(r0 + j, start + 1 + j)
    for _, b in drop_schedule(start, m, alpha, lag):
        moment *= Fraction(b, b + power)
    return moment


def expected_alert(start: int, m: int, alpha: Fraction, lag: int = 1) -> Fraction:
    """Exact expected alert probability on the next negative, E[1 - T_m]."""
    return 1 - expected_threshold_power(start, m, alpha, lag, 1)


def alert_variance(start: int, m: int, alpha: Fraction, lag: int = 1) -> Fraction:
    """Exact Var(1 - T_m) = Var(T_m)."""
    mean = expected_threshold_power(start, m, alpha, lag, 1)
    second = expected_threshold_power(start, m, alpha, lag, 2)
    return second - mean * mean


def expected_inverse_threshold(
    start: int, m: int, alpha: Fraction, lag: int = 1
) -> Fraction:
    """Exact E[1 / T_m]; the expected stream arrivals per admission.

    A stream negative is admitted with probability T, so the expected
    waiting time for the next admission given T is 1/T.  Requires
    r_start >= 2 so the Beta inverse moment is finite.
    """
    r0 = rank(start, alpha)
    if r0 < 2:
        raise ValueError("need rank(start) >= 2 for a finite inverse moment")
    value = Fraction(1, 1) / (1 - alpha) * Fraction(start, r0 - 1)
    for _, b in drop_schedule(start, m, alpha, lag):
        if b < 2:
            raise ValueError("drop pool too small for inverse moment")
        value *= Fraction(b, b - 1)
    return value


def beta_cdf_integer(x: Fraction, a: int, b: int) -> Fraction:
    """Exact CDF of Beta(a, b) at rational x, via the binomial identity.

    P(Beta(a,b) <= x) = P(Binomial(a+b-1, x) >= a).
    """
    if a < 1 or b < 1:
        raise ValueError("a, b must be >= 1")
    if x <= 0:
        return Fraction(0)
    if x >= 1:
        return Fraction(1)
    n = a + b - 1
    total = Fraction(0)
    for k in range(a, n + 1):
        total += Fraction(math.comb(n, k)) * x**k * (1 - x) ** (n - k)
    return total


def late_update_alert_tail(m: int, alpha: Fraction, alert_level: Fraction) -> Fraction:
    """P(next-negative alert prob > alert_level) when updates start at m.

    T_m / (1-alpha) ~ Beta(r_m, a_m + 1), so the tail is a Beta CDF.
    """
    r_m = rank(m, alpha)
    a_m = allowance(m, alpha)
    x = (1 - alert_level) / (1 - alpha)
    return beta_cdf_integer(x, r_m, a_m + 1)


def admit_all_alert(m: int, alpha: Fraction) -> Fraction:
    """Expected alert if every score is admitted (no selection bias).

    Threshold is the r_m-th order statistic of m i.i.d. Uniform(0,1):
    E[1 - T] = (a_m + 1) / (m + 1).
    """
    return Fraction(allowance(m, alpha) + 1, m + 1)


def fixed_threshold_alert(alpha: Fraction) -> Fraction:
    """Expected alert if the threshold never updates: exactly alpha."""
    _check_alpha(alpha)
    return alpha


def reset_alert(start: int, m: int, alpha: Fraction, lag: int = 1) -> Fraction:
    """Alert after a hard reset to fresh calibration then selective updates.

    A reset restarts the admission count, so this equals expected_alert;
    it is named separately to make the defence comparison explicit.
    """
    return expected_alert(start, m, alpha, lag)


def threshold_path(scores, alpha: Fraction, start: int, m: int, lag: int = 1):
    """Deterministic threshold path for a given admitted-score sequence.

    ``scores`` are admitted values (already known to be non-alerts under
    the running threshold in a real deployment; here they are taken as
    given so monotonicity can be brute-forced on arbitrary paths).
    Returns the list of thresholds after each admission from ``start`` on.
    Once the buffer is full (len == m) it becomes FIFO.
    """
    buffer: list = []
    threshold = 1 - alpha
    path = []
    pending_drop = False
    for i, x in enumerate(scores, start=1):
        if len(buffer) < m:
            buffer.append(x)
        else:
            buffer.pop(0)
            buffer.append(x)
        if i >= start:
            if lag == 1 and i > start and allowance(i, alpha) > allowance(i - 1, alpha):
                pending_drop = True
            elif lag == 1 and pending_drop:
                pending_drop = False
                threshold = sorted(buffer)[rank(i, alpha) - 1]
            elif lag == 0 or i == start:
                threshold = sorted(buffer)[rank(i, alpha) - 1]
            # lag == 1 and no pending drop: threshold unchanged this step
            path.append(threshold)
    return path


def brute_force_monotone(grid, alpha: Fraction, start: int, m: int, lag: int = 1):
    """Check threshold monotonicity over all admissible paths on a grid.

    A path is admissible if every admitted score is <= the threshold in
    force when it arrives (the defining non-alert condition).  Paths are
    enumerated recursively with pruning; returns (paths, violations).
    """
    paths = 0
    violations = 0

    def rec(scores):
        nonlocal paths, violations
        if len(scores) == m:
            path = threshold_path(scores, alpha, start, m, lag)
            paths += 1
            if any(path[i + 1] > path[i] for i in range(len(path) - 1)):
                violations += 1
            return
        # Threshold in force for the next admission.
        if len(scores) < start:
            current = 1 - alpha
        else:
            current = threshold_path(scores, alpha, start, m, lag)[-1]
        for x in grid:
            if x <= current:
                rec(scores + [x])

    rec([])
    return paths, violations


def simulate_alert(
    start: int,
    m: int,
    alpha: float,
    lag: int = 1,
    trials: int = 2000,
    seed: int = 20261222,
    extra_admissions: int = 0,
):
    """Monte Carlo mean alert probability after m (+extra) admissions.

    Buffer fills to m, then FIFO.  ``extra_admissions`` continues past a
    full buffer to probe later replacement cycles.  Returns (mean, se).
    """
    rng = random.Random(seed)
    alpha_f = Fraction(alpha).limit_denominator(10**6)
    ranks = [0] + [rank(n, alpha_f) for n in range(1, m + 1)]
    allowances = [0] + [allowance(n, alpha_f) for n in range(1, m + 1)]
    total = m + extra_admissions
    finals = []
    for _ in range(trials):
        buffer: list[float] = []
        ordered: list[float] = []
        threshold = 1.0 - alpha
        pos = 0
        pending = False
        for i in range(1, total + 1):
            x = rng.random() * threshold
            if len(buffer) < m:
                buffer.append(x)
                bisect.insort(ordered, x)
            else:
                old = buffer[pos]
                buffer[pos] = x
                pos = (pos + 1) % m
                del ordered[bisect.bisect_left(ordered, old)]
                bisect.insort(ordered, x)
            if i >= start:
                n_eff = min(i, m)
                if lag == 1 and start < i <= m and allowances[i] > allowances[i - 1]:
                    pending = True
                elif lag == 1 and pending:
                    pending = False
                    threshold = ordered[ranks[n_eff] - 1]
                elif lag == 0 or i == start or i > m:
                    threshold = ordered[ranks[n_eff] - 1]
        finals.append(1.0 - threshold)
    mean = sum(finals) / trials
    var = sum((v - mean) ** 2 for v in finals) / trials
    return mean, math.sqrt(var / trials)


def crossover_start(m: int, alpha: Fraction, multiple: Fraction, lag: int = 1):
    """Largest start s in [1, m] whose expected alert exceeds multiple*alpha.

    Returns None if even s=1 stays at or below the level.  Expected alert
    is non-increasing in s (checked in the tests), so this is a threshold.
    """
    # Float scan in log space (exact Fractions for every s are needlessly
    # heavy); the returned boundary is verified exactly by the caller/tests.
    level = float(multiple * alpha)
    best = None
    for s in range(1, m + 1):
        log_t = math.log1p(-float(alpha)) + math.log(rank(s, alpha)) - math.log(s + 1)
        for _, b in drop_schedule(s, m, alpha, lag):
            log_t += math.log(b) - math.log(b + 1)
        if 1.0 - math.exp(log_t) > level:
            best = s
    return best
