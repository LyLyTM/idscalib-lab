"""Print the exact tables behind the README (standard library only)."""

import os
import sys
from fractions import Fraction

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from idscalib.core import (
    admit_all_alert,
    alert_variance,
    crossover_start,
    drop_schedule,
    expected_alert,
    expected_inverse_threshold,
    late_update_alert_tail,
    simulate_alert,
)

ALPHA = Fraction(1, 50)


def pct(x) -> str:
    return f"{float(x) * 100:.4f}%"


def main() -> None:
    print("== 1. Expected alert by update start (m=720, alpha=2%) ==")
    for lag in (1, 0):
        row = " ".join(
            f"s={s}:{pct(expected_alert(s, 720, ALPHA, lag))}"
            for s in (1, 49, 99, 120, 200, 400, 683, 699, 720)
        )
        print(f"lag={lag}  {row}")

    print("\n== 2. Drop schedule (start=120, lag=1) ==")
    print(drop_schedule(120, 720, ALPHA, lag=1))

    print("\n== 3. Spread and stream cost (start=120, m=720) ==")
    print("sd of alert prob (pp):", round(float(alert_variance(120, 720, ALPHA, 1)) ** 0.5 * 100, 4))
    print("E[arrivals per admission]:", round(float(expected_inverse_threshold(120, 720, ALPHA, 1)), 6),
          "vs fixed threshold", round(1 / 0.98, 6))

    print("\n== 4. Defences (m=720, alpha=2%) ==")
    print("fixed threshold:", pct(ALPHA))
    print("admit all scores:", pct(admit_all_alert(720, ALPHA)))
    print("selective, start=720:", pct(expected_alert(720, 720, ALPHA, 1)))
    print("selective, start=120:", pct(expected_alert(120, 720, ALPHA, 1)))

    print("\n== 5. Late-update tail P(alert prob > level), start=m=720 ==")
    for level in (Fraction(3, 100), Fraction(4, 100), Fraction(5, 100)):
        print(f"level {pct(level)}: {float(late_update_alert_tail(720, ALPHA, level)):.6f}")

    print("\n== 6. Crossover starts (m=720) ==")
    for mult in (2, 3):
        print(f"alert > {mult}x alpha for start <= {crossover_start(720, ALPHA, Fraction(mult), 1)}")

    print("\n== 7. Alpha scaling (start=120, m=720) ==")
    for alpha in (Fraction(1, 100), Fraction(1, 50), Fraction(1, 20), Fraction(1, 10)):
        alert = expected_alert(120, 720, alpha, 1)
        print(f"alpha={float(alpha):.2f} alert={pct(alert)} mult={float(alert / alpha):.3f} "
              f"late={pct(expected_alert(720, 720, alpha, 1))}")

    print("\n== 8. Buffer growth (start=120, alpha=2%) ==")
    for m in (120, 240, 720, 1440, 2880, 5760, 11520):
        print(f"m={m}: {pct(expected_alert(120, m, ALPHA, 1))}")

    print("\n== 9. Monte Carlo cross-check + FIFO cycles (seed fixed) ==")
    for extra in (0, 720, 2160):
        mean, se = simulate_alert(120, 720, 0.02, lag=1, trials=800,
                                  seed=20261222, extra_admissions=extra)
        print(f"extra={extra}: alert={mean * 100:.4f}% +- {se * 100:.4f}pp")


if __name__ == "__main__":
    main()
