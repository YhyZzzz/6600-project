"""Reconstruct held-out RMSE for the two 256-bar output heads from aggregate moments.

The means below summarize the raw test forecasts in the head-improvements run.
Observed returns and raw forecasts are in basis points. The calibration parameters
were fitted on 2023 returns, before testing. No market-data rows are required.
"""

import argparse
from math import sqrt
from typing import NamedTuple


class Head(NamedTuple):
    mean_p: float
    mean_p2: float
    mean_py: float
    intercept: float
    slope: float


# y = observed return, p = original forecast. Each mean covers the same 10,889 bars.
MEAN_Y = 0.09322645600332555
MEAN_Y2 = 269.1385730148405
HEADS = {
    "TimesFM": Head(0.21339120995082267, 3.4739924617900586, -2.924037552919495,
                    0.15311039229959314, 0.1977302575502415),
    "G-TimesFM": Head(0.1384563890303922, 2.360013837703391, -1.041511824048606,
                      0.21121498374868772, 0.0),
}


def rmse(head, intercept, slope):
    """Square root of mean((y - intercept - slope * p) ** 2), expanded."""
    mean_squared_prediction = intercept**2 + 2 * intercept * slope * head.mean_p + slope**2 * head.mean_p2
    mean_target_times_prediction = intercept * MEAN_Y + slope * head.mean_py
    return sqrt(MEAN_Y2 - 2 * mean_target_times_prediction + mean_squared_prediction)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--forecast", type=float, default=10.0,
                        help="Illustrative raw next-bar forecast, in bp (default 10).")
    forecast = parser.parse_args().forecast

    print("Held-out RMSE on 10,889 common SPY bars (bp)")
    print(f"{'Model':<12} {'Original':>11} {'Calibrated':>12}")
    for name, head in HEADS.items():
        print(f"{name:<12} {rmse(head, 0, 1):11.6f} {rmse(head, head.intercept, head.slope):12.6f}")

    print(f"\nApply the fitted heads to an illustrative {forecast:+g} bp raw forecast")
    for name, head in HEADS.items():
        print(f"{name:<12} {head.intercept + head.slope * forecast:+.6f} bp")
    print("The fitted G-TimesFM slope is zero, so its calibrated output is constant.")


if __name__ == "__main__":
    main()
