"""Evaluate DRQ on a target-aligned series."""

import argparse
import numpy as np
import pandas as pd
from drq import ALPHAS, predict


def split(y, f, h):
    """Chronological paper split, preserving gaps in the target clock."""
    if h < 1:
        raise ValueError("h must be positive")
    ok = np.isfinite(y - f)
    x = np.flatnonzero(ok[:-h] & ok[h:])
    rest, test = x[:-800], x[-800:]
    size = min(600, max(200, len(rest) // 6))
    train, cal = rest[:-size], rest[-size:]
    if len(train) <= 300:
        raise ValueError("Insufficient eligible history")
    train = train[train + h <= cal[0]]
    if len(train) <= 300:
        raise ValueError("Need over 300 mature training rows")
    return train, cal, test


def demo():
    rng = np.random.default_rng(811)
    T = np.arange(3200)
    y = 10 + np.sin(2 * np.pi * T / 24) + rng.normal(size=len(T)) * 0.35
    return pd.DataFrame(dict(time=T, y=y, forecast=np.roll(y, 1) + 0.2)).iloc[1:]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", nargs="?")
    parser.add_argument("--lead", type=int, default=1)
    parser.add_argument("--period", type=int, default=24)
    parser.add_argument("--output")
    args = parser.parse_args()
    if not args.csv and (args.lead, args.period) != (1, 24):
        parser.error("The synthetic example uses lead 1 and period 24")
    df = pd.read_csv(args.csv, float_precision="round_trip") if args.csv else demo()
    T = df.time.to_numpy()
    y, f = df.y.to_numpy(float), df.forecast.to_numpy(float)
    h = args.lead
    train, cal, test = split(y, f, h)
    _, bounds = predict(T, y, f, train, cal, test, h, args.period)
    t = test + h
    out = pd.DataFrame(dict(origin=T[test], target=T[t], y=y[t], forecast=f[t]))
    print("Level    Coverage    Mean width    Winkler")
    for j, a in enumerate(ALPHAS):
        level = round(100 * (1 - a))
        lo, hi = bounds[:, j].T
        r = y[t] - f[t]
        width = hi - lo
        score = width + 2 / a * (np.maximum(lo - r, 0) + np.maximum(r - hi, 0))
        print(
            f"{level:3}%    {np.mean((lo<=r)&(r<=hi)):8.2%}    {width.mean():10.4f}    {score.mean():7.4f}"
        )
        out[f"lower_{level}"] = f[t] + lo
        out[f"upper_{level}"] = f[t] + hi
    if args.output:
        out.to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
