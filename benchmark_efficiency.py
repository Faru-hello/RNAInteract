#!/usr/bin/env python3
"""Time, memory and approximation error versus sequence length and sample budget.

    python scripts/benchmark_efficiency.py --out results --lengths 50,100,200,300,400 --sizes 250,500,1000,2000,4000
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import matplotlib
matplotlib.use("Agg")

from rnainteract.config import Config
from rnainteract.efficiency import benchmark, plot_efficiency
from rnainteract.engines import make_engine_factory


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="results")
    ap.add_argument("--engine", choices=("vienna", "toy"), default="vienna")
    ap.add_argument("--lengths", default="50,100,200,300,400")
    ap.add_argument("--sizes", default="250,500,1000,2000,4000")
    ap.add_argument("--kmax", type=int, default=15)
    args = ap.parse_args()
    cfg = Config()
    params = "turner2004" if args.engine == "vienna" else "toyA"
    os.makedirs(args.out, exist_ok=True)
    df = benchmark(make_engine_factory(args.engine, cfg), params, [int(x) for x in args.lengths.split(",")],
                   [int(x) for x in args.sizes.split(",")], args.kmax)
    df.to_csv(os.path.join(args.out, "efficiency.csv"), index=False)
    fig = plot_efficiency(df)
    fig.savefig(os.path.join(args.out, "fig9_efficiency.png"), dpi=200, bbox_inches="tight")
    fig.savefig(os.path.join(args.out, "fig9_efficiency.pdf"), bbox_inches="tight")
    print(df.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
