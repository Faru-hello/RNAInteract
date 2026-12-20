#!/usr/bin/env python3
"""Run the full study: resumable compute phase (one shard file per component x seed x RNA) and an analysis phase.

    # quick end-to-end check
    python scripts/run_experiments.py --out results_quick --profile quick --seeds 42,43 --transfer bpseq:archiveii
    # paper settings: 40 RNAs per family, 5 seeds, 10,000 bootstrap resamples, ArchiveII transfer, reliability study
    python scripts/run_experiments.py --out results --profile full --seeds 42,43,44,45,46 --transfer bpseq:archiveii
    # offline smoke test on a toy model (never report these numbers)
    python scripts/run_experiments.py --out results_toy --engine toy

The compute phase writes ``<out>/shards/*.csv`` and can be interrupted and restarted: finished shards are skipped
(``--time-budget SECONDS`` stops cleanly before the budget is spent, e.g. for notebook cells with a time limit).
``--phase analyze`` merges the shards and writes every table and figure. ``--phase all`` (default) does both.

Work is ordered so that an interrupted run is still balanced: seed 1 of every component, then seed 2 of every component...
Components: ``main`` (RNAStrAlign, reference structures), ``transfer`` (ArchiveII, same conditions), ``calibrated``
(RNAStrAlign sequences, truth drawn from the model's own ensemble; reliability study).
"""
from __future__ import annotations

import argparse
import dataclasses
import glob
import json
import logging
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import matplotlib
matplotlib.use("Agg")
import pandas as pd

from rnainteract import report as A
from rnainteract.config import Config
from rnainteract.data import (BPSEQ_SOURCES, RNARecord, _normalise_columns, _read_url_table, _stream_hf, analysed_families,
                              build_transfer_set, clean_pool, compatibility_report, dataset_fingerprint, filter_and_sample,
                              load_bpseq_tar, load_records, to_dotbracket)
from rnainteract.engines import available_param_sets, make_engine_factory
from rnainteract.experiments import default_conditions, diagnostic_conditions, refold_subset, run_experiments
from rnainteract.reproducibility import write_manifest
from rnainteract.structure import parse_dotbracket

log = logging.getLogger("run")


def build_config(args) -> Config:
    kw = dict(seed=args.seed, datasets=tuple(args.datasets.split(",")))
    if args.profile == "quick":
        kw.update(n_per_family=10, min_family_n=5, kmax=10, ks=(1, 3, 5, 8, 10), report_k=8, evoi_candidates=4, n_boot=1000, n_perm=2000,
                  refold_per_family=4)
    if args.refold_per_family is not None:
        kw["refold_per_family"] = args.refold_per_family
    if args.n_per_family is not None:
        kw["n_per_family"] = args.n_per_family
    if args.max_len is not None:
        kw["max_len"] = args.max_len
    if args.engine == "toy":
        kw.update(demo=True, n_per_family=8, min_family_n=5, kmax=6, ks=(1, 3, 6), report_k=4, n_boot=300, n_perm=300, n_samples=300,
                  refold_per_family=4, primary_params="toyA", committee_params=("toyA", "toyB", "toyC"))
    kw["seeds"] = tuple(int(x) for x in args.seeds.split(",")) if args.seeds else (args.seed,)
    return Config(**kw)


# ------------------------------------------------------------------------------------------------ data (cached)
def _save_records(path, records):
    pd.DataFrame({"rna_id": [r.rna_id for r in records], "family": [r.family for r in records], "seq": [r.seq for r in records],
                  "structure": [to_dotbracket(r.pairs, len(r.seq)) for r in records]}).to_csv(path, index=False)


def _load_records(path):
    t = pd.read_csv(path)
    return [RNARecord(r.rna_id, r.seq, parse_dotbracket(r.structure), r.family) for r in t.itertuples()]


def _raw_for(name: str, cfg: Config):
    if name.startswith("bpseq:"):
        kind = name.split(":", 1)[1]
        return load_bpseq_tar(BPSEQ_SOURCES[kind], kind)
    if name.startswith(("http://", "https://", "hf://")) or os.path.exists(name):
        return _normalise_columns(_read_url_table(name))
    return _normalise_columns(_stream_hf(name, cfg.split))


def prepare_data(cfg: Config, args, out: str):
    """Select (once) and cache the main and transfer RNAs; write validation, compatibility and leakage reports."""
    d = os.path.join(out, "data")
    os.makedirs(d, exist_ok=True)
    main_path, tr_path, tab_path = (os.path.join(d, n) for n in ("main_records.csv", "transfer_records.csv", "transfer_rnas.csv"))
    if os.path.exists(main_path) and (not args.transfer or os.path.exists(tr_path)):
        return (_load_records(main_path), _load_records(tr_path) if args.transfer else [],
                pd.read_csv(tab_path) if args.transfer else None)
    records = load_records(cfg)
    fams = analysed_families(records, cfg)
    dropped = sorted({r.family for r in records} - set(fams))
    if dropped:
        log.info("families with fewer than %d usable diverse RNAs are not analysed: %s", cfg.min_family_n, dropped)
    main = [r for r in records if r.family in fams]
    if not cfg.demo:
        filter_and_sample.report.to_csv(os.path.join(out, "validation_report.csv"), index=False)
        filter_and_sample.family_report.to_csv(os.path.join(out, "family_selection.csv"), index=False)
    tr, tr_table = [], None
    if args.transfer:
        main_raw, tr_raw = _raw_for(cfg.datasets[0], cfg), _raw_for(args.transfer, cfg)
        main_pool = filter_and_sample.pool
        compat = compatibility_report(main_raw, tr_raw, main_pool, clean_pool(tr_raw, cfg), cfg)
        compat.to_csv(os.path.join(out, "transfer_compatibility.csv"), index=False)
        if not compat.ok.all():
            raise SystemExit("dataset compatibility checks failed:\n" + compat[~compat.ok].to_string(index=False))
        tr, tr_table, overlap = build_transfer_set(main_pool, main, tr_raw, cfg, families=fams)
        overlap.to_csv(os.path.join(out, "transfer_overlap.csv"), index=False)
        overlap.attrs["family_report"].to_csv(os.path.join(out, "transfer_family_selection.csv"), index=False)
        overlap.attrs["cleaning_report"].to_csv(os.path.join(out, "transfer_validation_report.csv"), index=False)
        tr_table.to_csv(tab_path, index=False)
        _save_records(tr_path, tr)
        log.info("transfer set: %d RNAs (%d strict)", len(tr), int(tr_table.strict.sum()))
    _save_records(main_path, main)
    return main, tr, tr_table


# ------------------------------------------------------------------------------------------------ tasks
def plan_tasks(cfg: Config, main, tr, n_cal_per_family: int, n_cal_seeds: int):
    """Ordered (component, seed_index, seed, rna_index). Seed-major, so an interrupted run stays balanced."""
    cal, seen = [], {}
    for i, r in enumerate(main):
        seen[r.family] = seen.get(r.family, 0) + 1
        if seen[r.family] <= n_cal_per_family:
            cal.append(i)
    tasks = []
    for si, sd in enumerate(cfg.seeds):
        tasks += [("main", si, sd, i) for i in range(len(main))]
        tasks += [("transfer", si, sd, i) for i in range(len(tr))]
        if si < n_cal_seeds:
            tasks += [("calibrated", si, sd, i) for i in cal]
    return tasks


def shard_path(out, comp, sd, idx):
    return os.path.join(out, "shards", f"{comp}_{sd}_{idx:04d}.csv")


def run_task(task, cfg, main, tr, factory, committee, out, refold_ids):
    comp, si, sd, idx = task
    rec = (tr if comp == "transfer" else main)[idx]
    if comp == "main":
        conds = default_conditions(cfg) + diagnostic_conditions(cfg, exclude_main=True)
        truth = "reference"
    elif comp == "transfer":
        conds = [c for c in default_conditions(cfg, misspec=False) if c.prior == "uniform"]
        truth = "reference"
    else:
        conds, truth = diagnostic_conditions(cfg), "boltzmann"
    if si > 0 or rec.rna_id not in refold_ids[comp]:        # costly exact re-fold: first seed, balanced subset only
        conds = [c for c in conds if not (c.refold and not c.cheap_refold)]
    df = run_experiments([rec], dataclasses.replace(cfg, seed=sd, refold_per_family=10 ** 6), conds, factory, committee,
                         progress=False, dataset=comp, truth_mode=truth)
    p = shard_path(out, comp, sd, idx)
    df.to_csv(p + ".tmp", index=False)
    os.replace(p + ".tmp", p)


def compute(cfg, args, out):
    main, tr, tr_table = prepare_data(cfg, args, out)
    committee = cfg.committee_params
    if args.engine == "vienna":
        committee = tuple(p for p in cfg.committee_params if p in available_param_sets())
    factory = make_engine_factory(args.engine, cfg)
    os.makedirs(os.path.join(out, "shards"), exist_ok=True)
    refold_ids = {"main": refold_subset(main, cfg.refold_per_family), "transfer": set(), "calibrated": set()}
    tasks = plan_tasks(cfg, main, tr, args.calibrated_per_family, args.calibrated_seeds)
    comps = set(args.components.split(","))
    tasks = [t for t in tasks if t[0] in comps and not (t[0] == "transfer" and args.max_seed_index is not None and t[1] > args.max_seed_index)]
    todo = [t for t in tasks if not os.path.exists(shard_path(out, t[0], t[2], t[3]))]
    log.info("%d main + %d transfer RNAs; %d tasks, %d still to do", len(main), len(tr), len(tasks), len(todo))
    t0, done = time.time(), 0
    for t in todo:
        if args.time_budget and time.time() - t0 > args.time_budget:
            break
        run_task(t, cfg, main, tr, factory, committee, out, refold_ids)
        done += 1
    print(json.dumps({"finished_now": done, "remaining": len(todo) - done, "elapsed_s": round(time.time() - t0, 1)}))
    return len(todo) == done, main, tr, tr_table, committee


def analyse(cfg, args, out, main, tr, tr_table, committee):
    files = sorted(glob.glob(os.path.join(out, "shards", "*.csv")))
    df_all = pd.concat((pd.read_csv(f) for f in files), ignore_index=True)
    df_all.to_csv(os.path.join(out, "results.csv"), index=False)
    manifest = write_manifest(os.path.join(out, "run_manifest.json"), cfg, main,
                              {"engine": args.engine, "profile": args.profile, "committee": list(committee), "n_shards": len(files),
                               "transfer_dataset_sha256": dataset_fingerprint(tr) if tr else None, "n_transfer_rnas": len(tr)})
    cwd = os.getcwd()
    os.chdir(out)
    try:
        A.write_all_outputs(df_all, cfg, tr_table)
    finally:
        os.chdir(cwd)
    print(json.dumps({k: manifest[k] for k in ("n_rnas", "dataset_sha256")}))


def main_cli() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="results")
    ap.add_argument("--engine", choices=("vienna", "toy"), default="vienna")
    ap.add_argument("--profile", choices=("quick", "full"), default="full")
    ap.add_argument("--phase", choices=("compute", "analyze", "all"), default="all")
    ap.add_argument("--seed", type=int, default=42, help="seed for the data subsample")
    ap.add_argument("--seeds", default=None, help="comma-separated session seeds, e.g. 42,43,44,45,46")
    ap.add_argument("--transfer", default=None, help="independent dataset: bpseq:archiveii, a Hugging Face name or a URL")
    ap.add_argument("--datasets", default="bpseq:rnastralign", help="main dataset(s): bpseq:rnastralign (default), Hugging Face names or URLs")
    ap.add_argument("--refold-per-family", type=int, default=None)
    ap.add_argument("--n-per-family", type=int, default=None)
    ap.add_argument("--max-len", type=int, default=None)
    ap.add_argument("--calibrated-per-family", type=int, default=20)
    ap.add_argument("--calibrated-seeds", type=int, default=3)
    ap.add_argument("--components", default="main,transfer,calibrated", help="which components the compute phase may run")
    ap.add_argument("--max-seed-index", type=int, default=None, help="only run seeds with index <= this (0-based) for the 'transfer' component")
    ap.add_argument("--time-budget", type=float, default=0, help="stop starting new shards after this many seconds (0 = no limit)")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s", force=True)
    cfg = build_config(args)
    os.makedirs(args.out, exist_ok=True)
    complete, main, tr, tr_table, committee = True, None, None, None, None
    if args.phase in ("compute", "all"):
        complete, main, tr, tr_table, committee = compute(cfg, args, args.out)
    if args.phase == "analyze" or (args.phase == "all" and complete):
        if main is None:
            main, tr, tr_table = prepare_data(cfg, args, args.out)
            committee = (tuple(p for p in cfg.committee_params if p in available_param_sets()) if args.engine == "vienna"
                         else cfg.committee_params)
        analyse(cfg, args, args.out, main, tr, tr_table, committee)


if __name__ == "__main__":
    main_cli()
