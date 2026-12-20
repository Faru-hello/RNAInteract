"""Tests for the 2026-12 revision: BPSEQ loading, leakage control, balanced re-fold subset, robust statistics, probes."""
import random
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import numpy as np
import pandas as pd
import pytest

from rnainteract import data as D
from rnainteract import inference as I
from rnainteract.config import Config
from rnainteract.ensemble import eta_prior
from rnainteract.experiments import diagnostic_conditions, default_conditions, refold_subset, run_experiments
from rnainteract.engines import make_engine_factory
from rnainteract.queries import QueryContext, probe_entropy


def test_bpseq_roundtrip_and_pseudoknot_and_asymmetry():
    txt = "1 G 6\n2 G 5\n3 A 0\n4 A 0\n5 C 2\n6 C 1\n"
    seq, part = D.read_bpseq_text(txt)
    assert seq == "GGAACC" and D.bpseq_to_dotbracket(part) == "((..))"
    pk = [3, 4, 1, 2]                                   # pairs 1-3 and 2-4 cross
    assert D.parse_dotbracket(D.bpseq_to_dotbracket(pk)) is None
    assert D.bpseq_to_dotbracket([2, 0]) is None        # partner table not symmetric -> rejected
    assert D.read_bpseq_text("1 G 0\n3 A 0\n") is None  # non-consecutive indices


def test_max_jaccard_matches_bruteforce():
    rng = random.Random(0)
    mk = lambda n: "".join(rng.choice("ACGU") for _ in range(n))
    A, B = [mk(60) for _ in range(7)], [mk(60) for _ in range(9)]
    got = D.max_jaccard(A, B)
    want = [max(D.jaccard(D.kmer_set(a), D.kmer_set(b)) for b in B) for a in A]
    assert np.allclose(got, want, atol=1e-6)


def test_refold_subset_is_balanced_not_first_n():
    recs = [D.RNARecord(f"{f}{i}", "GGGAAACCC", frozenset(), f) for f in ("a", "b", "c") for i in range(10)]
    keep = refold_subset(recs, 3)
    assert len(keep) == 9 and {r.family for r in recs if r.rna_id in keep} == {"a", "b", "c"}


def _pool(n_per, seed=0):
    rng = random.Random(seed)
    rows = []
    for fam in ("F1", "F2"):
        for i in range(n_per):
            s = "".join(rng.choice("ACGU") for _ in range(40))
            rows.append({"id": f"{fam}|{i}", "sequence": s, "secondary_structure": "((((....))))" + "." * 28, "family": fam})
    return pd.DataFrame(rows)


def test_transfer_set_excludes_copies_and_prefers_strict():
    cfg = Config(n_per_family=5, min_family_n=3, jaccard_max=0.5, transfer_overlap_jaccard=0.5, strict_validation=False, min_loop=3)
    main_raw = _pool(30, 1)
    pool = D.clean_pool(main_raw, cfg)
    sel, _ = D.diverse_sample(pool, cfg)
    tr_raw = pd.concat([_pool(30, 2), main_raw.iloc[:3].assign(id=["x1", "x2", "x3"])], ignore_index=True)   # 3 exact copies of main RNAs
    tr_raw["id"] = ["t%d" % i for i in range(len(tr_raw))]
    recs, tab, ov = D.build_transfer_set(pool, sel, tr_raw, cfg)
    sel_seqs = {r.seq for r in sel}
    assert not any(r.seq in sel_seqs for r in recs)                                   # no copy of a selected main RNA
    assert ov.set_index("step")["count"]["exact copies of the selected main set removed"] >= 0
    assert tab.strict.dtype == bool and len(tab) == len(recs)
    # strict-first: if any strict candidate was available in a family, the picks start with strict ones
    for fam, g in tab.groupby("family"):
        flags = list(g.set_index("id").loc[[r.rna_id for r in recs if r.family == fam], "strict"])
        assert flags == sorted(flags, reverse=True)


def test_paired_stats_detects_effect_and_not_null():
    rng = np.random.default_rng(3)
    idx = [f"r{i}" for i in range(90)]
    fam = pd.Series(np.repeat(["a", "b", "c"], 30), index=idx)
    cfg = Config(n_boot=2000, n_perm=2000)
    eff = I.paired_stats(pd.Series(rng.normal(0.05, 0.05, 90), index=idx), fam, cfg)
    null = I.paired_stats(pd.Series(rng.normal(0.0, 0.05, 90), index=idx), fam, cfg)
    assert eff["ci_lo"] > 0 and eff["p_signflip"] < 0.01
    assert null["ci_lo"] < 0 < null["ci_hi"] and null["p_signflip"] > 0.01
    assert eff["ci_lo"] < eff["mean_diff"] < eff["ci_hi"]
    z = I.paired_stats(pd.Series(np.zeros(90), index=idx), fam, cfg)               # degenerate input must not crash
    assert z["mean_diff"] == 0 and z["p_signflip"] == 1.0


def test_verdict_equivalence_rule():
    cfg = Config(equiv_margin=0.01)
    row = {"mean_diff": 0.002, "ci90_lo": -0.003, "ci90_hi": 0.007}
    assert I.verdict(row, cfg, 0.5).startswith("equivalent")
    row = {"mean_diff": 0.03, "ci90_lo": 0.02, "ci90_hi": 0.04}
    assert I.verdict(row, cfg, 0.001) == "A better" and I.verdict(row, cfg, 0.5) == "inconclusive"


def test_loguniform_prior_is_more_optimistic_than_uniform():
    cfg = Config()
    assert I.prior_mean("loguniform_fine", cfg.eta_grid_fine) < I.prior_mean("uniform_fine", cfg.eta_grid_fine) < I.prior_mean("uniform", cfg.eta_grid)
    assert abs(eta_prior("loguniform_fine", cfg.eta_grid_fine).sum() - 1) < 1e-12


def test_diagnostic_conditions_do_not_duplicate_main_grid():
    cfg = Config()
    main = {c.label for c in default_conditions(cfg)}
    new = diagnostic_conditions(cfg, exclude_main=True)
    assert not ({c.label for c in new} & main) and len(new) > 0
    assert len({c.label for c in diagnostic_conditions(cfg)}) == len(diagnostic_conditions(cfg))


def test_probe_picks_most_confident_pair_then_entropy():
    class P:  # minimal posterior stand-in
        probs = {(0, 9): 0.5, (1, 8): 0.97, (2, 7): 0.2}
    ctx = QueryContext(P(), [], set(), random.Random(0), frozenset(), what_if=None, p_verdict=None)
    ctx.k, ctx.probe_m = 0, 2
    assert probe_entropy(ctx) == (1, 8)
    ctx.k = 2
    assert probe_entropy(ctx) == (0, 9)                 # after the probes: the pair closest to 0.5


def test_sessions_record_p_asked_and_expert_errors_toy():
    cfg = Config(demo=True, n_per_family=2, min_family_n=1, kmax=4, ks=(1, 4), report_k=4, n_boot=50, n_perm=50, n_samples=100,
                 primary_params="toyA", committee_params=("toyA", "toyB"), seed=1)
    recs = D.load_records(cfg)[:2]
    conds = [c for c in default_conditions(cfg) if c.strategy == "entropy" and c.mode == "ens_learn"]
    df = run_experiments(recs, cfg, conds, make_engine_factory("toy", cfg), cfg.committee_params, progress=False, dataset="t")
    d = df[(df.k >= 1) & df.p_asked.notna()]            # steps without a review (no candidate pair left) carry NaN by design
    assert len(d) > 0 and d.p_asked.between(0, 1).all() and d.wrong.notna().all() and set(d.wrong.unique()) <= {0.0, 1.0}
    assert (df[df.k == 0].p_asked.isna()).all()
    assert d[d.eta == 0.0].wrong.sum() == 0             # a perfectly reliable simulated expert is never wrong
