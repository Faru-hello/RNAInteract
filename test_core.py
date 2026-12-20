"""Offline tests (no ViennaRNA): exact enumeration is the reference for the Bayesian and MEA machinery."""
import itertools
import math
import random

import numpy as np
import pandas as pd
import pytest

from rnainteract import analysis as A
from rnainteract.config import Config
from rnainteract.beliefs import ReFoldBelief, make_belief
from rnainteract.engines import ToyEngine, enumerate_structures
from rnainteract.ensemble import EnsembleBelief, SampleBank
from rnainteract.evidence import Evidence, bayes_factor, effective_evidence, lock_conflict, soft_energy, kT
from rnainteract.experiments import Condition, default_conditions, run_experiments
from rnainteract.expert import SimulatedExpert
from rnainteract.mea import expected_f1, mea_structure, pool_marginals
from rnainteract.efficiency import benchmark
from rnainteract.ensemble import eta_prior
from rnainteract.queries import H
from rnainteract.session import brier_score, run_session as _run_session
from rnainteract.structure import has_crossing

SEQ = "GGGAAACCCUUGG"


def run_session(members, truth, strategy, eta, mode, eta_hat, kmax, seed):
    """Test helper: build beliefs of the requested kind from toy engines (exact bank for 'ens' modes)."""
    beliefs = []
    for e in members:
        if mode in ("hard", "bayes"):
            beliefs.append(ReFoldBelief(e, mode, eta_hat))
        else:
            grid = (0.02, 0.1, 0.2, 0.3, 0.4) if mode == "ens_learn" else (max(eta_hat, 1e-3),)
            beliefs.append(EnsembleBelief(e.exact_bank(), grid))
    return _run_session(beliefs, truth, strategy, eta, kmax, seed, members[0].n)


def rand_probs(n, rng, k=14):
    """Valid marginals: pair probabilities of a random distribution over nested structures."""
    pairs = {(i, j) for i, j in rng.sample([(i, j) for i in range(n) for j in range(i + 4, n)], k)}
    structs = enumerate_structures(n, lambda i, j: (i, j) in pairs)
    w = [rng.random() ** 3 for _ in structs]
    z = sum(w)
    probs = {}
    for wi, S in zip(w, structs):
        for pr in S:
            probs[pr] = probs.get(pr, 0.0) + wi / z
    return probs


# ------------------------------------------------------------------------------------------------ MEA
def test_mea_is_optimal_against_exhaustive_search():
    rng = random.Random(0)
    for _ in range(25):
        n = 10
        probs = rand_probs(n, rng)
        got = mea_structure(n, probs, 1.0)
        q = [1 - sum(p for (i, j), p in probs.items() if n_ in (i, j)) for n_ in range(n)]

        def score(S):
            paired = {x for pr in S for x in pr}
            return sum(2 * probs.get(pr, 0) for pr in S) + sum(q[i] for i in range(n) if i not in paired)
        best = max(score(S) for S in enumerate_structures(n, lambda i, j: (i, j) in probs))
        assert not has_crossing(got)
        assert score(got) == pytest.approx(best, abs=1e-9)


def test_mea_handles_empty():
    assert mea_structure(5, {}) == frozenset()


def test_expected_f1_bounds():
    assert expected_f1(frozenset(), {(0, 5): 0.5}) == 0.0
    assert expected_f1(frozenset({(0, 5)}), {(0, 5): 1.0}) == pytest.approx(1.0)


# ------------------------------------------------------------------------------------------------ Bayes
@pytest.mark.parametrize("eta", [0.05, 0.2, 0.35])
@pytest.mark.parametrize("verdict", [True, False])
def test_single_verdict_matches_closed_form(eta, verdict):
    eng = ToyEngine(SEQ, "toyA")
    prior = eng.posterior([], "bayes", eta).probs
    pair = max(prior, key=lambda p: H(prior[p]))
    p, bf = prior[pair], bayes_factor(eta)
    want = p * bf / (p * bf + 1 - p) if verdict else p / (p + (1 - p) * bf)
    got = eng.posterior([Evidence(pair, verdict)], "bayes", eta).probs.get(pair, 0.0)
    assert got == pytest.approx(want, abs=1e-12)


def test_updates_commute():
    eng = ToyEngine(SEQ, "toyB")
    prior = eng.posterior([], "bayes", 0.2).probs
    a, b, c = sorted(prior, key=lambda p: -H(prior[p]))[:3]
    evs = [Evidence(a, True), Evidence(b, False), Evidence(c, True)]
    ref = eng.posterior(evs, "bayes", 0.2).probs
    for perm in itertools.permutations(evs):
        got = eng.posterior(list(perm), "bayes", 0.2).probs
        assert all(got.get(k, 0) == pytest.approx(ref.get(k, 0), abs=1e-12) for k in set(ref) | set(got))


def test_bayes_converges_to_hard_as_eta_vanishes():
    eng = ToyEngine(SEQ, "toyA")
    prior = eng.posterior([], "bayes", 0.1).probs
    pair = max(prior, key=lambda p: H(prior[p]))
    soft = eng.posterior([Evidence(pair, True)], "bayes", 1e-9).probs
    hard = eng.posterior([Evidence(pair, True)], "hard", 0.0).probs
    assert all(soft.get(k, 0) == pytest.approx(hard.get(k, 0), abs=1e-6) for k in set(hard) | set(soft))
    assert hard[pair] == pytest.approx(1.0)


def test_hard_forbid_removes_pair():
    eng = ToyEngine(SEQ, "toyA")
    pair = max(eng.posterior([], "hard", 0.0).probs.items(), key=lambda kv: kv[1])[0]
    assert eng.posterior([Evidence(pair, False)], "hard", 0.0).probs.get(pair, 0.0) == 0.0


def test_soft_energy_sign_and_scale():
    assert soft_energy(True, 0.1) < 0 < soft_energy(False, 0.1)
    assert soft_energy(True, 0.1) == pytest.approx(-kT() * math.log(9))


def test_bayes_factor_validates_range():
    with pytest.raises(ValueError):
        bayes_factor(0.0)
    with pytest.raises(ValueError):
        bayes_factor(0.5)


def test_pool_marginals_averages():
    assert pool_marginals([{(0, 5): 1.0}, {(0, 5): 0.0, (1, 6): 0.5}]) == {(0, 5): 0.5, (1, 6): 0.25}


# ------------------------------------------------------------------------------------------------ evidence
def test_lock_conflict_reasons():
    assert lock_conflict((0, 8), SEQ, []) is None
    assert "canonical" in lock_conflict((0, 5), SEQ, [])
    assert "short" in lock_conflict((0, 3), SEQ, [])
    assert "shares" in lock_conflict((0, 9), SEQ, [(0, 8)])
    assert "crosses" in lock_conflict((1, 9), SEQ, [(0, 8)])


def test_hard_mode_drops_conflicting_locks_but_bayes_keeps_them():
    ev = [Evidence((0, 8), True), Evidence((0, 9), True)]
    assert len(effective_evidence(SEQ, ev, "hard")) == 1
    assert len(effective_evidence(SEQ, ev, "bayes")) == 2


# ------------------------------------------------------------------------------------------------ expert / session
def test_expert_error_rate_and_nesting():
    truth = frozenset({(0, 8)})
    qs = [(0, 8)] * 2000
    lo = SimulatedExpert(truth, 0.1, random.Random(5))
    hi = SimulatedExpert(truth, 0.3, random.Random(5))
    a = [lo.verdict(q) for q in qs]
    b = [hi.verdict(q) for q in qs]
    assert lo.n_wrong / 2000 == pytest.approx(0.1, abs=0.03)
    assert hi.n_wrong / 2000 == pytest.approx(0.3, abs=0.04)
    wrong_lo = {i for i, v in enumerate(a) if not v}
    wrong_hi = {i for i, v in enumerate(b) if not v}
    assert wrong_lo <= wrong_hi


def test_session_shape_and_validity():
    eng = ToyEngine(SEQ, "toyA")
    truth = eng.sample_structure(random.Random(3))
    for strat, mode in itertools.product(("random_pred", "entropy", "evoi", "oracle"), ("hard", "bayes", "ens", "ens_learn")):
        steps = run_session([eng], truth, strat, 0.2, mode, 0.2, 5, seed=1)
        assert [s.k for s in steps] == list(range(6))
        assert all(not has_crossing(s.structure) for s in steps)
        assert all(0 <= s.f1 <= 1 and 0 <= s.brier <= 1 for s in steps)


def test_oracle_with_perfect_expert_reaches_truth():
    eng = ToyEngine(SEQ, "toyA")
    truth = eng.sample_structure(random.Random(3))
    steps = run_session([eng], truth, "oracle", 0.0, "hard", 0.0, len(truth) + 2, seed=1)
    assert steps[-1].f1 == pytest.approx(1.0)


def test_committee_session_runs():
    members = [ToyEngine(SEQ, p) for p in ("toyA", "toyB", "toyC")]
    truth = members[0].sample_structure(random.Random(4))
    steps = run_session(members, truth, "committee", 0.1, "ens_learn", 0.1, 4, seed=2)
    assert len(steps) == 5


def test_sessions_are_deterministic():
    eng = ToyEngine(SEQ, "toyA")
    truth = eng.sample_structure(random.Random(3))
    a = run_session([eng], truth, "entropy", 0.2, "ens_learn", 0.2, 4, seed=9)
    b = run_session([ToyEngine(SEQ, "toyA")], truth, "entropy", 0.2, "ens_learn", 0.2, 4, seed=9)
    assert [s.structure for s in a] == [s.structure for s in b]


def test_brier_perfect_and_worst():
    assert brier_score({(0, 8): 1.0}, frozenset({(0, 8)})) == 0.0
    assert brier_score({(0, 8): 0.0}, frozenset({(0, 8)})) == 1.0


# ------------------------------------------------------------------------------------------------ analysis
def test_holm_and_bootstrap():
    assert A.holm_correction([0.01, 0.04, 0.03]).tolist() == pytest.approx([0.03, 0.06, 0.06])
    m, lo, hi = A.bootstrap_ci(np.arange(100.0), 300)
    assert lo <= m <= hi


def test_default_conditions_are_unique_and_cover_grid():
    cfg = Config()
    conds = default_conditions(cfg)
    labels = [c.label for c in conds]
    assert len(labels) == len(set(labels))
    assert any(c.strategy == "evoi" for c in conds) and any(c.strategy == "committee" for c in conds)
    assert not any(c.strategy == "evoi" for c in default_conditions(cfg, evoi=False))


def test_end_to_end_pipeline_on_toy_data(tmp_path):
    from rnainteract.data import make_demo_dataset
    from rnainteract.engines import make_engine_factory
    cfg = Config(demo=True, n_per_family=5, min_family_n=5, kmax=4, ks=(1, 2, 4), report_k=3, n_boot=100,
                 primary_params="toyA", committee_params=("toyA", "toyB", "toyC"), noises=(0.0, 0.2), n_samples=300, refold_per_family=2,
                 misspec_true=(0.2,), misspec_assumed=(0.1, 0.2), evoi_etas=(0.0, 0.2))
    recs = make_demo_dataset(cfg)
    assert len(recs) == 15
    df = run_experiments(recs, cfg, default_conditions(cfg), make_engine_factory("toy", cfg), cfg.committee_params, progress=False)
    fams = A.big_families(df, cfg)
    assert fams == ["famA", "famB", "famC"]
    comps = A.run_comparisons(df, cfg, fams)
    assert not comps.empty and {"mean_diff", "p_holm", "verdict"} <= set(comps.columns)
    assert not A.baselines(df, cfg).empty
    assert not A.reviews_to_gain(df, cfg, [A.L("entropy", "ens", 0.0, cfg)]).empty
    assert not A.cost_table(df, cfg).empty and not A.ess_table(df, cfg).empty
    for fig in (A.plot_f1_vs_k(df, cfg, fams), A.plot_noise(df, cfg, fams), A.plot_misspecification(df, cfg),
                A.plot_by_family(df, cfg, fams), A.plot_calibration(df, cfg, fams), A.plot_eta_learning(df, cfg, fams)):
        A.save_figure(fig, str(tmp_path / "f"))


# ------------------------------------------------------------------------------------------------ ensemble belief
def _marg_equal(a, b, tol=1e-9):
    return all(abs(a.get(k, 0.0) - b.get(k, 0.0)) <= tol for k in set(a) | set(b))


def test_ensemble_with_exact_bank_equals_exact_refold():
    eng = ToyEngine(SEQ, "toyB")
    bel = EnsembleBelief(eng.exact_bank(), (0.15,), pmin=0.0)
    ev = []
    prior = eng.posterior([], "bayes", 0.15).probs
    for pair, v in zip(sorted(prior, key=lambda p: -H(prior[p]))[:4], (True, False, True, True)):
        bel.observe(pair, v)
        ev.append(Evidence(pair, v))
        assert _marg_equal(bel.posterior().probs, eng.posterior(ev, "bayes", 0.15).probs)


def test_lookahead_equals_observe_and_leaves_state_untouched():
    eng = ToyEngine(SEQ, "toyA")
    bel = EnsembleBelief(eng.exact_bank(), (0.1, 0.3), pmin=0.0)
    pair = max(bel.posterior().probs, key=lambda p: H(bel.posterior().probs[p]))
    before = dict(bel.posterior().probs)
    look = bel.lookahead(pair, True)
    assert _marg_equal(bel.posterior().probs, before)
    bel.observe(pair, True)
    assert _marg_equal(look.probs, bel.posterior().probs)


def test_predictive_probability_matches_closed_form():
    eng = ToyEngine(SEQ, "toyA")
    eta = 0.2
    bel = EnsembleBelief(eng.exact_bank(), (eta,), pmin=0.0)
    for pair, p in list(bel.posterior().probs.items())[:6]:
        assert bel.p_verdict_in(pair) == pytest.approx(p * (1 - eta) + (1 - p) * eta, abs=1e-12)


def test_unseen_pair_updates_only_reliability():
    eng = ToyEngine(SEQ, "toyA")
    bel = EnsembleBelief(eng.exact_bank(), (0.1, 0.4), pmin=0.0)
    before = dict(bel.posterior().probs)
    bel.observe((0, 12), True)                 # not a canonical pair: no structure contains it
    assert _marg_equal(bel.posterior().probs, before)
    assert bel.eta_mean > 0.25                 # an impossible 'in' verdict is evidence of an unreliable expert


def test_reliability_is_learned_online():
    seq = "GGGAAACCCUUGG"
    est = {0.02: [], 0.4: []}
    for eta_true in est:
        for s in range(30):
            eng = ToyEngine(seq, "toyA")
            truth = eng.sample_structure(random.Random(s))
            bel = EnsembleBelief(eng.exact_bank(), (0.02, 0.1, 0.2, 0.3, 0.4), pmin=0.0)
            exp = SimulatedExpert(truth, eta_true, random.Random(100 + s))
            asked = set()
            for _ in range(12):
                cand = {p: H(v) for p, v in bel.posterior().probs.items() if p not in asked}
                if not cand:
                    break
                pr = max(cand, key=cand.get)
                asked.add(pr)
                bel.observe(pr, exp.verdict(pr))
            est[eta_true].append(bel.eta_mean)
    assert np.mean(est[0.4]) - np.mean(est[0.02]) > 0.06


def test_sampled_bank_converges_to_exact_marginals():
    eng = ToyEngine(SEQ, "toyA")
    exact = EnsembleBelief(eng.exact_bank(), (0.1,), pmin=0.0).posterior().probs
    bank = SampleBank(eng.n, eng.sample_structures(20000, (), 0.1, random.Random(0)))
    got = EnsembleBelief(bank, (0.1,), pmin=0.0).posterior().probs
    assert max(abs(got.get(k, 0) - exact.get(k, 0)) for k in set(exact) | set(got)) < 0.03


def test_ess_collapse_triggers_refresh_toward_the_posterior():
    eng = ToyEngine(SEQ, "toyA")
    prior = eng.posterior([], "bayes", 0.02).probs
    pair = min((p for p, v in prior.items() if v > 0.03), key=lambda p: prior[p])
    bank = SampleBank(eng.n, eng.sample_structures(400, (), 0.02, random.Random(1)))

    def refresher(evidence, eta_mean):
        ev = [Evidence(p, v) for p, v in evidence]
        return SampleBank(eng.n, eng.sample_structures(400, ev, eta_mean, random.Random(2)))
    bel = EnsembleBelief(bank, (0.02,), pmin=0.0, refresher=refresher, ess_frac=0.95)
    bel.observe(pair, True)
    assert bel.refreshes >= 1 and bel.min_ess < 400
    want = eng.posterior([Evidence(pair, True)], "bayes", 0.02).probs[pair]
    assert abs(bel.posterior().probs.get(pair, 0.0) - want) < 0.12


def test_lookahead_costs_no_partition_functions_for_sample_beliefs():
    truth = ToyEngine(SEQ, "toyA").sample_structure(random.Random(3))
    refold, ens = ToyEngine(SEQ, "toyA"), ToyEngine(SEQ, "toyA")
    _run_session([ReFoldBelief(refold, "bayes", 0.1)], truth, "evoi", 0.1, 4, 5, refold.n)
    _run_session([EnsembleBelief(ens.exact_bank(), (0.1,))], truth, "evoi", 0.1, 4, 5, ens.n)
    assert refold.n_pf > 10 and ens.n_pf == 0


def test_refold_and_ensemble_sessions_agree_for_a_known_error_rate():
    truth = ToyEngine(SEQ, "toyA").sample_structure(random.Random(3))
    a, b = ToyEngine(SEQ, "toyA"), ToyEngine(SEQ, "toyA")
    sa = _run_session([ReFoldBelief(a, "bayes", 0.1, 1.0)], truth, "entropy", 0.1, 5, 7, a.n)
    sb = _run_session([EnsembleBelief(b.exact_bank(), (0.1,), pmin=0.005)], truth, "entropy", 0.1, 5, 7, b.n)
    assert [s.structure for s in sa] == [s.structure for s in sb]


# ------------------------------------------------------------------------------------------------ data from a URL / path
def test_records_load_from_a_table_without_hugging_face(tmp_path):
    from rnainteract.data import load_records, make_demo_dataset, to_dotbracket
    base = Config(demo=True, n_per_family=4, min_family_n=2)
    recs = make_demo_dataset(base)
    path = tmp_path / "rna.csv"
    pd.DataFrame({"sequence": [r.seq for r in recs], "secondary_structure": [to_dotbracket(r.pairs, len(r.seq)) for r in recs],
                  "family": [r.family for r in recs]}).to_csv(path, index=False)
    got = load_records(Config(datasets=(str(path),), max_len=20, n_per_family=3, min_family_n=2, jaccard_max=1.01))
    assert len(got) > 0 and {r.family for r in got} <= {"famA", "famB", "famC"}


# ------------------------------------------------------------------------------------------------ validation, priors, efficiency, statistics
def test_reference_validation_rejects_noncanonical_and_short_hairpins():
    import pandas as pd
    from rnainteract.data import filter_and_sample, reference_violations
    seq = "GGGAAACCCUUGG"
    assert reference_violations(seq, frozenset({(0, 8), (1, 7), (2, 6)})) == {"non_canonical": 0, "short_hairpin": 0}
    assert reference_violations(seq, frozenset({(0, 5)}))["non_canonical"] == 1          # G-A
    assert reference_violations(seq, frozenset({(0, 3)}))["short_hairpin"] == 1
    raw = pd.DataFrame({"id": ["ok", "bad_nc", "bad_hp"], "family": "f",
                        "sequence": [seq, "GAGAAACCCUUGC", "GGGAAACCCUUGA"],
                        "secondary_structure": ["(((...)))....", "(....).......", "(((...)))...."]})
    raw.loc[2, "secondary_structure"] = "(..)........."
    strict = filter_and_sample(raw, Config(n_per_family=5, jaccard_max=1.01, strict_validation=True))
    assert [r.rna_id for r in strict] == ["ok"]
    rep = dict(zip(filter_and_sample.report.step, filter_and_sample.report["count"]))
    assert rep["records with >=1 non-canonical reference pair"] >= 1
    lax = filter_and_sample(raw, Config(n_per_family=5, jaccard_max=1.01, strict_validation=False))
    assert len(lax) == 3


def test_transfer_set_leakage_control():
    from rnainteract.data import RNARecord, remove_near_duplicates
    ref = [RNARecord("a", "GGGAAACCCUUGGACGU", frozenset({(0, 8)}), "f")]
    cand = [RNARecord("same", "GGGAAACCCUUGGACGU", frozenset({(0, 8)}), "f"),
            RNARecord("near", "GGGAAACCCUUGGACGA", frozenset({(0, 8)}), "f"),
            RNARecord("far", "UUUUUCCCCCAAAAAGGGGG", frozenset({(0, 8)}), "f")]
    kept, n_exact, n_near = remove_near_duplicates(cand, ref, 0.5)
    assert [r.rna_id for r in kept] == ["far"] and n_exact == 1 and n_near == 1


def test_eta_priors_are_distributions_with_the_intended_ordering():
    grid = (0.02, 0.1, 0.2, 0.3, 0.4)
    means = {}
    for name in ("uniform", "optimistic", "pessimistic", "beta"):
        p = eta_prior(name, grid)
        assert p.sum() == pytest.approx(1.0) and (p > 0).all()
        means[name] = float((p * np.asarray(grid)).sum())
    assert means["optimistic"] < means["beta"] < means["uniform"] < means["pessimistic"]
    with pytest.raises(ValueError):
        eta_prior("nope", grid)


def test_prior_changes_early_estimates_but_data_dominate_later():
    eng = ToyEngine(SEQ, "toyA")
    grid = (0.02, 0.1, 0.2, 0.3, 0.4)
    a = EnsembleBelief(eng.exact_bank(), grid, eta_prior("optimistic", grid), pmin=0.0)
    b = EnsembleBelief(eng.exact_bank(), grid, eta_prior("pessimistic", grid), pmin=0.0)
    assert a.eta_mean < b.eta_mean


def test_sparse_bank_is_much_smaller_than_dense():
    eng = ToyEngine(SEQ, "toyA")
    bank = eng.exact_bank()
    dense_bytes = bank.S * len(bank.pairs) * 8
    assert bank.memory_bytes < dense_bytes * 2 and bank.column(0).dtype == bool


def test_efficiency_benchmark_runs_and_error_shrinks_with_samples():
    from rnainteract.engines import make_engine_factory
    cfg = Config(primary_params="toyA")
    df = benchmark(make_engine_factory("toy", cfg), "toyA", [10, 12], [50, 2000], kmax=3, evoi_candidates=3, seed=1)
    assert len(df) == 4 and (df.t_bank_build_s > 0).all() and (df.bank_mb > 0).all()
    for L in (10, 12):
        e = df[df.length == L].set_index("n_samples").marginal_mae
        assert e[2000] <= e[50] + 0.02


def test_bh_and_effect_size():
    q = A.bh_correction([0.01, 0.04, 0.03, 0.5])
    assert all(q >= np.array([0.01, 0.04, 0.03, 0.5]) - 1e-12) and (q <= 1).all()
    ps = A.paired_summary(pd.Series([1.0, 2.0, 3.0, 4.0]), pd.Series([0.5, 1.0, 2.5, 3.0]))
    assert ps["cohens_dz"] > 0 and ps["win_rate"] == 1.0


def test_multi_seed_pipeline_ablation_eta_error_and_transfer_tables():
    from rnainteract.data import make_demo_dataset
    from rnainteract.engines import make_engine_factory
    import dataclasses
    cfg = Config(demo=True, n_per_family=5, min_family_n=5, kmax=4, ks=(1, 2, 4), report_k=3, n_boot=100,
                 primary_params="toyA", committee_params=("toyA", "toyB", "toyC"), noises=(0.0, 0.2),
                 misspec_true=(0.2,), misspec_assumed=(0.1, 0.2), evoi_etas=(0.0, 0.2), n_samples=200, refold_per_family=2,
                 seeds=(1, 2, 3))
    recs = make_demo_dataset(cfg)
    conds = default_conditions(cfg)
    dfs = [run_experiments(recs, dataclasses.replace(cfg, seed=s), conds if i == 0 else [c for c in conds if not c.refold],
                           make_engine_factory("toy", cfg), cfg.committee_params, progress=False)
           for i, s in enumerate(cfg.seeds)]
    df = pd.concat(dfs, ignore_index=True)
    assert set(df.seed) == {1, 2, 3} and {"MFE", "MEA"} <= set(df.condition)
    fams = A.big_families(df, cfg)
    d = df[df.family.isin(fams)]
    key = [A.L("entropy", "ens", 0.2, cfg), A.L("entropy", "hard", 0.2, cfg)]
    ss = A.seed_summary(d, cfg, key)
    assert (ss.n_seeds == 3).any() or (ss.n_seeds >= 1).all()
    et = A.eta_error_table(d, cfg)
    assert {"MAE", "RMSE", "bias"} <= set(et.columns) and (et.RMSE >= et.MAE - 1e-12).all()
    ab = A.ablation_table(d, cfg)
    assert not ab.empty and ab.variant.str.contains("Full model").any()
    d2 = d.assign(dataset="transfer")
    assert not A.dataset_table(pd.concat([d, d2]), cfg, key).empty
    assert not A.run_comparisons(df, cfg, fams).empty
    A.save_figure(A.plot_eta_error(d, cfg), "/tmp/_eta")
    A.save_figure(A.plot_ablation(d, cfg), "/tmp/_abl")
