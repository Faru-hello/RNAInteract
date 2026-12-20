#!/usr/bin/env python3
"""Verify that the ViennaRNA build behaves as the Bayesian-update theory assumes. RUN THIS FIRST in Colab.

For a single queried pair with prior marginal p, adding the soft-constraint pseudo-energy must change its marginal to
    p' = p*BF / (p*BF + 1 - p)   (verdict correct)     or     p' = p / (p + (1-p)*BF)   (verdict wrong),
BF = (1-eta)/eta. If this fails the energy units or API semantics differ and no result should be reported.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from rnainteract.engines import ViennaEngine, available_param_sets
from rnainteract.evidence import Evidence

SEQ = "GGGCGUGUGGCGUAGUCGGUAGCGCGCUCCCUUAGCAUGGGAGAGGUCUCCGGUUCGAUUCCGGACUCGUCCACCA"   # tRNA-like, 76 nt
ok_all = True


def check(name, cond, detail=""):
    global ok_all
    ok_all &= bool(cond)
    print(("PASS " if cond else "FAIL ") + name + (f"  [{detail}]" if detail else ""))


eng = ViennaEngine(SEQ, "turner2004")
prior = eng.posterior([], "bayes", 0.1)
check("prior has marginals", len(prior.probs) > 10, f"{len(prior.probs)} pairs")
check("MEA structure is nested", all(not (a < c < b < d) for (a, b) in prior.structure for (c, d) in prior.structure))
cands = [(p, v) for p, v in prior.probs.items() if 0.2 <= v <= 0.8]
check("has an uncertain pair to test", bool(cands))
for eta in (0.05, 0.2, 0.3):
    bf = (1 - eta) / eta
    pair, p = cands[0]
    for verdict in (True, False):
        post = eng.posterior([Evidence(pair, verdict)], "bayes", eta).probs.get(pair, 0.0)
        want = p * bf / (p * bf + 1 - p) if verdict else p / (p + (1 - p) * bf)
        check(f"soft update eta={eta} verdict={verdict}", abs(post - want) < 0.03, f"got {post:.3f}, want {want:.3f}")
hard_lock = eng.posterior([Evidence(cands[0][0], True)], "hard", 0.0).probs.get(cands[0][0], 0.0)
hard_forb = eng.posterior([Evidence(cands[0][0], False)], "hard", 0.0).probs.get(cands[0][0], 0.0)
check("hard lock gives p~1", hard_lock > 0.99, f"{hard_lock:.3f}")
check("hard forbid gives p~0", hard_forb < 0.01, f"{hard_forb:.3f}")
# --- sampling path used by the reweighted-sample beliefs
import random
from rnainteract.ensemble import EnsembleBelief, SampleBank
structs = eng.sample_structures(2000, (), 0.1, random.Random(0))
check("pbacktrack returns the requested number of samples", len(structs) == 2000)
emp = EnsembleBelief(SampleBank(eng.n, structs), (0.1,), pmin=0.0).posterior().probs
err = max(abs(emp.get(k, 0.0) - v) for k, v in prior.probs.items())
check("sampled marginals match the partition-function marginals", err < 0.06, f"max abs error {err:.3f}")
bel = EnsembleBelief(SampleBank(eng.n, structs), (0.1,), pmin=0.0)
pair, p = cands[0]
bel.observe(pair, True)
want = p * 9.0 / (p * 9.0 + 1 - p)
check("reweighted-sample update matches the soft-constraint re-fold", abs(bel.posterior().probs.get(pair, 0.0) - want) < 0.06,
      f"got {bel.posterior().probs.get(pair, 0.0):.3f}, want {want:.3f}")
sets = available_param_sets()
print("available parameter sets:", sets)
check("committee has >= 2 parameter sets", len(sets) >= 2)
if len(sets) >= 2:
    a = ViennaEngine(SEQ, sets[0]).posterior([], "bayes", 0.1).probs
    b = ViennaEngine(SEQ, sets[1]).posterior([], "bayes", 0.1).probs
    diff = sum(abs(a.get(k, 0) - b.get(k, 0)) for k in set(a) | set(b))
    check("parameter sets give different ensembles", diff > 1e-3, f"L1 difference {diff:.3f}")
print("\nALL CHECKS PASSED" if ok_all else "\nSOME CHECKS FAILED - do not report results")
sys.exit(0 if ok_all else 1)
