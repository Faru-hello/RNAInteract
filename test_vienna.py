"""Run only where ViennaRNA is installed (e.g. Colab); mirrors scripts/selfcheck_vienna.py as pytest."""
import pytest

RNA = pytest.importorskip("RNA")

from rnainteract.engines import ViennaEngine
from rnainteract.evidence import Evidence

SEQ = "GGGCGUGUGGCGUAGUCGGUAGCGCGCUCCCUUAGCAUGGGAGAGGUCUCCGGUUCGAUUCCGGACUCGUCCACCA"


@pytest.mark.parametrize("verdict", [True, False])
def test_soft_constraint_matches_bayes_closed_form(verdict):
    eng = ViennaEngine(SEQ)
    prior = eng.posterior([], "bayes", 0.2).probs
    pair, p = next((k, v) for k, v in prior.items() if 0.2 <= v <= 0.8)
    bf = 0.8 / 0.2
    want = p * bf / (p * bf + 1 - p) if verdict else p / (p + (1 - p) * bf)
    got = eng.posterior([Evidence(pair, verdict)], "bayes", 0.2).probs.get(pair, 0.0)
    assert got == pytest.approx(want, abs=0.03)


def test_hard_constraints_enforce_and_forbid():
    eng = ViennaEngine(SEQ)
    prior = eng.posterior([], "hard", 0.0).probs
    pair = next(k for k, v in prior.items() if 0.2 <= v <= 0.8)
    assert eng.posterior([Evidence(pair, True)], "hard", 0.0).probs[pair] > 0.99
    assert eng.posterior([Evidence(pair, False)], "hard", 0.0).probs.get(pair, 0.0) < 0.01
