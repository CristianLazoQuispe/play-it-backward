"""The losses: the numpy reference is the oracle, the torch loss reproduces it, and the two terms
M26 ships pass the requirements the incumbent ranking cannot.

Three parts. The oracle pairing (`losses/ranking.py` against `losses/torch_ranking.py`, bit for bit,
gradients included). The requirements battery: a loss enters an arm because it passes the rows
committed before its numbers existed, and the incumbent's known defect -- its penalty is pinned at
its MAXIMUM on a clip that equals its own reverse -- stays loud as a
strict xfail, so a repair turns the run loud instead of passing unnoticed. And the batch-level
properties of M26's two terms: the commitment is even in the alignment and supplies no direction,
an encoder that ignores time satisfies it completely, and the marginal odd-energy floor is what
refuses that encoder without ever charging a palindrome by itself.
"""

from __future__ import annotations

import numpy as np
import pytest
import synthetic  # tests/synthetic.py, a fixture module

from playbackward.evaluation.blindness import odd_energy_fraction
from playbackward.losses import ranking as ref
from playbackward.preprocessing.reversal import reverse_time

torch = pytest.importorskip("torch")

from playbackward.losses import torch_ranking as tm  # noqa: E402

GAMMA, TAU = 0.2, 0.1
KAPPA = 0.2
# The incumbent's value on any clip that equals its own reverse, for ANY encoder: s_neg = s_pos = 1,
# so the argument is exactly gamma/tau and softplus(2.0) = 2.1269...
PALINDROME_FLOOR = float(ref.softplus(GAMMA / TAU))


# --------------------------------------------------------------------------------------------
# The oracle pairing.
# --------------------------------------------------------------------------------------------

@pytest.mark.parametrize("seed", range(3))
def test_the_torch_losses_reproduce_the_numpy_oracle(seed):
    rng = np.random.default_rng(seed)
    n, d = int(rng.integers(4, 48)), int(rng.integers(4, 64))
    s_pos, s_neg = rng.uniform(-1, 1, n), rng.uniform(-1, 1, n)
    assert float(tm.ranking_term(torch.tensor(s_pos), torch.tensor(s_neg), GAMMA, TAU)) == \
        pytest.approx(ref.ranking_term(s_pos, s_neg, GAMMA, TAU), rel=1e-9, abs=1e-9)
    a, b = rng.normal(size=(n, d)), rng.normal(size=(n, d))
    assert np.allclose(tm.cosine_similarity(torch.tensor(a), torch.tensor(b)).numpy(),
                       ref.cosine_similarity(a, b), atol=1e-9)
    for kappa in (0.0, 0.2, 0.9):
        assert float(tm.odd_budget_floor(torch.tensor(a), torch.tensor(b), kappa)["total"]) == \
            pytest.approx(ref.odd_budget_floor(a, b, kappa)["total"], rel=1e-9, abs=1e-12)
    expected = ref.view_commitment(a, b)
    got = tm.view_commitment(torch.tensor(a), torch.tensor(b))
    for key in expected:
        assert float(got[key]) == pytest.approx(expected[key], rel=1e-9, abs=1e-9), key


def test_the_ranking_is_monotone_in_the_reverse_and_soft_at_the_margin():
    """The reverse winning must cost more; at exactly the margin the penalty is softplus(0) = log 2,
    not zero, because it is a soft ranking; an empty batch is 0, not NaN."""
    s_pos = np.full(4, 0.9)
    losses = [ref.ranking_term(s_pos, np.full(4, s), GAMMA, TAU) for s in (0.0, 0.5, 0.9)]
    assert losses[0] < losses[1] < losses[2]
    assert ref.ranking_term(np.array([0.9]), np.array([0.9 - GAMMA]), GAMMA, TAU) == \
        pytest.approx(np.log(2.0))
    assert ref.ranking_term(np.zeros(0), np.zeros(0), GAMMA, TAU) == 0.0
    assert float(tm.ranking_term(torch.zeros(0), torch.zeros(0), GAMMA, TAU)) == 0.0
    with pytest.raises(ValueError, match="tau"):
        ref.ranking_term(np.array([0.5]), np.array([0.4]), GAMMA, 0.0)


def test_the_gradient_pushes_the_anchor_toward_the_positive_and_away_from_the_reverse():
    s_pos = torch.rand(8, requires_grad=True)
    s_neg = torch.rand(8, requires_grad=True)
    tm.ranking_term(s_pos, s_neg, GAMMA, TAU).backward()
    assert float(s_neg.grad.sum()) > 0 > float(s_pos.grad.sum())


@pytest.mark.parametrize("cos_target", [1.0, -1.0])
def test_the_commitment_has_no_gradient_at_either_answer(cos_target):
    """Through autograd, because the claim is about what reaches the encoder: a term that is zero in
    value but not in gradient would keep pushing past the answer, which is the incumbent's failure."""
    q = torch.zeros(1, 8, dtype=torch.float64, requires_grad=True)
    with torch.no_grad():
        q[0, 0] = 1.0
    other = torch.zeros(1, 8, dtype=torch.float64)
    other[0, 0] = cos_target
    out = tm.view_commitment(q, other)["total"]
    out.backward()
    assert out.item() == pytest.approx(0.0, abs=1e-12)
    assert q.grad.norm().item() == pytest.approx(0.0, abs=1e-9)


def test_the_degenerate_cases_survive_float16():
    """These losses run under autocast. `EPS = 1e-12` is exactly zero in half, so before the
    reductions were upcast every guarded denominator lost its guard and returned NaN."""
    for dtype in (torch.float64, torch.float16):
        z = torch.zeros(16, 64, dtype=dtype)
        got = tm.odd_budget_floor(z, z, 0.5)
        assert float(got["mean_f"]) == pytest.approx(0.0) and float(got["total"]) == pytest.approx(0.25)
        big = torch.full((8, 2048), 6.0, dtype=dtype)
        assert float(tm.odd_budget_floor(big, -big, 0.5)["mean_f"]) == pytest.approx(1.0, abs=1e-3)
        got = tm.view_commitment(torch.zeros(4, 32, dtype=dtype), torch.ones(4, 32, dtype=dtype))
        assert float(got["total"]) == pytest.approx(1.0, abs=1e-3)


# --------------------------------------------------------------------------------------------
# The requirements battery. A fixed, un-learned encoder: the battery asks what the LOSS does.
# --------------------------------------------------------------------------------------------

def clip_embedding(P):
    """A clip vector with BOTH even and odd content, like a real encoder has: the mean pose and the
    motion energy (R-even) and the rank-pooled state with zero-sum weights (exactly R-odd). The
    odd block alone would be a trap -- `q_rev = -q` on every clip with motion, which would make the
    incumbent look symmetry-calibrated when it is not."""
    x = np.asarray(P, dtype=np.float64).reshape(P.shape[0], -1)
    x = x - x.mean(axis=0, keepdims=True)
    t = x.shape[0]
    c = 2.0 * np.arange(t) - (t - 1)
    odd = (c[:, None] * x).sum(axis=0) / max(t, 1)
    even_mean = np.asarray(P, dtype=np.float64).reshape(t, -1).mean(axis=0)
    even_energy = np.array([np.linalg.norm(np.diff(x, axis=0), axis=1).mean() if t > 1 else 0.0])
    return np.concatenate([even_mean, even_energy, odd])


def s_neg_of(P):
    """anchor == positive in the reference, so s_pos = 1 and only the negative is under test."""
    q, q_rev = clip_embedding(P), clip_embedding(reverse_time(P))
    denom = np.linalg.norm(q) * np.linalg.norm(q_rev)
    return float(q @ q_rev / denom) if denom > 1e-12 else 1.0


def incumbent(P):
    """The repulsive reversal ranking exactly as the B4s / M4s arms apply it. `-> (penalty, signal)`."""
    s_neg = s_neg_of(P)
    return float(ref.softplus((s_neg - 1.0 + GAMMA) / TAU)), (1.0 - s_neg) / 2.0


def commitment(P):
    """M26's commitment on the same scalar. The signal is the incumbent's, deliberately: the penalty
    is even in `c`, so direction comes from the cross-entropy and not from this term."""
    q, q_rev = clip_embedding(P), clip_embedding(reverse_time(P))
    return ref.view_commitment(q[None], q_rev[None])["total"], (1.0 - s_neg_of(P)) / 2.0


def budget_floor(P):
    """M26's floor. Per clip it charges nothing, by design: it is a batch statistic."""
    x = np.asarray(P, dtype=np.float64).reshape(P.shape[0], -1)
    z, z_rev = x - x.mean(axis=0), np.asarray(reverse_time(P)).reshape(P.shape[0], -1)
    z_rev = z_rev - z_rev.mean(axis=0)
    return 0.0, float(odd_energy_fraction(z, z_rev).mean())


ALL = {"incumbent_repulsion": incumbent, "commitment": commitment, "budget_floor": budget_floor}
INCUMBENT_DEFECT = pytest.mark.xfail(strict=True, reason=(
    "the repulsive ranking cannot reach its infimum on a clip that equals its own reverse: "
    "s_neg = s_pos for any encoder, so the penalty is pinned at softplus(gamma/tau) = 2.13 with a "
    "non-zero gradient"))


def rows(*failing):
    return [pytest.param(n, marks=INCUMBENT_DEFECT) if n in failing else n for n in sorted(ALL)]


def repeated_excursion(reps: int, T: int = 32, V: int = 4):
    """A cyclic clip that is EXACTLY its own reverse: concatenated palindromes. A sampled sinusoid
    reversed is a phase-shifted sinusoid, so `synthetic.oscillation` is not the right fixture."""
    unit = synthetic.out_and_back(T=T, V=V)
    assert np.allclose(unit, reverse_time(unit))
    return np.concatenate([unit] * reps)


@pytest.mark.parametrize("name", rows("incumbent_repulsion"))
@pytest.mark.parametrize("clip", ["out_and_back", "repeated_2"])
def test_a_clip_that_is_its_own_reverse_is_not_penalised(name, clip):
    """The false-negative defect, a theorem rather than a measurement: for ANY encoder the incumbent
    charges softplus(gamma/tau) = 2.127, its MAXIMUM, on the case it must suppress."""
    P = synthetic.out_and_back(T=32, V=4) if clip == "out_and_back" else repeated_excursion(2)
    penalty, _ = ALL[name](P)
    assert penalty <= 1e-9


def test_the_incumbents_palindrome_penalty_is_its_maximum():
    """Stated positively, so the size of the defect is on the record and not only its existence."""
    palindrome, _ = incumbent(synthetic.out_and_back(T=32, V=4))
    directional, _ = incumbent(synthetic.linear(T=32, V=4))
    assert palindrome == pytest.approx(PALINDROME_FLOOR, abs=1e-6)   # 2.1269
    assert directional < palindrome / 2


@pytest.mark.parametrize("name", rows())
def test_directional_clips_carry_more_signal_than_symmetric_ones(name):
    """An ORDERING, not an absolute threshold: the losses live on different scales."""
    _, hot = ALL[name](synthetic.ballistic(T=64, V=8, speed=0.05, peak=0.05))
    _, cold = ALL[name](repeated_excursion(3))
    _, still = ALL[name](synthetic.static(T=32, V=4))
    assert hot > cold and still < 0.05


# --------------------------------------------------------------------------------------------
# M26's two terms as batch properties.
# --------------------------------------------------------------------------------------------

def aligned(cos_target: float, n: int = 1, d: int = 16):
    """A [n, d] pair whose row-wise cosine is exactly `cos_target`, built from two axes."""
    a, b = np.zeros((n, d)), np.zeros((n, d))
    a[:, 0] = 1.0
    b[:, 0] = cos_target
    b[:, 1] = np.sqrt(max(0.0, 1.0 - cos_target ** 2))
    return a, b


def test_the_commitment_is_even_in_the_alignment_and_supplies_no_direction():
    """`+c` and `-c` cost the same, both answers are free and the undecided clip pays the maximum:
    nothing here prefers "the reverse is another sign" over "the reverse is the same sign"."""
    for c in (1.0, -1.0):
        assert ref.view_commitment(*aligned(c))["total"] == pytest.approx(0.0, abs=1e-12)
    assert ref.view_commitment(*aligned(0.0))["total"] == pytest.approx(1.0, abs=1e-12)
    for c in (0.3, 0.6, 0.9):
        assert ref.view_commitment(*aligned(c))["total"] == \
            pytest.approx(ref.view_commitment(*aligned(-c))["total"], abs=1e-12)


def test_a_time_ignoring_encoder_satisfies_the_commitment_and_the_floor_refuses_it():
    """An encoder that averages over time returns `q_R = q` on every clip, so the commitment is
    exactly zero. The marginal floor charges `kappa^2` on that batch, which is why both terms ship."""
    q = np.random.default_rng(42).normal(size=(32, 16))
    assert ref.view_commitment(q, q)["total"] == pytest.approx(0.0, abs=1e-12)
    floor = ref.odd_budget_floor(q, q, KAPPA)
    assert floor["mean_f"] == pytest.approx(0.0, abs=1e-9)
    assert floor["total"] == pytest.approx(KAPPA ** 2, abs=1e-12)


def test_the_reported_diagnostics_separate_commitment_from_collapse():
    """A batch that committed half to +1 and half to -1 and a batch that collapsed to +1 both score
    `total = 0`; only `mean_cos` says which happened. Logging `total` alone would make the collapse
    look like the success."""
    a_pos, b_pos = aligned(1.0, n=16)
    a_neg, b_neg = aligned(-1.0, n=16)
    mixed = ref.view_commitment(np.concatenate([a_pos, a_neg]), np.concatenate([b_pos, b_neg]))
    collapsed = ref.view_commitment(np.concatenate([a_pos, a_pos]), np.concatenate([b_pos, b_pos]))
    assert mixed["total"] == pytest.approx(collapsed["total"], abs=1e-12)
    assert mixed["mean_cos"] == pytest.approx(0.0, abs=1e-12)
    assert collapsed["mean_cos"] == pytest.approx(1.0, abs=1e-9)


def batch(odd_scale: float, n: int = 24, d: int = 64, seed: int = 379):
    """A [n, d] pair (q, q_rev) whose odd part has a controlled size."""
    rng = np.random.default_rng(seed)
    even = rng.normal(size=(n, d))
    if odd_scale == 0.0:
        return even, even.copy()
    odd = rng.normal(size=(n, d))
    odd = odd / np.linalg.norm(odd, axis=1, keepdims=True) * odd_scale
    return even + odd, even - odd


def test_the_floor_is_marginal_and_stops_charging_once_the_batch_reaches_it():
    """A floor, not a maximisation: past `kappa` the term is exactly inert, where the incumbent
    never stops pushing toward orthogonality. And marginal: half palindromes (odd part exactly
    zero) and half strongly directional clears the floor on the directional half alone, so the
    symmetric half is never asked to manufacture direction.
    A per-clip floor would charge every palindrome, which is Lemma 1.2 again."""
    small = ref.odd_budget_floor(*batch(0.2), KAPPA)
    large = ref.odd_budget_floor(*batch(4.0), KAPPA)
    assert small["mean_f"] < KAPPA < large["mean_f"] and small["total"] > 0.0
    assert large["total"] == 0.0, "past the floor the term must be exactly inert"

    qa, qra = batch(0.0, n=12)          # palindromes
    qb, qrb = batch(12.0, n=12)         # strongly directional: f = 144/(144+64) = 0.69 each
    mixed = ref.odd_budget_floor(np.vstack([qa, qb]), np.vstack([qra, qrb]), KAPPA)
    assert mixed["total"] == 0.0, mixed
    assert ref.odd_budget_floor(qa, qra, KAPPA)["total"] == pytest.approx(KAPPA ** 2)
