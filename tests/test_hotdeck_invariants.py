"""Properties the hot decks must hold for every input.

- Unconstrained ``nnd_hotdeck`` takes a donor at the smallest distance, and
  ``noad`` counts the donors at that distance.
- ``tie_break="random"`` only ever picks among those donors, reproducibly for
  a fixed ``random_state``.
- Without standardization, unconstrained matching ignores the weights except
  to draw among tied donors.
- With standardization, rescaling a matching variable changes no match.
- Constrained matching never uses a donor more than ``k`` times, within
  donation classes too, and donation classes are never crossed.
- Constrained matching reaches the least total distance. Weights only choose
  among the assignments that reach it.
- A donor at an undefined distance is never chosen.
- Mahalanobis matching doesn't depend on the variables' units.
- ``mtc.ids`` holds index labels, so ``create_fused`` gives the same answer
  whatever the index.
- ``create_fused`` donates every value unchanged, and unmatched recipients
  change nothing for the others.
"""

import itertools
import math
import warnings

import numpy as np
import pandas as pd
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from scipy.spatial.distance import cdist

from statmatch import create_fused, nnd_hotdeck, rand_hotdeck
from statmatch import mi_matching
from statmatch.bayesian_matching import bayesian_match
from statmatch.ot_matching import ot_hotdeck
from statmatch.rank_hotdeck import rank_nnd_hotdeck
from statmatch.survey_utils import weighted_distance

SETTINGS = settings(
    max_examples=60,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
)


@st.composite
def frames(draw, max_rec=12, max_don=10, n_classes=1):
    """Small recipient and donor frames on a coarse grid, so ties are common."""
    n_rec = draw(st.integers(1, max_rec))
    # Enough donors to give every class one.
    n_don = draw(st.integers(n_classes, max_don))
    values = st.integers(-3, 3)
    rec = pd.DataFrame(
        {
            "x": draw(st.lists(values, min_size=n_rec, max_size=n_rec)),
            "y": draw(st.lists(values, min_size=n_rec, max_size=n_rec)),
        },
        dtype=float,
    )
    don = pd.DataFrame(
        {
            "x": draw(st.lists(values, min_size=n_don, max_size=n_don)),
            "y": draw(st.lists(values, min_size=n_don, max_size=n_don)),
        },
        dtype=float,
    )
    weights = np.array(
        draw(
            st.lists(
                st.floats(0.1, 10, allow_nan=False),
                min_size=n_don,
                max_size=n_don,
            )
        )
    )
    if n_classes > 1:
        classes = st.integers(0, n_classes - 1)
        rec["g"] = draw(st.lists(classes, min_size=n_rec, max_size=n_rec))
        don_g = draw(st.lists(classes, min_size=n_don, max_size=n_don))
        # Every recipient class needs a donor: the first donors cover them.
        needed = sorted(set(rec["g"]))
        don_g[: len(needed)] = needed
        don["g"] = don_g
    return rec, don, weights


@SETTINGS
@given(frames(), st.sampled_from(["random", "first"]), st.integers(0, 2**31 - 1))
def test_nearest_takes_a_donor_at_the_smallest_distance(data, tie_break, seed):
    rec, don, w = data
    out = nnd_hotdeck(
        rec,
        don,
        ["x", "y"],
        don_weights=w,
        tie_break=tie_break,
        random_state=seed,
    )
    dist = cdist(rec[["x", "y"]], don[["x", "y"]])
    smallest = dist.min(axis=1)
    taken = dist[np.arange(len(rec)), out["noad.index"]]
    np.testing.assert_array_equal(taken, smallest)
    np.testing.assert_array_equal(out["dist.rd"], smallest)
    np.testing.assert_array_equal(out["noad"], (dist == smallest[:, None]).sum(1))
    if tie_break == "first":
        np.testing.assert_array_equal(out["noad.index"], dist.argmin(axis=1))


@SETTINGS
@given(frames(), st.integers(0, 2**31 - 1))
def test_random_ties_are_reproducible(data, seed):
    rec, don, w = data
    a = nnd_hotdeck(rec, don, ["x", "y"], don_weights=w, random_state=seed)
    b = nnd_hotdeck(rec, don, ["x", "y"], don_weights=w, random_state=seed)
    np.testing.assert_array_equal(a["noad.index"], b["noad.index"])


@SETTINGS
@given(frames(), st.sampled_from(["random", "first"]))
def test_without_standardization_weights_only_draw_among_ties(data, tie_break):
    rec, don, w = data
    unweighted = nnd_hotdeck(rec, don, ["x", "y"], tie_break=tie_break, random_state=1)
    weighted = nnd_hotdeck(
        rec, don, ["x", "y"], don_weights=w, tie_break=tie_break, random_state=1
    )
    np.testing.assert_array_equal(unweighted["dist.rd"], weighted["dist.rd"])
    if tie_break == "first":
        np.testing.assert_array_equal(unweighted["noad.index"], weighted["noad.index"])


@pytest.mark.parametrize("seed", range(5))
def test_standardized_matching_ignores_units(seed):
    rng = np.random.default_rng(seed)
    rec = pd.DataFrame({"x": rng.normal(size=40), "y": rng.normal(size=40)})
    don = pd.DataFrame({"x": rng.normal(size=30), "y": rng.normal(size=30)})
    w = rng.uniform(0.5, 2, 30)
    base = nnd_hotdeck(rec, don, ["x", "y"], don_weights=w, standardize=True)
    scaled_rec, scaled_don = rec.copy(), don.copy()
    for frame in (scaled_rec, scaled_don):
        frame["x"] = frame["x"] * 50_000 + 7
    scaled = nnd_hotdeck(
        scaled_rec, scaled_don, ["x", "y"], don_weights=w, standardize=True
    )
    np.testing.assert_array_equal(base["noad.index"], scaled["noad.index"])


def test_equal_weights_no_longer_switch_the_scale():
    """0.1.0 standardized only when some weight differed; 0.2.0 does not."""
    rng = np.random.default_rng(0)
    don = pd.DataFrame({"a": rng.normal(5e4, 2e4, 200), "b": rng.integers(0, 11, 200)})
    rec = pd.DataFrame({"a": rng.normal(5e4, 2e4, 50), "b": rng.integers(0, 11, 50)})
    nudged = np.ones(200)
    nudged[0] = 1.001
    kw = dict(tie_break="first")
    equal = nnd_hotdeck(rec, don, ["a", "b"], don_weights=np.ones(200), **kw)
    unequal = nnd_hotdeck(rec, don, ["a", "b"], don_weights=nudged, **kw)
    np.testing.assert_array_equal(equal["noad.index"], unequal["noad.index"])
    legacy = dict(tie_break="first", standardize="if_weighted")
    old_equal = nnd_hotdeck(rec, don, ["a", "b"], don_weights=np.ones(200), **legacy)
    old_unequal = nnd_hotdeck(rec, don, ["a", "b"], don_weights=nudged, **legacy)
    assert (old_equal["noad.index"] != old_unequal["noad.index"]).mean() > 0.5


def test_random_ties_spread_over_tied_donors_like_r():
    """R's NND.hotdeck used 192 distinct donors here; 0.1.0 used 3."""
    don = pd.DataFrame({"x": np.repeat([0.0, 1.0, 2.0], 100)})
    rec = pd.DataFrame({"x": np.random.default_rng(0).integers(0, 3, 300)}, dtype=float)
    first = nnd_hotdeck(rec, don, ["x"], tie_break="first")
    spread = nnd_hotdeck(rec, don, ["x"], random_state=0)
    assert len(np.unique(first["noad.index"])) == 3
    assert len(np.unique(spread["noad.index"])) > 150
    assert (spread["noad"] == 100).all()


def test_random_ties_follow_donor_weights():
    don = pd.DataFrame({"x": [0.0, 0.0, 5.0]})
    rec = pd.DataFrame({"x": np.zeros(4000)})
    out = nnd_hotdeck(rec, don, ["x"], don_weights=[1.0, 3.0, 100.0], random_state=0)
    share = np.mean(out["noad.index"] == 1)
    assert 0.72 < share < 0.78  # 3 / (1 + 3); donor 2 is never closest
    assert not (out["noad.index"] == 2).any()


@SETTINGS
@given(frames(n_classes=3), st.integers(1, 3))
def test_constrained_cap_holds_within_donation_classes(data, k):
    rec, don, w = data
    counts_rec = rec["g"].value_counts()
    counts_don = don["g"].value_counts()
    feasible = all(counts_rec[g] <= k * counts_don.get(g, 0) for g in counts_rec.index)
    kwargs = dict(don_class="g", k=k, constr_alg="hungarian", don_weights=w)
    if not feasible:
        with pytest.raises(ValueError, match="Not enough donor capacity"):
            nnd_hotdeck(rec, don, ["x", "y"], **kwargs)
        return
    out = nnd_hotdeck(rec, don, ["x", "y"], **kwargs)
    assert np.bincount(out["noad.index"], minlength=len(don)).max() <= k
    assert (don["g"].to_numpy()[out["noad.index"]] == rec["g"].to_numpy()).all()


@SETTINGS
@given(frames(n_classes=3), st.sampled_from(["random", "first"]))
def test_nearest_never_crosses_donation_classes(data, tie_break):
    rec, don, w = data
    out = nnd_hotdeck(
        rec, don, ["x", "y"], don_class="g", tie_break=tie_break, random_state=0
    )
    assert (don["g"].to_numpy()[out["noad.index"]] == rec["g"].to_numpy()).all()


def test_constrained_without_classes_matches_whole_assignment():
    """With one class, don_class gives the same assignment as no classes."""
    rng = np.random.default_rng(3)
    rec = pd.DataFrame({"x": rng.normal(size=12), "g": 1})
    don = pd.DataFrame({"x": rng.normal(size=6), "g": 1})
    kw = dict(k=2, constr_alg="hungarian")
    whole = nnd_hotdeck(rec, don, ["x"], **kw)
    classed = nnd_hotdeck(rec, don, ["x"], don_class="g", **kw)
    np.testing.assert_array_equal(whole["noad.index"], classed["noad.index"])


def test_capacity_shortfall_says_so():
    with pytest.raises(ValueError, match="Not enough donor capacity"):
        nnd_hotdeck(
            pd.DataFrame({"x": [0.0, 1.0, 2.0]}),
            pd.DataFrame({"x": [0.0]}),
            ["x"],
            k=2,
            constr_alg="hungarian",
        )


def _shuffled(frame, seed):
    """The frame with its rows shuffled and its RangeIndex kept."""
    return frame.sample(frac=1, random_state=seed)


@pytest.mark.parametrize("seed", range(3))
def test_rand_hotdeck_ids_are_labels(seed):
    don = pd.DataFrame({"x": [0.0, 10.0, 20.0, 30.0], "z": ["d0", "d1", "d2", "d3"]})
    rec = pd.DataFrame({"x": [30.0, 0.0, 20.0, 10.0, 0.0]})
    rec_s, don_s = _shuffled(rec, seed), _shuffled(don, seed + 10)
    m = rand_hotdeck(rec_s, don_s, ["x"], cut_don="min", random_state=0)
    fused = create_fused(rec_s, don_s, m["mtc.ids"], z_vars=["z"])
    expected = {0.0: "d0", 10.0: "d1", 20.0: "d2", 30.0: "d3"}
    assert [expected[x] for x in fused["x"]] == fused["z"].tolist()
    assert list(m["mtc.ids"]["rec.id"]) == list(rec_s.index)


def test_rank_hotdeck_ids_are_labels():
    don = pd.DataFrame({"x": [1.0, 2.0, 3.0]}, index=["a", "b", "c"])
    rec = pd.DataFrame({"x": [3.0, 1.0]}, index=["r1", "r2"])
    m = rank_nnd_hotdeck(rec, don, var_rec="x", var_don="x")
    assert set(m["mtc.ids"]["don.id"]) <= {"a", "b", "c"}
    assert list(m["mtc.ids"]["rec.id"]) == ["r1", "r2"]
    np.testing.assert_array_equal(
        don.index.take(m["noad.index"]), m["mtc.ids"]["don.id"]
    )


def test_create_fused_rejects_ids_that_are_not_labels():
    don = pd.DataFrame({"x": [0.0, 1.0], "z": [5, 6]}, index=[10, 11])
    rec = pd.DataFrame({"x": [0.0]}, index=[7])
    positional = pd.DataFrame({"rec.id": [0], "don.id": [0]})
    with pytest.raises(ValueError, match="not in mtc_ids"):
        create_fused(rec, don, positional, z_vars=["z"])
    wrong_donor = pd.DataFrame({"rec.id": [7], "don.id": [0]})
    with pytest.raises(ValueError, match="not in data_don's index"):
        create_fused(rec, don, wrong_donor, z_vars=["z"])


def test_create_fused_leaves_unmatched_recipients_missing():
    don = pd.DataFrame({"x": [0.0, 100.0], "z": [1.0, 2.0]})
    rec = pd.DataFrame({"x": [0.0, 50.0]})
    m = rand_hotdeck(rec, don, ["x"], cut_don="k.dist", k=1.0, random_state=0)
    assert m["noad.index"][1] == -1
    fused = create_fused(rec, don, m["mtc.ids"], z_vars=["z"])
    assert fused["z"].iloc[0] == 1.0 and np.isnan(fused["z"].iloc[1])


def test_mixed_mtc_leaves_the_global_generator_alone():
    from statmatch.mixed_mtc import mixed_mtc

    rng = np.random.default_rng(42)
    don = pd.DataFrame({"x": rng.normal(size=60), "z": rng.normal(size=60)})
    rec = pd.DataFrame({"x": rng.normal(size=40), "y": rng.normal(size=40)})
    kw = dict(match_vars=["x"], y_rec="y", z_don="z", micro=True)

    np.random.seed(0)
    expected = np.random.random()
    np.random.seed(0)
    a = mixed_mtc(rec, don, random_state=1, **kw)
    assert np.random.random() == expected
    b = mixed_mtc(rec, don, random_state=1, **kw)
    pd.testing.assert_frame_equal(a["mtc.ids"], b["mtc.ids"])


def test_deprecated_and_unimplemented_arguments():
    rec = pd.DataFrame({"x": [0.0, 1.0]})
    don = pd.DataFrame({"x": [0.0, 1.0, 2.0]})
    with pytest.raises(ValueError, match="not both"):
        nnd_hotdeck(rec, don, ["x"], w_don=[1, 1, 1], don_weights=[1, 1, 1])
    with pytest.raises(NotImplementedError, match="cut_don"):
        nnd_hotdeck(rec, don, ["x"], cut_don="rot")
    with pytest.warns(UserWarning, match="k is ignored"):
        nnd_hotdeck(rec, don, ["x"], k=2)
    with pytest.raises(ValueError, match="tie_break"):
        nnd_hotdeck(rec, don, ["x"], tie_break="last")
    with pytest.raises(ValueError, match="standardize"):
        nnd_hotdeck(rec, don, ["x"], standardize="yes")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        nnd_hotdeck(rec, don, ["x"], k=1, constr_alg="hungarian")


@pytest.mark.parametrize(
    "old, new, weights",
    [("w_don", "don_weights", [1, 50, 1]), ("w_rec", "rec_weights", [1, 50])],
)
def test_deprecated_weight_names_still_weight(old, new, weights):
    rec = pd.DataFrame({"x": [0.0, 9.0]})
    don = pd.DataFrame({"x": [1.0, 5.0, 30.0]})
    with pytest.warns(DeprecationWarning, match=old):
        a = nnd_hotdeck(rec, don, ["x"], standardize=True, **{old: weights})
    b = nnd_hotdeck(rec, don, ["x"], standardize=True, **{new: weights})
    unweighted = nnd_hotdeck(rec, don, ["x"], standardize=True)
    np.testing.assert_array_equal(a["dist.rd"], b["dist.rd"])
    assert not np.allclose(a["dist.rd"], unweighted["dist.rd"])


def test_constr_alg_alone_caps_donors_at_one_use():
    rec = pd.DataFrame({"x": [0.0, 0.1]})
    don = pd.DataFrame({"x": [0.0, 5.0]})
    out = nnd_hotdeck(rec, don, ["x"], constr_alg="hungarian")
    assert sorted(out["noad.index"].tolist()) == [0, 1]


def _assignments(n_rec, n_don, k):
    """Every way to give each recipient a donor, using donors at most k times."""
    for donors in itertools.product(range(n_don), repeat=n_rec):
        if max(donors.count(j) for j in donors) <= k:
            yield list(donors)


@SETTINGS
@given(
    st.lists(st.integers(-2, 2), min_size=1, max_size=4),
    st.lists(st.integers(-2, 2), min_size=2, max_size=4),
    st.data(),
)
def test_constrained_weights_only_choose_among_the_best(x_rec, x_don, data):
    """By brute force: least distance first, then the highest-weight donors."""
    k = data.draw(st.integers(math.ceil(len(x_rec) / len(x_don)), 3))
    n = len(x_don)
    w = np.array(data.draw(st.lists(st.integers(0, 4), min_size=n, max_size=n)))
    rec, don = pd.DataFrame({"x": x_rec}), pd.DataFrame({"x": x_don})
    out = nnd_hotdeck(rec, don, ["x"], k=k, constr_alg="hungarian", don_weights=w)
    dist = np.abs(np.subtract.outer(x_rec, x_don))
    rows = np.arange(len(x_rec))
    scores = [(dist[rows, d].sum(), -w[d].sum()) for d in _assignments(*dist.shape, k)]
    chosen = out["noad.index"]
    assert (dist[rows, chosen].sum(), -w[chosen].sum()) == min(scores)


@pytest.mark.parametrize("gap", [1e-3, 1e-7, 1e-9, 1e-11, 1e-13, 1e-150])
@pytest.mark.parametrize("scale", [1.0, 1e8])
def test_constrained_weights_never_buy_a_worse_match(gap, scale):
    rec = pd.DataFrame({"x": [0.0, scale]})
    don = pd.DataFrame({"x": [0.0, gap * scale, scale]})
    kw = dict(k=1, constr_alg="hungarian", don_weights=[1.0, 1e6, 1.0])
    out = nnd_hotdeck(rec, don, ["x"], **kw)
    assert out["noad.index"].tolist() == [0, 2]


@SETTINGS
@given(frames(), st.sampled_from(["random", "first"]), st.booleans())
def test_undefined_distances_are_never_chosen(data, tie_break, constrained):
    rec, don, _ = data
    dist = cdist(rec[["x", "y"]], don[["x", "y"]], metric="cosine")
    kw = dict(dist_fun="cosine", tie_break=tie_break, random_state=0)
    if constrained:
        kw.update(k=len(rec), constr_alg="hungarian")
    if np.isnan(dist).all(axis=1).any():
        with pytest.raises(ValueError, match="no donor at a defined distance"):
            nnd_hotdeck(rec, don, ["x", "y"], **kw)
        return
    out = nnd_hotdeck(rec, don, ["x", "y"], **kw)
    np.testing.assert_allclose(out["dist.rd"], np.nanmin(dist, axis=1), atol=1e-15)


@pytest.mark.parametrize("units", [1e-9, 1e-4, 1.0, 1e6])
@pytest.mark.parametrize("match", [nnd_hotdeck, rand_hotdeck])
def test_mahalanobis_ignores_units_and_constant_variables(units, match):
    rng = np.random.default_rng(0)
    rec, don = (
        pd.DataFrame(rng.normal(size=(40, 2)), columns=["x", "y"]) for _ in "ab"
    )
    kw = dict(dist_fun="mahalanobis", random_state=0)
    base = match(rec, don, ["x", "y"], **kw)
    scaled = [f.assign(y=f["y"] * units, same=0.1) for f in (rec, don)]
    out = match(*scaled, ["x", "y", "same"], **kw)
    np.testing.assert_array_equal(out["noad.index"], base["noad.index"])


def test_mahalanobis_gives_collinear_records_a_distance():
    """Rounding can take a zero squared distance just below zero."""
    rng = np.random.default_rng(0)
    x = rng.normal(size=200)
    data = pd.DataFrame({"x": x, "y": 3 * x, "z": x / 7})
    out = nnd_hotdeck(data, data, ["x", "y", "z"], dist_fun="mahalanobis")
    np.testing.assert_array_equal(out["noad.index"], np.arange(200))
    np.testing.assert_allclose(out["dist.rd"], 0, atol=1e-7)


def test_constrained_matching_stops_when_defined_distances_run_out():
    rec = pd.DataFrame({"x": [1.0, 2.0]})
    don = pd.DataFrame({"x": [0.0, 1.0]})  # cosine is undefined for donor 0
    with pytest.raises(ValueError, match="No assignment"):
        nnd_hotdeck(rec, don, ["x"], dist_fun="cosine", constr_alg="hungarian")


@pytest.mark.parametrize("cut", [("rot", None), ("min", None), ("exact", 3)])
@pytest.mark.parametrize("don_class", [None, "g"])
def test_rand_hotdeck_leaves_out_donors_with_missing_values(cut, don_class):
    cut_don, k = cut
    don = pd.DataFrame({"x": [np.nan, 1.0, np.nan, 2.0], "g": 1})
    kw = dict(cut_don=cut_don, k=k, don_class=don_class)
    for seed in range(20):
        rec = pd.DataFrame({"x": [1.0], "g": 1})
        out = rand_hotdeck(rec, don, ["x"], random_state=seed, **kw)
        assert out["noad.index"][0] in (1, 3)
    with pytest.raises(ValueError, match="no donor at a defined distance"):
        rand_hotdeck(pd.DataFrame({"x": [np.nan], "g": 1}), don, ["x"], **kw)


def test_options_are_checked_not_replaced():
    rec = pd.DataFrame({"x": [0.0], "": ["a"]})
    don = pd.DataFrame({"x": [0.0, 1.0], "": ["b", "a"]})
    # An empty string is a column name like any other.
    assert nnd_hotdeck(rec, don, ["x"], don_class="")["noad.index"].tolist() == [1]
    with pytest.raises(ValueError, match="constr_alg"):
        nnd_hotdeck(rec, don, ["x"], k=1, constr_alg="Hungarina")
    with pytest.raises(ValueError, match="k must be at least 1"):
        nnd_hotdeck(rec, don, ["x"], k=0, constr_alg="hungarian")
    with pytest.raises(ValueError, match="match_vars"):
        nnd_hotdeck(rec, don, [])
    for bad in ([-1.0, 1.0], [np.nan, 1.0], [np.inf, 1.0]):
        with pytest.raises(ValueError, match="finite and not negative"):
            nnd_hotdeck(rec, don, ["x"], don_weights=bad)
    x_rec, x_don = rec[["x"]], don[["x"]]
    for match in (
        lambda: nnd_hotdeck(x_rec, x_don, ["x"], dist_fun="euclidian"),
        lambda: rand_hotdeck(x_rec, x_don, ["x"], dist_fun="euclidian"),
        lambda: ot_hotdeck(x_rec, x_don, ["x"], dist_fun="euclidian"),
        lambda: weighted_distance(x_rec, x_don, [1], [1, 1], dist_fun="euclidian"),
        lambda: mi_matching.mi_nnd_hotdeck(x_rec, x_don, ["x"], dist_fun="euclidian"),
        lambda: bayesian_match(x_rec, x_don, ["x"], ["x"], dist_fun="euclidian"),
    ):
        with pytest.raises(ValueError, match="dist_fun"):
            match()


def test_zero_weights_leave_constrained_matching_unweighted():
    rec, don = pd.DataFrame({"x": [0.0]}), pd.DataFrame({"x": [3.0, 1.0]})
    out = nnd_hotdeck(rec, don, ["x"], don_weights=[0, 0], constr_alg="hungarian")
    assert out["noad.index"].tolist() == [1]


def test_rank_hotdeck_counts_only_exact_ties():
    rec = pd.DataFrame({"x": [0.0]})
    don = pd.DataFrame({"x": [0.0, 1.0], "w": [1e9, 1.0]})
    out = rank_nnd_hotdeck(rec, don, "x", weight_don="w")
    assert out["noad.index"].tolist() == [1]
    assert out["dist.rd"].tolist() == [0.0]
    assert out["noad"].tolist() == [1]


@pytest.mark.parametrize("name", ["don_weights", "w_don"])
@pytest.mark.parametrize("don_class", [None, "g"])
@pytest.mark.filterwarnings("ignore:w_don is deprecated")
def test_mi_bootstrap_keeps_each_donors_weight(monkeypatch, name, don_class):
    rng = np.random.default_rng(0)
    don = pd.DataFrame({"x": 0.0, "g": np.tile([0, 1], 6), "w": rng.uniform(1, 2, 12)})
    rec = pd.DataFrame({"x": np.zeros(4), "g": [0, 1, 0, 1]})
    seen = []

    def spy(*, data_don, **kwargs):
        seen.append(kwargs[name])
        np.testing.assert_array_equal(kwargs[name], data_don["w"])
        return nnd_hotdeck(data_don=data_don, **kwargs)

    monkeypatch.setattr(mi_matching, "nnd_hotdeck", spy)
    kw = {name: don["w"], "don_class": don_class}
    mi_matching.mi_nnd_hotdeck(rec, don, ["x"], m=3, seed=0, **kw)
    assert len(seen) == 3
    assert not np.array_equal(seen[0], seen[1])


def test_mi_random_state_is_one_stream():
    """An integer seeds all m matches once, not each of them alike."""
    don, rec = pd.DataFrame({"x": np.zeros(50)}), pd.DataFrame({"x": np.zeros(30)})
    a, b = (
        mi_matching.mi_nnd_hotdeck(rec, don, ["x"], m=2, seed=0, random_state=1)
        for _ in range(2)
    )
    for i in range(2):
        np.testing.assert_array_equal(a[i]["noad.index"], b[i]["noad.index"])
    stream = np.random.default_rng(1)
    c = mi_matching.mi_nnd_hotdeck(rec, don, ["x"], m=2, seed=0, random_state=stream)
    np.testing.assert_array_equal(a[1]["noad.index"], c[1]["noad.index"])


def test_mi_noise_stops_on_what_it_cannot_use():
    rec, don = pd.DataFrame({"x": [1.0]}), pd.DataFrame({"x": [0.0, 1.0]})
    with pytest.raises(ValueError, match="doesn't use"):
        mi_matching.mi_nnd_hotdeck(rec, don, ["x"], method="noise", don_weights=[1, 2])
    with pytest.raises(ValueError, match="undefined"):
        mi_matching.mi_nnd_hotdeck(rec, don, ["x"], method="noise", dist_fun="cosine")


INT64 = st.integers(-(2**63), 2**63 - 1)


@SETTINGS
@given(
    st.lists(INT64, min_size=1, max_size=6, unique=True),
    st.lists(st.booleans(), min_size=1, max_size=8),
    st.data(),
)
def test_create_fused_donates_values_unchanged(z, matched, data):
    """Large integers survive, whether or not some recipients got no donor."""
    n = len(z)
    don = pd.DataFrame(
        {
            "z": np.array(z, dtype="int64"),
            "flag": np.arange(n) % 2 == 0,
            "cat": pd.Categorical([str(i) for i in range(n)]),
            "day": pd.date_range("2020-01-01", periods=n, tz="UTC"),
        },
        index=pd.date_range("1999-01-01", periods=n),
    )
    rec = pd.DataFrame({"x": range(len(matched))})
    picks = [data.draw(st.integers(0, n - 1)) if m else None for m in matched]
    ids = pd.DataFrame(
        {
            "rec.id": rec.index,
            "don.id": [None if p is None else don.index[p] for p in picks],
        }
    )
    cols = ["z", "flag", "cat", "day"]
    fused = create_fused(rec, don, ids, z_vars=cols, dup_x=True, match_vars=["z"])
    for col, source in [*zip(cols, cols), ("z.don", "z")]:
        for got, pick in zip(fused[col], picks):
            assert pd.isna(got) if pick is None else got == don[source].iloc[pick]
        if all(matched):
            assert fused[col].dtype == don[source].dtype


@pytest.mark.parametrize("label", [None, np.nan, pd.NaT, pd.NA])
def test_create_fused_rejects_missing_labels(label):
    ids = pd.DataFrame({"rec.id": [0], "don.id": [None]})
    named, unnamed = pd.DataFrame({"z": [1]}), pd.DataFrame({"z": [1]}, index=[label])
    with pytest.raises(ValueError, match="data_don's index has missing labels"):
        create_fused(named, unnamed, ids, z_vars=["z"])
    with pytest.raises(ValueError, match="data_rec's index has missing labels"):
        create_fused(unnamed, named, ids, z_vars=["z"])


def test_create_fused_accepts_tuple_labels():
    index = pd.MultiIndex.from_tuples([("a", 1), ("b", 2)])
    don = pd.DataFrame({"x": [0.0, 5.0], "z": [1, 2]}, index=index)
    rec = pd.DataFrame({"x": [5.0, 0.0]}, index=index)
    m = nnd_hotdeck(rec, don, ["x"])
    assert create_fused(rec, don, m["mtc.ids"], z_vars=["z"])["z"].tolist() == [2, 1]
