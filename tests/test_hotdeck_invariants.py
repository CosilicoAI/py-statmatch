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
- ``mtc.ids`` holds index labels, so ``create_fused`` gives the same answer
  whatever the index.
"""

import warnings

import numpy as np
import pandas as pd
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from scipy.spatial.distance import cdist

from statmatch import create_fused, nnd_hotdeck, rand_hotdeck
from statmatch.rank_hotdeck import rank_nnd_hotdeck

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
    with pytest.warns(DeprecationWarning, match="w_don"):
        old = nnd_hotdeck(rec, don, ["x"], w_don=[1.0, 2.0, 3.0], standardize=True)
    new = nnd_hotdeck(rec, don, ["x"], don_weights=[1.0, 2.0, 3.0], standardize=True)
    np.testing.assert_array_equal(old["noad.index"], new["noad.index"])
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


def test_constr_alg_alone_caps_donors_at_one_use():
    rec = pd.DataFrame({"x": [0.0, 0.1]})
    don = pd.DataFrame({"x": [0.0, 5.0]})
    out = nnd_hotdeck(rec, don, ["x"], constr_alg="hungarian")
    assert sorted(out["noad.index"].tolist()) == [0, 1]
