"""The 0.1.0 settings reproduce py-statmatch at the imputation paper's pin.

``tests/data/legacy_nnd_hotdeck_094a242.json`` holds ``nnd_hotdeck`` outputs
recorded from commit 094a242 (tag ``imputation-paper-baseline``) by
``tests/data/make_legacy_nnd_hotdeck_fixture.py``. Called with
``tie_break="first", standardize="if_weighted"``, the current code must give
the same donor for every recipient and the same distance.

One group is checked more loosely: constrained matching on discrete data with
unequal weights. Many assignments then share the least total distance, and
rounding in the standardized distances decides which one the solver returns, so
it can differ between platforms (it does on Linux CI). For these cases the test
checks the total distance and the cap. In every case it recomputes each
distance from the donor chosen.

0.1.0 treated some calls differently on purpose or by mistake, and the legacy
settings don't restore those. ``EXCEPTIONS`` records what 094a242 returned for
them, next to what the current code does.
"""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.spatial.distance import cdist

from statmatch import nnd_hotdeck
from statmatch.nnd_hotdeck import _weighted_standardize

DATA = Path(__file__).parent / "data"
FIXTURE = json.loads((DATA / "legacy_nnd_hotdeck_094a242.json").read_text())

_spec = importlib.util.spec_from_file_location(
    "make_legacy_nnd_hotdeck_fixture", DATA / "make_legacy_nnd_hotdeck_fixture.py"
)
_maker = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_maker)


def _case_id(case):
    kind = "discrete" if case["discrete"] else "continuous"
    con = "constrained" if case["constrained"] else "nearest"
    return f"seed{case['seed']}-{kind}-{case['weights']}-{con}"


@pytest.mark.parametrize("case", FIXTURE["cases"], ids=_case_id)
def test_legacy_settings_reproduce_094a242(case):
    rec, don, w = _maker.legacy_data(case["seed"], case["discrete"])
    kw = _maker.legacy_kwargs(don, w, case["weights"], case["constrained"])
    out = nnd_hotdeck(
        rec, don, ["a", "b"], tie_break="first", standardize="if_weighted", **kw
    )
    # Each reported distance is the one to the donor reported with it.
    x_rec, x_don = rec.to_numpy(), don.to_numpy()
    if case["weights"] == "unequal":
        x_rec, x_don = _weighted_standardize(x_rec, x_don, np.ones(len(rec)), w)
    costs = cdist(x_rec, x_don)[np.arange(len(rec)), out["noad.index"]]
    np.testing.assert_allclose(out["dist.rd"], costs, rtol=1e-12, atol=0)

    platform_dependent = (
        case["constrained"] and case["discrete"] and case["weights"] == "unequal"
    )
    if not platform_dependent:
        np.testing.assert_array_equal(out["noad.index"], case["donor_index"])
        np.testing.assert_allclose(out["dist.rd"], case["dist"], rtol=1e-12, atol=0)
        return
    np.testing.assert_allclose(
        out["dist.rd"].sum(), np.sum(case["dist"]), rtol=1e-9, atol=0
    )
    uses = np.bincount(out["noad.index"], minlength=len(don))
    assert uses.max() <= kw["k"]


def test_fixture_has_ties_and_both_scalings():
    """The fixture exercises the two 0.1.0 defaults the paper reports."""
    cases = FIXTURE["cases"]
    assert len(cases) == 36
    assert {c["weights"] for c in cases} == {None, "equal", "unequal"}
    # Discrete cases put several donors at the same distance, so the
    # first-donor rule is what the fixture pins down.
    rec, don, _ = _maker.legacy_data(0, True)
    out = nnd_hotdeck(rec, don, ["a", "b"], tie_break="first")
    assert (out["noad"] > 1).all()


def test_new_defaults_differ_from_legacy_on_ties():
    """The 0.2.0 defaults (random ties) move donors where 0.1.0 had ties."""
    case = next(
        c
        for c in FIXTURE["cases"]
        if c["discrete"] and c["weights"] is None and not c["constrained"]
    )
    rec, don, _ = _maker.legacy_data(case["seed"], case["discrete"])
    out = nnd_hotdeck(rec, don, ["a", "b"], random_state=0)
    assert not np.array_equal(out["noad.index"], case["donor_index"])
    np.testing.assert_allclose(out["dist.rd"], case["dist"])


LEGACY = dict(tie_break="first", standardize="if_weighted")
NAN = float("nan")


def _x(values, dtype=float, **columns):
    return pd.DataFrame({"x": np.array(values, dtype=dtype), **columns})


# id: (recipients, donors, arguments, (donors, distances) that 094a242 returned,
#      (donors, distances) now, or the error now)
EXCEPTIONS = {
    "cap within donation classes": (
        _x([0, 0.1], g=1),
        _x([0, 5], g=1),
        dict(don_class="g", k=1, constr_alg="hungarian"),
        ([0, 0], [0, 0.1]),
        ([0, 1], [0, 4.9]),
    ),
    "constr_alg without k": (
        _x([0, 0.1]),
        _x([0, 5]),
        dict(constr_alg="hungarian"),
        ([0, 0], [0, 0.1]),
        ([0, 1], [0, 4.9]),
    ),
    "w_don": (
        _x([0, 9]),
        _x([1, 5, 30]),
        dict(w_don=[1, 50, 1]),
        ([0, 1], [1, 4]),
        ([0, 1], [0.28292810833030435, 1.1317124333212174]),
    ),
    "missing float32": (
        _x([NAN], "f4"),
        _x([0.1, 0.2], "f4"),
        {},
        ([1], [0.04999999701976776]),
        ([0], [0.05000000074505806]),
    ),
    "undefined distance": (
        _x([1]),
        _x([0, 1]),
        dict(dist_fun="cosine"),
        ([0], [NAN]),
        ([1], [0]),
    ),
    "unknown metric": (
        _x([0]),
        _x([0, 1]),
        dict(dist_fun="euclidian"),
        ([0], [0]),
        "dist_fun must be one of",
    ),
    "unknown algorithm": (
        _x([4, -5]),
        _x([0, 10]),
        dict(k=1, constr_alg="Hungarina"),
        ([0, 1], [4, 15]),
        "constr_alg must be one of",
    ),
}


@pytest.mark.parametrize("name", EXCEPTIONS)
@pytest.mark.filterwarnings("ignore:Missing values", "ignore:w_don is deprecated")
def test_documented_exceptions_to_the_legacy_settings(name):
    rec, don, kwargs, pinned, now = EXCEPTIONS[name]
    if isinstance(now, str):
        with pytest.raises(ValueError, match=now):
            nnd_hotdeck(rec, don, ["x"], **LEGACY, **kwargs)
        return
    out = nnd_hotdeck(rec, don, ["x"], **LEGACY, **kwargs)
    assert out["noad.index"].tolist() == now[0]
    np.testing.assert_allclose(out["dist.rd"], now[1], rtol=1e-9)
    assert not (
        now[0] == pinned[0] and np.allclose(out["dist.rd"], pinned[1], equal_nan=True)
    )
