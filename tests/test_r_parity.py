"""The hot decks agree with what R's StatMatch returned for the same data.

``data/r_statmatch/`` holds random cases and R's recorded output for them, so
this runs without R. ``run_statmatch.R`` there re-records it.

R draws donors at random among ties, so donors are compared only where one donor
is nearest. Distances, tie counts, donor-subset statistics, constrained totals
and fused values don't depend on the draw, and are always compared.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from statmatch import create_fused, nnd_hotdeck, rand_hotdeck
from statmatch.rank_hotdeck import rank_nnd_hotdeck

DATA = Path(__file__).parent / "data" / "r_statmatch"
CASES = pd.read_csv(DATA / "cases.csv", index_col="case")
REC, DON, R = (pd.read_csv(DATA / f"{name}.csv") for name in ("rec", "don", "r_output"))
CALLS = [tuple(x) for x in R[["call", "by_class"]].drop_duplicates().to_numpy()]
close = dict(rtol=1e-9, atol=1e-12)


def _recorded(call, by_class):
    """Yield each case's inputs with R's rows, in recipient order."""
    rows = R[(R["call"] == call) & (R["by_class"] == by_class)]
    for case, r in rows.groupby("case"):
        rec, don = (f[f["case"] == case].set_index("id") for f in (REC, DON))
        match_vars = list("abc")[: CASES.loc[case, "n_vars"]]
        yield rec, don, match_vars, CASES.loc[case], r.set_index("rec").loc[rec.index]


def test_every_call_was_recorded():
    n = R.groupby(["call", "by_class"])["case"].nunique()
    assert len(n) == 2 * (4 + 4 + 5 + 2) + 1
    mahalanobis = n.index.get_level_values("call").str.contains("Mahalanobis")
    assert (n[~mahalanobis] == len(CASES)).all()
    # R can't solve a class with too few records for a covariance matrix.
    assert (n[mahalanobis] >= len(CASES) / 2).all()


@pytest.mark.parametrize("call, by_class", CALLS)
def test_matches_r(call, by_class):
    kind, _, option = call.partition(" ")
    don_class = "g" if by_class else None
    for rec, don, match_vars, case, r in _recorded(call, by_class):
        if kind == "nnd":
            out = nnd_hotdeck(rec, don, match_vars, don_class, option)
            np.testing.assert_allclose(out["dist.rd"], r["dist"], **close)
            if option != "Mahalanobis":  # rounding decides its near-ties
                np.testing.assert_array_equal(out["noad"], r["noad"])
                one = r["noad"].to_numpy() == 1
                chosen = out["mtc.ids"]["don.id"].to_numpy()
                np.testing.assert_array_equal(chosen[one], r["don"].to_numpy()[one])
        elif kind == "constrained":
            cap = int(case["cap"])
            out = nnd_hotdeck(
                rec, don, match_vars, don_class, option, k=cap, constr_alg="lpsolve"
            )
            np.testing.assert_allclose(out["dist.rd"].sum(), r["dist"].sum(), **close)
            assert out["mtc.ids"]["don.id"].value_counts().max() <= cap
        elif kind == "rand":
            k = {"exact": int(case["exact"])}.get(option, case.get(option))
            out = rand_hotdeck(
                rec, don, match_vars, don_class, cut_don=option, k=k, weight_don="w"
            )
            np.testing.assert_array_equal(out["noad"], r["noad"])
            stats = out["sum.dist"]
            for name in ("min", "max", "cut"):
                np.testing.assert_allclose(stats[name], r[name], **close)
            # R reports the sample standard deviation, py-statmatch the
            # population one (see docs/methodology.md).
            sizes = don["g"].value_counts().reindex(rec["g"]).to_numpy()
            n = sizes if by_class else np.full(len(rec), len(don))
            many = n > 1
            sample_sd = stats["sd"].to_numpy()[many] * np.sqrt(n[many] / (n[many] - 1))
            np.testing.assert_allclose(sample_sd, r["sd"].to_numpy()[many], **close)
        elif kind == "rank":
            w = "w" if option == "weighted" else None
            out = rank_nnd_hotdeck(
                rec, don, "a", don_class=don_class, weight_rec=w, weight_don=w
            )
            np.testing.assert_allclose(out["dist.rd"], r["dist"], **close)
            np.testing.assert_array_equal(out["noad"], r["noad"])
        else:
            ids = pd.DataFrame({"rec.id": r.index, "don.id": r["don"].to_numpy()})
            fused = create_fused(rec, don, ids, ["z"], True, match_vars)
            np.testing.assert_array_equal(fused["z"], r["dist"])
            np.testing.assert_allclose(fused["a.don"], r["min"], **close)
