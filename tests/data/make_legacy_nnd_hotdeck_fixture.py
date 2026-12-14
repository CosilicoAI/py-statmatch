"""Record nnd_hotdeck outputs from py-statmatch at 094a242 (the paper's pin).

Run with py-statmatch installed at commit 094a242 (tag
``imputation-paper-baseline``), from outside the repository so the installed
copy is imported::

    python -I tests/data/make_legacy_nnd_hotdeck_fixture.py \
        tests/data/legacy_nnd_hotdeck_094a242.json

``tests/test_nnd_hotdeck_legacy.py`` checks that the current code, called with
``tie_break="first", standardize="if_weighted"``, reproduces every case; see
that file for the three constrained cases it checks only by optimal total
distance. The fixture was recorded on macOS with numpy 2.5.5 and scipy 1.18.1.
"""

import json
import sys

import numpy as np
import pandas as pd


def legacy_data(seed, discrete, n_rec=60, n_don=40):
    """The recipient, donor and weight data behind one fixture case."""
    rng = np.random.default_rng(seed)
    if discrete:
        don = pd.DataFrame(
            {"a": rng.integers(0, 3, n_don), "b": rng.integers(0, 2, n_don)}
        ).astype(float)
        rec = pd.DataFrame(
            {"a": rng.integers(0, 3, n_rec), "b": rng.integers(0, 2, n_rec)}
        ).astype(float)
    else:
        don = pd.DataFrame(
            {
                "a": rng.normal(5e4, 2e4, n_don),
                "b": rng.integers(0, 11, n_don).astype(float),
            }
        )
        rec = pd.DataFrame(
            {
                "a": rng.normal(5e4, 2e4, n_rec),
                "b": rng.integers(0, 11, n_rec).astype(float),
            }
        )
    w = rng.uniform(0.5, 3.0, n_don)
    return rec, don, w


def legacy_kwargs(don, w, weights, constrained):
    """Keyword arguments for one fixture case."""
    kw = {}
    if weights == "equal":
        kw["don_weights"] = np.ones(len(don))
    elif weights == "unequal":
        kw["don_weights"] = w
    if constrained:
        kw.update(k=2, constr_alg="hungarian")
    return kw


def main(path):
    import statmatch
    from statmatch import nnd_hotdeck

    print("statmatch from", statmatch.__file__)
    cases = []
    for seed in range(3):
        for discrete in (False, True):
            rec, don, w = legacy_data(seed, discrete)
            for weights in (None, "equal", "unequal"):
                for constrained in (False, True):
                    kw = legacy_kwargs(don, w, weights, constrained)
                    out = nnd_hotdeck(rec, don, ["a", "b"], **kw)
                    cases.append(
                        {
                            "seed": seed,
                            "discrete": discrete,
                            "weights": weights,
                            "constrained": constrained,
                            "donor_index": out["noad.index"].tolist(),
                            "dist": [float(x) for x in out["dist.rd"]],
                        }
                    )
    with open(path, "w") as f:
        json.dump(
            {
                "source": "py-statmatch 094a242 (tag imputation-paper-baseline)",
                "cases": cases,
            },
            f,
            indent=0,
        )
    print(len(cases), "cases")


if __name__ == "__main__":
    main(sys.argv[1])
