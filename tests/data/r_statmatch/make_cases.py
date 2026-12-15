"""Write the random inputs that run_statmatch.R and test_r_parity.py share.

Run from this folder: ``python make_cases.py``, then ``run_statmatch.R``.
"""

import numpy as np
import pandas as pd

N_CASES = 24


def main():
    rng = np.random.default_rng(20261215)
    cases, rec, don = [], [], []
    for case in range(N_CASES):
        # Quarter-unit grids have many exact ties; the others have almost none.
        grid = case % 2 == 0
        n_class = int(rng.integers(1, 4))
        n_rec, n_don = rng.integers(n_class, 11, 2)
        for frames, n in ((rec, n_rec), (don, n_don)):
            x = rng.integers(-4, 5, (n, 3)) / 4 if grid else rng.normal(size=(n, 3))
            x = x if grid else (x * [1, 10, 0.1]).round(4)
            # Every class appears in both data sets.
            g = np.r_[np.arange(n_class), rng.integers(0, n_class, n - n_class)]
            frame = pd.DataFrame(x, columns=list("abc")).assign(
                case=case, id=rng.permutation(n) + 100, g=g, w=rng.integers(1, 6, n)
            )
            frames.append(frame)
        per_class = rec[-1].g.value_counts() / don[-1].g.value_counts()
        cap = int(np.ceil(max(per_class.max(), n_rec / n_don)))
        cases.append(
            {
                "case": case,
                "n_vars": int(rng.integers(1, 4)),
                "cap": cap + int(rng.integers(0, 2)),
                "exact": int(rng.integers(1, don[-1].g.value_counts().min() + 1)),
                "k.dist": round(float(rng.uniform(0.2, 2)), 2),
                "span": float(rng.choice([0.2, 0.5, 1.0])),
            }
        )
        don[-1]["z"] = rng.integers(0, 1000, n_don)
    for name, frames in (("rec", rec), ("don", don)):
        frame = pd.concat(frames)
        first = ["case", "id"]
        frame = frame[first + [c for c in frame if c not in first]]
        frame.to_csv(f"{name}.csv", index=False)
    pd.DataFrame(cases).to_csv("cases.csv", index=False)


if __name__ == "__main__":
    main()
