# Methodology

This page documents the statistical methods implemented in py-statmatch and how we validate our implementation against R's StatMatch package.

## R Validation Approach

py-statmatch's core functions follow R's StatMatch, with the differences
listed below.

### Test suite

The test suite has 40 comparison tests against R (named `*against_r*`). They
check:

1. that distance calculations match to 1e-10;
2. that matched donors are the same, or tied at the same distance (compared
   with NumPy's default tolerances, a relative 1e-5);
3. that Frechet bounds match within floating-point precision.

These tests don't run in CI, which doesn't install rpy2. On 14 December 2026,
run locally with rpy2 3.5.17, R 4.3.0 and StatMatch 1.4.1, 19 passed and 21
failed. The failures were mostly rpy2 conversion errors in the tests
themselves. R parity is therefore unverified until they pass.

### Running R Comparison Tests

To run the full R comparison test suite:

```bash
# Prerequisites:
# 1. Install R
# 2. Install rpy2: pip install rpy2
# 3. Install StatMatch in R: install.packages("StatMatch")

# Run comparison tests
pytest tests/ -k "against_r" -v
```

### Handling ties

When several donors are at the same smallest distance from a recipient, R's
`NND.hotdeck` draws one of them at random. `nnd_hotdeck` does the same by
default (`tie_break="random"`), weighting the draw by `don_weights` when they
are given, and `random_state` makes it reproducible. `tie_break="first"`
takes the first tied donor, as py-statmatch 0.1.0 did.

The rule matters when the matching variables are discrete. A recipient then
often has many donors at the smallest distance. Taking the first one reuses a
few donors for every recipient and narrows the donated distribution. In one
example, 300 recipients matched over 3 groups of 100 tied donors: R used 192
distinct donors, and the first-donor rule used 3.

R and Python draw from different random number generators. Under random ties
they choose different donors, at the same distance. The comparison tests
check that the distance matches.

## Differences from R's StatMatch

These are the known differences in the hot-deck functions, found by reading R's
source.

| Behaviour | R's StatMatch (1.4.3) | py-statmatch 0.2.0 |
|---|---|---|
| `nnd_hotdeck` default distance | Manhattan | Euclidean (`dist_fun="manhattan"` for R's) |
| Ties in `nnd_hotdeck` | Random draw | Random draw (`tie_break="random"`), weighted by `don_weights` when given |
| Standardizing matching variables | Never, for Euclidean or Manhattan | Never by default. `standardize=True` always does, weighted by `rec_weights` and `don_weights`; `"if_weighted"` does when either varies |
| Survey weights in `nnd_hotdeck` | None | Choose among tied donors, and among constrained assignments of the same least total distance; also used in standardization |
| Constrained matching, `k` | Honoured with lpSolve; the Hungarian route uses each donor once | Honoured by both names. `"hungarian"` and `"lpsolve"` run the same SciPy assignment solver |
| Missing matching values in `nnd_hotdeck` | Unconstrained matching stops when all of a recipient's distances are missing. With only some missing, the smallest is missing too, and no valid donor is returned | Fills with pooled column means and warns |
| Undefined distances in `nnd_hotdeck` | As for missing values | Never chosen; stops when a recipient has no donor at a defined distance |
| Output order with donation classes | Grouped by class | Original recipient order |
| `noad` in `nnd_hotdeck` | Number of donors at the smallest distance | Same (`noad`); `noad.index` holds the donor positions |
| `sd` in `rand_hotdeck`'s `sum.dist` | Sample standard deviation | Population standard deviation |
| `k` beyond the number of donors in `rand_hotdeck` | Stops with `cut.don="exact"`, or with a `"span"` outside (0, 1] | Uses every donor |
| Ties in `rank_nnd_hotdeck` | Random draw | The i-th recipient takes tied donor i modulo their number |
| Unmatched recipients in `create_fused` | Missing | Missing; integer and boolean variables become pandas' nullable types, so large integers stay exact |

### Reproducing py-statmatch 0.1.0

`nnd_hotdeck(..., tie_break="first", standardize="if_weighted")` reproduces
0.1.0, which standardized the matching variables only when some weight
differed from the others. These calls are the exceptions:

- **With `don_class`.** 0.1.0 matched each recipient on its own, so it ignored
  the cap `k`, and it standardized each recipient's class separately.
- **With `constr_alg` but no `k`.** 0.1.0 ignored `constr_alg` and matched
  without constraints. `k` now defaults to 1.
- **With `w_don`, `w_rec` or `cut_don`.** 0.1.0 ignored all three. The weights
  now act as `don_weights` and `rec_weights`, and `cut_don` raises an error.
- **With Mahalanobis distance.** 0.1.0 rounded the distances differently, which
  can change which donor wins a tie, and it failed on a single matching
  variable.
- **With missing values in float32 columns.** 0.1.0 computed the column means in
  float32.
- **With undefined distances**, such as the cosine distance to an all-zero
  record. 0.1.0 could choose a donor at an undefined distance.
- **With an unknown `dist_fun` or `constr_alg`, empty `match_vars`, or weights
  that are negative or not finite.** These now raise errors. 0.1.0 used Euclidean
  distance or a greedy match without saying so.

Outside these cases, the two versions gave the same donors and distances in
40,000 random calls on one machine (macOS, 15 December 2026).
`tests/test_nnd_hotdeck_legacy.py` checks 36 recorded cases, and records what
0.1.0 did in most of the exceptions.

**Constrained donors can differ between platforms**, in either version, when
weights vary and many records are identical. Many assignments then share the
least total distance, and rounding in the standardized distances decides which
one the solver returns. On Linux CI, three of the 36 recorded cases came back
with other donors at the same total distance. All three were discrete data with
unequal weights. On macOS, changing each distance by one unit in the last place
also moved donors in those cases and left the total unchanged.

## Statistical Matching Theory

### Overview

Statistical matching (also known as data fusion) combines information from multiple datasets that share common variables (X) but have different unique variables (Y and Z). The goal is to create a synthetic dataset containing all variables.

```
Dataset A: [X, Y]     →     Fused: [X, Y, Z]
Dataset B: [X, Z]     →
```

### Conditional Independence Assumption (CIA)

The fundamental assumption in statistical matching is:

> **Y and Z are independent given X**

This means that once we control for the common variables X, knowing Y provides no additional information about Z (and vice versa).

### Frechet Bounds

When CIA doesn't hold, we can compute bounds on the joint distribution P(Y, Z | X) using marginal information:

- **Lower bound**: Maximum possible negative dependence
- **Upper bound**: Maximum possible positive dependence

The `frechet_bounds_cat` function computes these bounds for categorical variables.

## Hot Deck Matching Methods

### Nearest Neighbor Distance (NND)

The `nnd_hotdeck` function finds the nearest donor for each recipient based on distance in the X space:

1. Compute pairwise distances between all recipients and donors
2. For each recipient, select the donor with minimum distance
3. Optionally apply constraints (max uses per donor)

**Distance metrics:**
- Euclidean (default)
- Manhattan (L1)
- Mahalanobis (covariance-adjusted)
- Chebyshev/Minimax (L∞)
- Cosine distance

### Random from k-Nearest (RANDwNND)

The `rand_hotdeck` function adds randomness by:

1. Finding k nearest donors for each recipient
2. Randomly selecting one from this set

This reduces bias from always picking the single nearest neighbor.

### Rank-based NND

The `rank_nnd_hotdeck` function uses ECDF (empirical cumulative distribution function) transformation:

1. Transform each variable to its rank percentile
2. Perform matching in the rank space

This provides better matching when variables have different scales or non-linear relationships.

## Constrained Matching

When donors are scarce or you want to limit reuse:

```python
nnd_hotdeck(..., k=1, constr_alg="hungarian")  # each donor used at most once
nnd_hotdeck(..., k=3, constr_alg="hungarian")  # at most three times
```

This finds the assignment of least total distance in which no donor is used more
than `k` times. `constr_alg="lpsolve"` is accepted for R users and runs the same
exact solver, SciPy's `linear_sum_assignment`.

When several assignments share the least total distance, `don_weights` chooses
among them, in favour of higher-weight donors. It never trades distance for
weight.

## Distance Functions

### Gower Distance

For mixed-type data (numeric, categorical, ordinal):

```python
from statmatch import gower_dist

dist = gower_dist(data_x, data_y, kr_corr=True)
```

The Kaufman-Rousseeuw correction (`kr_corr=True`) improves handling of ordinal variables.

### Mahalanobis Distance

Accounts for variable correlations and scales:

```python
from statmatch import mahalanobis_dist

dist = mahalanobis_dist(data_x, data_y, vc=None)
```

When `vc=None`, the covariance matrix is estimated from the combined data.

## References

1. D'Orazio, M., Di Zio, M., & Scanu, M. (2006). *Statistical Matching: Theory and Practice*. John Wiley & Sons.

2. Rässler, S. (2002). *Statistical Matching: A Frequentist Theory, Practical Applications, and Alternative Bayesian Approaches*. Springer.

3. StatMatch R Package: [CRAN](https://cran.r-project.org/package=StatMatch)
