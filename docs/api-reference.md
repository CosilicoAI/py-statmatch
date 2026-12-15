# API Reference

This page documents all 21 functions in py-statmatch, organized by category.

## Hot Deck Matching

### nnd_hotdeck

Nearest Neighbor Distance Hot Deck matching.

```python
from statmatch import nnd_hotdeck

result = nnd_hotdeck(
    data_rec=recipients,
    data_don=donors,
    match_vars=["age", "income"],
    don_class=None,  # Optional: stratification variable
    dist_fun="euclidean",  # Options: euclidean, manhattan, mahalanobis, minimax, cosine
    k=None,  # Max times each donor can be used (1 if constr_alg is given)
    constr_alg=None,  # 'hungarian' or 'lpsolve' for constrained matching
    don_weights=None,  # Donor weights: weight the draw among tied donors
    tie_break="random",  # 'random' (as R) or 'first' (as 0.1.0)
    standardize=False,  # False (as R), True, or 'if_weighted' (as 0.1.0)
    random_state=None,  # int, numpy Generator, or None for np.random
)
```

**Returns**: Dict with `mtc.ids` (index labels), `noad.index` (donor
positions), `dist.rd`, and `noad` (donors at the smallest distance;
unconstrained matching only)

### rand_hotdeck

Random selection from k-nearest donors (RANDwNND.hotdeck).

```python
from statmatch import rand_hotdeck

result = rand_hotdeck(
    data_rec=recipients,
    data_don=donors,
    match_vars=["age", "income"],
    don_class=None,
    dist_fun="manhattan",
    cut_don="rot",  # Options: 'rot', 'span', 'exact', 'min', 'k.dist'
    weight_don=None,  # Column of donor weights: draw in proportion to them
    random_state=None,  # int, numpy Generator, or None for np.random
)
```

**Returns**: Dict with `mtc.ids` (index labels), `noad.index` (donor
positions, -1 where none), `sum.dist`, `noad`

### rank_nnd_hotdeck

Matching on one variable's empirical distribution function (rankNND.hotdeck).

```python
from statmatch import rank_nnd_hotdeck

result = rank_nnd_hotdeck(
    data_rec=recipients,
    data_don=donors,
    var_rec="income",
    var_don=None,  # Donor variable, if its name differs
    don_class=None,
    weight_rec=None,  # Column of recipient weights
    weight_don=None,  # Column of donor weights
    constrained=False,  # True uses each donor at most once
)
```

**Returns**: Dict with `mtc.ids` (index labels), `noad.index` (donor
positions), `dist.rd`, `noad`

---

## Data Fusion

### create_fused

Create a synthetic fused dataset from matching results.

```python
from statmatch import create_fused

fused = create_fused(
    data_rec=recipients,
    data_don=donors,
    mtc_ids=result["mtc.ids"],
    z_vars=["satisfaction", "rating"],  # Variables to donate
    dup_x=False,  # Include matching vars with '.don' suffix
)
```

**Returns**: DataFrame with recipient data plus donated z variables

---

## Distance Functions

All distance functions return a distance matrix of shape `(n_x, n_y)`.

### gower_dist

Gower's distance for mixed-type data (numeric, categorical, ordered).

```python
from statmatch import gower_dist

dist_matrix = gower_dist(
    data_x=df1,
    data_y=df2,  # Optional, defaults to data_x
    rngs=None,  # Custom ranges for normalization
    kr_corr=True,  # Kaufman-Rousseeuw correction for ordinals
    var_weights=None,  # Variable weights
)
```

### mahalanobis_dist

Mahalanobis distance (covariance-adjusted).

```python
from statmatch import mahalanobis_dist

dist_matrix = mahalanobis_dist(
    data_x=df1,
    data_y=df2,  # Optional
    vc=None,  # Custom covariance matrix
)
```

### maximum_dist

Maximum (L-infinity/Chebyshev) distance.

```python
from statmatch import maximum_dist

dist_matrix = maximum_dist(
    data_x=df1,
    data_y=df2,  # Optional
    rank=False,  # Use rank transformation for scale invariance
)
```

---

## Comparison Functions

### comp_cont

Compare a continuous variable's distribution between two datasets.

```python
from statmatch import comp_cont

result = comp_cont(
    data_a=df_a,
    data_b=df_b,
    xlab_a="income",
    xlab_b=None,  # Name in data_b, if it differs
    w_a="weight",  # Optional column of weights
    w_b="weight",
    ref=False,  # True treats data_b as the reference
)
```

**Returns**: Dict with `summary`, `diff_qs` (quantile differences), `dist_ecdf`
(KS, Kuiper and average distances) and `dist_discr` (distances between the
discretized distributions)

### comp_prop

Compare two distributions of the same categorical variable.

```python
from statmatch import comp_prop

result = comp_prop(
    p1=counts_a,  # Frequencies from sample 1
    p2=counts_b,  # Frequencies from sample 2, or the reference
    n1=1000,  # Sample sizes
    n2=1500,  # Needed unless ref=True
    ref=False,
)
```

**Returns**: Dict with `meas` (total variation, overlap, Bhattacharyya and
Hellinger), `chi_sq` and `p_exp`

### pw_assoc

Association between a categorical response and each categorical predictor.

```python
from statmatch import pw_assoc

result = pw_assoc(
    formula="response ~ x1 + x2",
    data=df,
    weights=None,  # Optional column of weights
    out_df=False,  # True returns a DataFrame
)
```

**Returns**: Dict with Cramer's V, mutual information, Goodman-Kruskal's
lambda and tau, Theil's U, AIC and BIC, for each predictor

---

## Plotting Functions

### plot_bounds

Visualize Frechet bounds for cell probabilities.

```python
from statmatch import plot_bounds

plot_bounds(bounds_result)
```

### plot_cont

Compare continuous distributions visually.

```python
from statmatch import plot_cont

fig = plot_cont(
    data_a=df_a,
    data_b=df_b,
    xlab_a="income",
    type="density",  # or 'hist', 'ecdf', 'qqplot', 'qqshift'
)
```

### plot_tab

Compare categorical distributions visually.

```python
from statmatch import plot_tab

fig = plot_tab(data_a=df_a, data_b=df_b, xlab_a="category")
```

---

## Sample Utilities

### comb_samples

Estimate the joint distribution of Y and Z from two surveys that share X.

```python
from statmatch import comb_samples

result = comb_samples(
    svy_a=survey_a,  # Has X and Y
    svy_b=survey_b,  # Has X and Z
    y_lab="education",
    z_lab="spending",
    x_vars=["sex", "age_group"],
    weight_a="weight",
    weight_b="weight",
    svy_c=None,  # Optional survey with both Y and Z
)
```

**Returns**: Dict with `yz_cia`, plus `yz_est` when `svy_c` is given

### harmonize_x

Calibrate two surveys' weights so their X distributions agree.

```python
from statmatch import harmonize_x

result = harmonize_x(
    svy_a=survey_a,
    svy_b=survey_b,
    x_vars=["sex", "age_group"],
    weight_a="weight",
    weight_b="weight",
)
```

**Returns**: Dict with `weights_a` and `weights_b`

### fact2dummy

Convert factor variables to dummy variables.

```python
from statmatch import fact2dummy

dummies = fact2dummy(data=df[["category1", "category2"]])
```

---

## Mixed Matching

### mixed_mtc

Fit a parametric model for X, Y and Z, then match on it.

```python
from statmatch import mixed_mtc

result = mixed_mtc(
    data_rec=recipients,  # Has X and Y
    data_don=donors,  # Has X and Z
    match_vars=["age", "income"],
    y_rec="satisfaction",
    z_don="rating",
    method="ML",  # or 'MS'
    micro=True,  # Also return the recipients filled with Z
    random_state=None,  # int, numpy Generator, or None for np.random
)
```

**Returns**: Dict with the estimates `mu`, `vc`, `cor` and `res.var`, plus
`filled.rec`, `mtc.ids` and `dist.rd` when `micro=True`

### sel_mtc_by_unc

Choose matching variables by how much they reduce uncertainty about Y and Z.

```python
from statmatch import sel_mtc_by_unc

result = sel_mtc_by_unc(tab_x=table_x, tab_xy=table_xy, tab_xz=table_xz)
```

**Returns**: Dict with `ini.ord`, `list.xs` and `av.df`

---

## Frechet Bounds

### frechet_bounds_cat

Compute Frechet bounds for categorical data.

```python
from statmatch import frechet_bounds_cat

result = frechet_bounds_cat(
    tab_x=table_x,  # X marginal distribution
    tab_xy=table_xy,  # X vs Y contingency table
    tab_xz=table_xz,  # X vs Z contingency table
    print_f="tables",  # 'tables' or 'data.frame'
)
```

**Returns**: Dict with `low.u`, `up.u`, `low.cx`, `up.cx`, `CIA`, `uncertainty`

### fbwidths_by_x

Compute Frechet bounds for all X variable subsets.

```python
from statmatch import fbwidths_by_x

result = fbwidths_by_x(tab_x=table_x, tab_xy=table_xy, tab_xz=table_xz)
```

**Returns**: Dict with `sum.unc` DataFrame summarizing all subsets

### p_bayes

Pseudo-Bayes estimation for sparse contingency tables.

```python
from statmatch import p_bayes

result = p_bayes(
    x=table,
    method="Jeffreys",  # Options: Jeffreys, minimax, invcat, user, m.ind, h.assoc
)
```

**Returns**: Dict with `info`, `prior`, `pseudoB`

---

## R Compatibility

The core functions follow R's StatMatch, except where
[Methodology](methodology.md#differences-from-rs-statmatch) lists a
difference. The comparison tests, which don't run in CI, check that:

- Distances match to 1e-10 tolerance
- Matched donors are identical, or tied at distances equal to a relative 1e-5
- Frechet bounds match within floating-point precision

Run R comparison tests with:
```bash
pytest tests/ -k "against_r" -v
```

Requires `rpy2` and R's `StatMatch` package installed.
