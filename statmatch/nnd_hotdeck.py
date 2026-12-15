"""Implementation of NND.hotdeck (Nearest Neighbor Distance Hot Deck) matching."""

import math
import operator
import warnings
from typing import Dict, List, Optional, Union

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from statmatch._random import RandomState, resolve_rng

_TIE_BREAKS = ("random", "first")
_STANDARDIZE = (True, False, "if_weighted")
_CONSTR_ALGS = ("hungarian", "lpsolve")
_METRICS = {
    "euclidean": "euclidean",
    "manhattan": "cityblock",
    "minimax": "chebyshev",
    "chebyshev": "chebyshev",
    "cosine": "cosine",
    "mahalanobis": "mahalanobis",
}


def nnd_hotdeck(
    data_rec: pd.DataFrame,
    data_don: pd.DataFrame,
    match_vars: List[str],
    don_class: Optional[str] = None,
    dist_fun: str = "euclidean",
    cut_don: Optional[str] = None,
    k: Optional[int] = None,
    w_don: Optional[Union[np.ndarray, List[float]]] = None,
    w_rec: Optional[Union[np.ndarray, List[float]]] = None,
    constr_alg: Optional[str] = None,
    rec_weights: Optional[Union[np.ndarray, List[float]]] = None,
    don_weights: Optional[Union[np.ndarray, List[float]]] = None,
    tie_break: str = "random",
    standardize: Union[bool, str] = False,
    random_state: RandomState = None,
) -> Dict[str, Union[np.ndarray, pd.DataFrame]]:
    """
    Implement the Nearest Neighbor Distance Hot Deck (NND.hotdeck) method.

    Each recipient is matched to the donor at the smallest distance on the
    matching variables, optionally within donation classes, or, with
    ``constr_alg``, to the assignment of least total distance in which no
    donor is used more than ``k`` times.

    Parameters
    ----------
    data_rec : pd.DataFrame
        The recipient data set.
    data_don : pd.DataFrame
        The donor data set.
    match_vars : List[str]
        List of variable names to use for matching.
    don_class : Optional[str], default=None
        Variable name defining donation classes. If specified, each class is
        matched on its own, so recipients only receive donors of their class.
        With ``constr_alg``, the cap ``k`` holds within each class.
    dist_fun : str, default="euclidean"
        Distance function: "euclidean", "manhattan", "mahalanobis",
        "minimax" (or "chebyshev") or "cosine", in any case. R's StatMatch
        defaults to Manhattan. A donor whose distance is undefined (NaN, such
        as the cosine distance to an all-zero record) is never chosen.
    cut_don : None
        Not implemented in ``nnd_hotdeck``; passing a value raises
        ``NotImplementedError``. ``rand_hotdeck`` implements donor cuts.
    k : Optional[int], default=None
        Maximum number of times each donor can be used, for constrained
        matching. Defaults to 1 when ``constr_alg`` is given. Ignored, with a
        warning, when ``constr_alg`` is not given.
    w_don, w_rec : deprecated
        Former names of ``don_weights`` and ``rec_weights``.
    constr_alg : Optional[str], default=None
        Algorithm for constrained matching: "hungarian" or "lpsolve", in any
        case. Both names run the same exact solver (SciPy's
        ``linear_sum_assignment``) with each donor available ``k`` times.
        (R's StatMatch honours ``k`` only with lpSolve; its Hungarian route
        uses each donor once.)
    rec_weights : Optional[Union[np.ndarray, List[float]]], default=None
        Survey weights for recipient units. Used only when the matching
        variables are standardized (see ``standardize``).
    don_weights : Optional[Union[np.ndarray, List[float]]], default=None
        Survey weights for donor units, finite and not negative. They choose
        among equally good matches and never buy a worse one. Without
        ``constr_alg``, a donor is drawn among those at the smallest distance
        with probability proportional to its weight (as R's
        ``RANDwNND.hotdeck`` does with ``cut.don = "min"`` and
        ``weight.don``). With ``constr_alg``, among the assignments of least
        total distance, one that uses higher-weight donors is preferred. Also
        used when the matching variables are standardized.
    tie_break : {"random", "first"}, default="random"
        How to choose among donors at the same smallest distance. "random"
        draws one, as R's ``NND.hotdeck`` does, weighted by ``don_weights``
        when given. "first" takes the first in donor order, as py-statmatch
        0.1.0 did. With ``constr_alg`` nothing is drawn, and "first" only
        restores 0.1.0's weight penalty, which adds up to 1e-10 to each
        distance and so can pass over a donor closer by less than that.
    standardize : {False, True, "if_weighted"}, default=False
        Whether to standardize the matching variables before computing
        distances, by their pooled (recipient and donor) means and standard
        deviations, weighted by ``rec_weights`` and ``don_weights`` when
        given. ``False`` matches on the variables as given, as R's
        StatMatch does. ``"if_weighted"`` reproduces py-statmatch 0.1.0,
        which standardized only when some weight differed from the others.
    random_state : None, int, np.random.Generator or np.random.RandomState
        Source of randomness for ``tie_break="random"``. ``None`` uses
        NumPy's global generator, so ``np.random.seed`` applies.

    Returns
    -------
    Dict[str, Union[np.ndarray, pd.DataFrame]]
        Dictionary containing:
        - 'mtc.ids': DataFrame with recipient and donor index labels
        - 'noad.index': Array of donor positions (0-based) for each recipient
        - 'dist.rd': Array of distances between matched recipients and donors
        - 'noad': Number of donors at the smallest distance for each
          recipient (unconstrained matching only, as in R)

    Notes
    -----
    ``tie_break="first", standardize="if_weighted"`` reproduces py-statmatch
    0.1.0 (commit 094a242, tag ``imputation-paper-baseline``) for calls that
    0.1.0 handled as documented. "Reproducing py-statmatch 0.1.0" in
    ``docs/methodology.md`` lists the calls that differ.
    """
    # Validate inputs
    if len(match_vars) == 0:
        raise ValueError("match_vars must name at least one variable")

    if not all(var in data_rec.columns for var in match_vars):
        missing = [var for var in match_vars if var not in data_rec.columns]
        raise ValueError(f"Match variables {missing} not found in recipient data")

    if not all(var in data_don.columns for var in match_vars):
        missing = [var for var in match_vars if var not in data_don.columns]
        raise ValueError(f"Match variables {missing} not found in donor data")

    if don_class is not None and don_class not in data_rec.columns:
        raise ValueError(
            f"Donation class variable '{don_class}' not found in recipient data"
        )

    if don_class is not None and don_class not in data_don.columns:
        raise ValueError(
            f"Donation class variable '{don_class}' not found in donor data"
        )

    if cut_don is not None:
        raise NotImplementedError(
            "cut_don is not implemented in nnd_hotdeck; use rand_hotdeck for "
            "donor cuts."
        )

    if tie_break not in _TIE_BREAKS:
        raise ValueError(f"tie_break must be one of {_TIE_BREAKS}, got {tie_break!r}")

    if not (isinstance(standardize, (bool, np.bool_)) or standardize == "if_weighted"):
        raise ValueError(
            f"standardize must be one of {_STANDARDIZE}, got {standardize!r}"
        )

    if constr_alg is not None and constr_alg.lower() not in _CONSTR_ALGS:
        raise ValueError(
            f"constr_alg must be one of {_CONSTR_ALGS}, got {constr_alg!r}"
        )

    don_weights = _merge_legacy_weights(don_weights, w_don, "don_weights", "w_don")
    rec_weights = _merge_legacy_weights(rec_weights, w_rec, "rec_weights", "w_rec")

    constrained = constr_alg is not None
    if constrained:
        k = 1 if k is None else operator.index(k)
        if k < 1:
            raise ValueError(f"k must be at least 1, got {k}")
    if not constrained and k is not None:
        warnings.warn(
            "k is ignored without constr_alg; pass constr_alg to cap donor use.",
            UserWarning,
            stacklevel=2,
        )

    n_rec = len(data_rec)
    n_don = len(data_don)

    rec_weights = _weight_vector(rec_weights, n_rec, "rec_weights")
    don_weights = _weight_vector(don_weights, n_don, "don_weights")

    rec_data = data_rec[match_vars].to_numpy(dtype=float)
    don_data = data_don[match_vars].to_numpy(dtype=float)
    rec_data, don_data = _fill_missing(rec_data, don_data)

    if _use_standardization(standardize, rec_weights, don_weights):
        rec_data, don_data = _weighted_standardize(
            rec_data, don_data, rec_weights, don_weights
        )

    rng = resolve_rng(random_state) if tie_break == "random" else None

    donor_indices = np.zeros(n_rec, dtype=int)
    distances = np.zeros(n_rec)
    noad = np.zeros(n_rec, dtype=int)

    for rec_idx, don_idx in _blocks(data_rec, data_don, don_class):
        dist_matrix = _distance_matrix(rec_data[rec_idx], don_data[don_idx], dist_fun)
        if constrained:
            if len(rec_idx) > k * len(don_idx):
                where = "" if don_class is None else " in a donation class"
                raise ValueError(
                    f"Not enough donor capacity{where}: {len(rec_idx)} recipients "
                    f"but {len(don_idx)} donors used at most k={k} times each."
                )
            local = _constrained_matching(
                dist_matrix, k, don_weights[don_idx], tie_break
            )
        else:
            local, noad[rec_idx] = _nearest(
                dist_matrix, tie_break, don_weights[don_idx], rng
            )
        donor_indices[rec_idx] = don_idx[local]
        distances[rec_idx] = dist_matrix[np.arange(len(rec_idx)), local]

    mtc_ids = pd.DataFrame(
        {"rec.id": data_rec.index, "don.id": data_don.index[donor_indices]}
    )

    results = {
        "mtc.ids": mtc_ids,
        "noad.index": donor_indices,
        "dist.rd": distances,
    }
    if not constrained:
        results["noad"] = noad

    return results


def _merge_legacy_weights(new, old, new_name, old_name):
    """Map a deprecated weight argument onto its current name."""
    if old is None:
        return new
    if new is not None:
        raise ValueError(f"Pass {new_name} or {old_name}, not both.")
    warnings.warn(
        f"{old_name} is deprecated; use {new_name}.",
        DeprecationWarning,
        stacklevel=3,
    )
    return old


def _weight_vector(weights, n, name) -> np.ndarray:
    """Weights as a float vector of length n (ones when not given)."""
    if weights is None:
        return np.ones(n)
    weights = np.asarray(weights, dtype=float)
    if weights.shape != (n,):
        raise ValueError(f"{name} has length {weights.size}, expected {n}")
    if not (np.isfinite(weights).all() and (weights >= 0).all()):
        raise ValueError(f"{name} must be finite and not negative")
    return weights


def _fill_missing(rec_data, don_data):
    """Replace missing matching values with pooled column means, with a warning."""
    if not (np.isnan(rec_data).any() or np.isnan(don_data).any()):
        return rec_data, don_data
    warnings.warn(
        "Missing values in the matching variables were replaced by pooled "
        "column means. R's StatMatch stops on missing distances instead.",
        UserWarning,
        stacklevel=3,
    )
    col_means = np.nanmean(np.vstack([rec_data, don_data]), axis=0)
    # Fill row-major copies, as 0.1.0 did: the memory order sets how NumPy
    # rounds the sums in _weighted_standardize, which can decide near-ties.
    rec_data, don_data = rec_data.copy(), don_data.copy()
    for data in (rec_data, don_data):
        rows, cols = np.nonzero(np.isnan(data))
        data[rows, cols] = col_means[cols]
    return rec_data, don_data


def _use_standardization(standardize, rec_weights, don_weights) -> bool:
    """Whether to standardize, given the ``standardize`` option."""
    if isinstance(standardize, str):  # "if_weighted", as in 0.1.0
        return not np.allclose(rec_weights, rec_weights[0]) or not np.allclose(
            don_weights, don_weights[0]
        )
    return bool(standardize)


def _blocks(data_rec, data_don, don_class):
    """Yield (recipient positions, donor positions) for each matching block."""
    if don_class is None:
        yield np.arange(len(data_rec)), np.arange(len(data_don))
        return
    rec_classes = data_rec[don_class].to_numpy()
    don_classes = data_don[don_class].to_numpy()
    for cls in pd.unique(rec_classes):
        rec_idx = np.flatnonzero(rec_classes == cls)
        don_idx = np.flatnonzero(don_classes == cls)
        if don_idx.size == 0:
            raise ValueError(f"No donors found for class '{cls}'")
        yield rec_idx, don_idx


def _distance_matrix(rec_data, don_data, dist_fun) -> np.ndarray:
    """Distances between every recipient (rows) and donor (columns)."""
    name = dist_fun.lower()
    if name not in _METRICS:
        raise ValueError(f"dist_fun must be one of {tuple(_METRICS)}, got {dist_fun!r}")
    if name == "mahalanobis":
        inv_cov = _inverse_covariance(np.vstack([rec_data, don_data]))
        dist = cdist(rec_data, don_data, metric="mahalanobis", VI=inv_cov)
        # Between complete records, NaN is a square rounded to just below zero.
        complete = np.logical_and.outer(
            np.isfinite(rec_data).all(axis=1), np.isfinite(don_data).all(axis=1)
        )
        dist[complete & np.isnan(dist) & np.isfinite(inv_cov).all()] = 0
        return dist
    return cdist(rec_data, don_data, metric=_METRICS[name])


def _inverse_covariance(data) -> np.ndarray:
    """
    Inverse covariance matrix of the columns of ``data``.

    Inverts the correlation matrix and scales back, so a variable's units don't
    matter. Constant and collinear variables, where R stops, get the
    pseudo-inverse: they add nothing to distances between records in ``data``.
    """
    cov = np.atleast_2d(np.cov(data.T))
    if not np.isfinite(cov).all():
        return np.full_like(cov, np.nan)
    sd = np.sqrt(np.diag(cov))
    sd[np.ptp(data, axis=0) == 0] = 1
    scale = np.outer(sd, sd)
    return np.linalg.pinv(cov / scale, rcond=1e-12, hermitian=True) / scale


def _smallest_distances(dist_matrix) -> np.ndarray:
    """Each recipient's smallest distance, over donors where it is defined."""
    smallest = np.fmin.reduce(dist_matrix, axis=1)  # NaN only if all are NaN
    undefined = np.flatnonzero(np.isnan(smallest))
    if undefined.size:
        raise ValueError(
            f"{undefined.size} recipients have no donor at a defined distance "
            f"(first position in the block: {undefined[0]})."
        )
    return smallest


def _nearest(dist_matrix, tie_break, don_weights, rng):
    """Nearest donor per recipient, breaking ties as ``tie_break`` says."""
    # NaN equals nothing, so a donor at an undefined distance is never taken.
    is_min = dist_matrix == _smallest_distances(dist_matrix)[:, None]
    donor_indices = is_min.argmax(axis=1)  # the first donor at the minimum
    noad = is_min.sum(axis=1)

    if tie_break == "random":
        for i in np.flatnonzero(noad > 1):
            tied = np.flatnonzero(is_min[i])
            w = don_weights[tied]
            p = w / w.sum() if w.sum() > 0 else None
            donor_indices[i] = rng.choice(tied, p=p)

    return donor_indices, noad


def _weighted_standardize(
    rec_data: np.ndarray,
    don_data: np.ndarray,
    rec_weights: np.ndarray,
    don_weights: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Standardize data using weighted means and standard deviations.

    Parameters
    ----------
    rec_data : np.ndarray
        Recipient data matrix.
    don_data : np.ndarray
        Donor data matrix.
    rec_weights : np.ndarray
        Weights for recipients.
    don_weights : np.ndarray
        Weights for donors.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        Standardized recipient and donor data.
    """
    # Compute pooled weighted mean and std
    total_weight = np.sum(rec_weights) + np.sum(don_weights)

    weighted_sum_rec = np.sum(rec_data * rec_weights[:, np.newaxis], axis=0)
    weighted_sum_don = np.sum(don_data * don_weights[:, np.newaxis], axis=0)
    weighted_mean = (weighted_sum_rec + weighted_sum_don) / total_weight

    # Compute weighted variance
    dev_rec = rec_data - weighted_mean
    dev_don = don_data - weighted_mean
    weighted_sq_dev_rec = np.sum(dev_rec**2 * rec_weights[:, np.newaxis], axis=0)
    weighted_sq_dev_don = np.sum(dev_don**2 * don_weights[:, np.newaxis], axis=0)
    weighted_var = (weighted_sq_dev_rec + weighted_sq_dev_don) / total_weight
    weighted_std = np.sqrt(weighted_var)

    # Avoid division by zero
    weighted_std = np.where(weighted_std == 0, 1.0, weighted_std)

    # Standardize
    rec_data_std = (rec_data - weighted_mean) / weighted_std
    don_data_std = (don_data - weighted_mean) / weighted_std

    return rec_data_std, don_data_std


def _constrained_matching(
    dist_matrix: np.ndarray, k: int, don_weights: np.ndarray, tie_break: str
) -> np.ndarray:
    """
    Donor of each recipient in the cheapest assignment using donors <= k times.

    Among the assignments of least total distance, prefer the one that uses
    higher-weight donors: each use of a donor is charged a small penalty that
    falls with its weight, and the result stands only if its total distance is
    still the least. If it stands, it also has the lowest total penalty of all
    the least-distance assignments, since any other of them with a lower one
    would have cost less overall. If it doesn't, the penalty was large enough
    to buy a worse match, so try a smaller one.
    """
    _smallest_distances(dist_matrix)  # every recipient needs a usable donor
    cost = np.where(np.isnan(dist_matrix), np.inf, dist_matrix)
    top = don_weights.max()
    penalty = 1 - don_weights / top if top > 0 else np.zeros(len(don_weights))

    if tie_break == "first":  # as 0.1.0: one fixed penalty, unchecked
        return _assign(cost, k, penalty * 1e-10)

    best = _assign(cost, k)
    if not penalty.any():
        return best
    rows = np.arange(len(cost))
    least = math.fsum(cost[rows, best])
    rounding = 4 * np.finfo(float).eps * least
    scale = cost[np.isfinite(cost)].max() or 1.0
    for size in (1e-6, 1e-8, 1e-10, 1e-12):
        preferred = _assign(cost, k, penalty * size * scale)
        if math.fsum(cost[rows, preferred]) <= least + rounding:
            return preferred
    return best


def _assign(cost, k, penalty=0.0) -> np.ndarray:
    """Donor of each recipient in the cheapest assignment, k uses per donor."""
    n_rec, n_don = cost.shape
    try:
        rows, cols = linear_sum_assignment(np.tile(cost + penalty, (1, k)))
    except ValueError as error:
        raise ValueError(
            "No assignment gives every recipient a donor at a defined distance "
            f"with donors used at most k={k} times each."
        ) from error
    donors = np.empty(n_rec, dtype=int)
    donors[rows] = cols % n_don
    return donors
