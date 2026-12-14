"""Implementation of NND.hotdeck (Nearest Neighbor Distance Hot Deck) matching."""

import warnings
from typing import Dict, List, Optional, Union

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from statmatch._random import RandomState, resolve_rng

_TIE_BREAKS = ("random", "first")
_STANDARDIZE = (True, False, "if_weighted")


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
        "minimax" (or "chebyshev") or "cosine". R's StatMatch defaults to
        Manhattan.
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
        Algorithm for constrained matching: "hungarian" or "lpsolve". Both
        solve the same assignment exactly, with each donor available ``k``
        times. (R's StatMatch honours ``k`` only with lpSolve; its Hungarian
        route uses each donor once.)
    rec_weights : Optional[Union[np.ndarray, List[float]]], default=None
        Survey weights for recipient units. Used only when the matching
        variables are standardized (see ``standardize``).
    don_weights : Optional[Union[np.ndarray, List[float]]], default=None
        Survey weights for donor units. With ``tie_break="random"``, a donor
        is drawn among those at the smallest distance with probability
        proportional to its weight (as R's ``RANDwNND.hotdeck`` does with
        ``cut.don = "min"`` and ``weight.don``). In constrained matching,
        higher-weight donors win exact ties. Also used when the matching
        variables are standardized. The donor at the smallest distance is
        never passed over for a closer-weighted one: weights only choose
        among donors at the same distance.
    tie_break : {"random", "first"}, default="random"
        How to choose among donors at the same smallest distance
        (unconstrained matching only). "random" draws one, as R's
        ``NND.hotdeck`` does, weighted by ``don_weights`` when given.
        "first" takes the first in donor order, as py-statmatch 0.1.0 did.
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
    0.1.0 (commit 094a242, tag ``imputation-paper-baseline``) except within
    donation classes, where 0.1.0 ignored the cap ``k`` and standardized each
    recipient's class separately. Constrained matching reaches the same
    optimal total distance; where several assignments share it, the donors
    chosen can differ by platform.
    """
    # Validate inputs
    if not all(var in data_rec.columns for var in match_vars):
        missing = [var for var in match_vars if var not in data_rec.columns]
        raise ValueError(f"Match variables {missing} not found in recipient data")

    if not all(var in data_don.columns for var in match_vars):
        missing = [var for var in match_vars if var not in data_don.columns]
        raise ValueError(f"Match variables {missing} not found in donor data")

    if don_class and don_class not in data_rec.columns:
        raise ValueError(
            f"Donation class variable '{don_class}' not found in recipient data"
        )

    if don_class and don_class not in data_don.columns:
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

    don_weights = _merge_legacy_weights(don_weights, w_don, "don_weights", "w_don")
    rec_weights = _merge_legacy_weights(rec_weights, w_rec, "rec_weights", "w_rec")

    constrained = constr_alg is not None
    if constrained and k is None:
        k = 1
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
            local, local_dist = _constrained_matching(
                dist_matrix, k, constr_alg, don_weights[don_idx]
            )
        else:
            local, local_dist, local_noad = _nearest(
                dist_matrix, tie_break, don_weights[don_idx], rng
            )
            noad[rec_idx] = local_noad
        donor_indices[rec_idx] = don_idx[local]
        distances[rec_idx] = local_dist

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
    rec_data = np.where(np.isnan(rec_data), col_means, rec_data)
    don_data = np.where(np.isnan(don_data), col_means, don_data)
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
    if not don_class:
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
    if name == "manhattan":
        return cdist(rec_data, don_data, metric="cityblock")
    if name in ("euclidean", "chebyshev", "cosine"):
        return cdist(rec_data, don_data, metric=name)
    if name == "minimax":
        return cdist(rec_data, don_data, metric="chebyshev")
    if name == "mahalanobis":
        combined_data = np.vstack([rec_data, don_data])
        cov_matrix = np.atleast_2d(np.cov(combined_data.T))
        # Add small value to diagonal for numerical stability
        cov_matrix += np.eye(cov_matrix.shape[0]) * 1e-6
        inv_cov = np.linalg.inv(cov_matrix)
        return cdist(rec_data, don_data, metric="mahalanobis", VI=inv_cov)
    # Default to Euclidean
    return cdist(rec_data, don_data, metric="euclidean")


def _nearest(dist_matrix, tie_break, don_weights, rng):
    """Nearest donor per recipient, breaking ties as ``tie_break`` says."""
    n_rec = dist_matrix.shape[0]
    donor_indices = np.argmin(dist_matrix, axis=1)
    min_dist = dist_matrix[np.arange(n_rec), donor_indices]
    is_min = dist_matrix == min_dist[:, None]
    noad = is_min.sum(axis=1)

    if tie_break == "random":
        for i in np.flatnonzero(noad > 1):
            tied = np.flatnonzero(is_min[i])
            w = don_weights[tied]
            p = w / w.sum() if w.sum() > 0 else None
            donor_indices[i] = rng.choice(tied, p=p)

    distances = dist_matrix[np.arange(n_rec), donor_indices]
    return donor_indices, distances, noad


def _find_matches(
    rec_data: np.ndarray,
    don_data: np.ndarray,
    dist_fun: str,
    k: Optional[int] = None,
    constr_alg: Optional[str] = None,
    rec_weights: Optional[np.ndarray] = None,
    don_weights: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Find matches as py-statmatch 0.1.0 did (first donor among ties).

    Kept for callers of the private 0.1.0 helper. It standardizes when the
    weights are not uniform and takes the first donor among ties.
    """
    n_rec, n_don = rec_data.shape[0], don_data.shape[0]
    rec_weights = _weight_vector(rec_weights, n_rec, "rec_weights")
    don_weights = _weight_vector(don_weights, n_don, "don_weights")
    rec_data, don_data = _fill_missing(rec_data, don_data)
    if _use_standardization("if_weighted", rec_weights, don_weights):
        rec_data, don_data = _weighted_standardize(
            rec_data, don_data, rec_weights, don_weights
        )
    dist_matrix = _distance_matrix(rec_data, don_data, dist_fun)
    if k is not None and constr_alg is not None:
        return _constrained_matching(dist_matrix, k, constr_alg, don_weights)
    donor_indices, distances, _ = _nearest(dist_matrix, "first", don_weights, None)
    return donor_indices, distances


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
    dist_matrix: np.ndarray,
    k: int,
    algorithm: str,
    don_weights: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Perform constrained matching where each donor is used at most k times.

    Parameters
    ----------
    dist_matrix : np.ndarray
        Distance matrix (n_rec x n_don).
    k : int
        Maximum times each donor can be used.
    algorithm : str
        Algorithm to use ('lpsolve' or 'hungarian').
    don_weights : Optional[np.ndarray]
        Donor weights. Higher-weight donors are preferred when distances
        are equal.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        Donor indices and distances for each recipient.
    """
    n_rec, n_don = dist_matrix.shape

    if don_weights is None:
        don_weights = np.ones(n_don)

    if algorithm.lower() in ["lpsolve", "hungarian"]:
        # Create expanded distance matrix
        # Each donor appears k times
        expanded_dist = np.tile(dist_matrix, (1, k))

        # Apply small penalty for low-weight donors to break ties
        # Normalize weights and create a small preference factor
        normalized_weights = don_weights / np.max(don_weights)
        # High weight -> small penalty (preferred), low weight -> larger penalty
        weight_penalty = (1 - normalized_weights) * 1e-10
        expanded_penalty = np.tile(weight_penalty, k)
        expanded_dist = expanded_dist + expanded_penalty

        # Use Hungarian algorithm for assignment
        row_ind, col_ind = linear_sum_assignment(expanded_dist)

        # Convert column indices back to original donor indices
        donor_indices = np.empty(n_rec, dtype=int)
        donor_indices[row_ind] = col_ind % n_don

        # Get corresponding distances (without the weight penalty)
        distances = dist_matrix[np.arange(n_rec), donor_indices]
    else:
        # Fallback to greedy algorithm with weighted tie-breaking
        donor_indices = np.zeros(n_rec, dtype=int)
        distances = np.zeros(n_rec)
        donor_usage = np.zeros(n_don, dtype=int)

        # Sort recipients by their minimum distance to any donor
        min_dists = np.min(dist_matrix, axis=1)
        rec_order = np.argsort(min_dists)

        for rec_idx in rec_order:
            # Find donors that haven't exceeded usage limit
            available_donors = donor_usage < k

            if not np.any(available_donors):
                raise ValueError("Not enough donor capacity for all recipients")

            # Find nearest available donor
            available_dists = dist_matrix[rec_idx].copy()
            available_dists[~available_donors] = np.inf

            # For tie-breaking, prefer donors with higher weights
            min_dist = np.min(available_dists)
            is_tied = np.isclose(available_dists, min_dist)

            if np.sum(is_tied) > 1:
                # Multiple donors at same distance - prefer higher weight
                tied_weights = np.where(is_tied, don_weights, -np.inf)
                best_donor = np.argmax(tied_weights)
            else:
                best_donor = np.argmin(available_dists)

            donor_indices[rec_idx] = best_donor
            distances[rec_idx] = dist_matrix[rec_idx, best_donor]
            donor_usage[best_donor] += 1

    return donor_indices, distances
