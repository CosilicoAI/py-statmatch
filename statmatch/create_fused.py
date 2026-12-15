"""Implementation of create.fused for creating matched (synthetic) datasets."""

from typing import List, Optional
import numpy as np
import pandas as pd


def create_fused(
    data_rec: pd.DataFrame,
    data_don: pd.DataFrame,
    mtc_ids: pd.DataFrame,
    z_vars: List[str],
    dup_x: bool = False,
    match_vars: Optional[List[str]] = None,
) -> pd.DataFrame:
    """
    Create a fused (synthetic) dataset from matching results.

    This function creates a synthetic data frame after statistical matching
    of two data sources at the micro level. It "donates" variables from
    the donor dataset to the recipient dataset based on matching IDs.

    Parameters
    ----------
    data_rec : pd.DataFrame
        The recipient data set.
    data_don : pd.DataFrame
        The donor data set.
    mtc_ids : pd.DataFrame
        A DataFrame with two columns: 'rec.id' and 'don.id'.
        Each row contains the ID of a recipient record and the ID of
        its corresponding donor record. This is typically the output
        from nnd_hotdeck or similar matching functions.
    z_vars : List[str]
        Names of variables available only in data_don that should be
        "donated" to data_rec.
    dup_x : bool, default=False
        When True, the values of the matching variables in data_don
        are also "donated" to data_rec. The matching variables are
        renamed with a ".don" suffix to avoid confusion.
    match_vars : Optional[List[str]], default=None
        Names of the matching variables. Required when dup_x=True.

    Returns
    -------
    pd.DataFrame
        The recipient data frame with z_vars filled in from donor records.
        When dup_x=True, also includes the matching variables from donors
        with ".don" suffix.

    Raises
    ------
    ValueError
        If z_vars are not found in donor data.
        If dup_x=True but match_vars is not provided.
        If match_vars are not found in donor data.

    Examples
    --------
    >>> import pandas as pd
    >>> import numpy as np
    >>> from statmatch import nnd_hotdeck, create_fused
    >>>
    >>> # Create sample data
    >>> donor = pd.DataFrame({
    ...     'x1': [1.0, 2.0, 3.0],
    ...     'x2': [4.0, 5.0, 6.0],
    ...     'y': [10, 20, 30]
    ... })
    >>> recipient = pd.DataFrame({
    ...     'x1': [1.5, 2.5],
    ...     'x2': [4.5, 5.5]
    ... })
    >>>
    >>> # Perform matching
    >>> result = nnd_hotdeck(recipient, donor, match_vars=['x1', 'x2'])
    >>>
    >>> # Create fused dataset
    >>> fused = create_fused(recipient, donor, result['mtc.ids'], z_vars=['y'])

    Notes
    -----
    This is a Python port of R's StatMatch::create.fused function.
    See D'Orazio, M., Di Zio, M. and Scanu, M. (2006). Statistical Matching:
    Theory and Practice. Wiley, Chichester.
    """
    # Validate dup_x and match_vars
    if dup_x and match_vars is None:
        raise ValueError("match_vars must be specified when dup_x=True")

    # Validate z_vars exist in donor data
    missing_z = [v for v in z_vars if v not in data_don.columns]
    if missing_z:
        raise ValueError(f"Variables {missing_z} not found in donor data")

    # Validate match_vars exist in donor data if specified
    if match_vars is not None:
        missing_m = [v for v in match_vars if v not in data_don.columns]
        if missing_m:
            raise ValueError(f"Match variables {missing_m} not found in donor data")

    # Start with a copy of the recipient data
    result = data_rec.copy()

    # mtc_ids holds index labels of data_rec and data_don, as in R's
    # StatMatch, where they are row names. Check them before donating, so a
    # table of positions read as labels fails instead of donating wrong rows.
    donor_positions = _donor_positions(data_rec, data_don, mtc_ids)

    # Donate z_vars from donor to recipient (missing where no donor)
    for z_var in z_vars:
        result[z_var] = _donate(data_rec, data_don, donor_positions, z_var)

    # If dup_x is True, also donate the matching variables with ".don" suffix
    if dup_x and match_vars is not None:
        for match_var in match_vars:
            result[f"{match_var}.don"] = _donate(
                data_rec, data_don, donor_positions, match_var
            )

    return result


def _donor_positions(
    data_rec: pd.DataFrame, data_don: pd.DataFrame, mtc_ids: pd.DataFrame
) -> np.ndarray:
    """Donor row position of each recipient (-1 for none), checking the labels."""
    rec_labels = data_rec.index.tolist()
    don_labels = data_don.index.tolist()
    for name, labels in (("data_rec", rec_labels), ("data_don", don_labels)):
        if any(_is_missing(label) for label in labels):
            raise ValueError(
                f"{name}'s index has missing labels, which can't identify a row "
                "(a missing don.id marks a recipient with no donor)"
            )
    position = {label: i for i, label in enumerate(don_labels)}
    if len(position) != len(don_labels):
        raise ValueError("data_don's index must be unique to look up donors")

    rec_ids = mtc_ids["rec.id"].tolist()
    don_ids = mtc_ids["don.id"].tolist()
    rec_id_to_don_id = dict(zip(rec_ids, don_ids))
    if len(rec_id_to_don_id) != len(rec_ids):
        raise ValueError("mtc_ids lists a recipient more than once")

    unmatched = [r for r in rec_labels if r not in rec_id_to_don_id]
    if unmatched:
        raise ValueError(
            f"{len(unmatched)} recipients in data_rec are not in mtc_ids "
            f"(first: {unmatched[:5]}). mtc_ids must hold data_rec's index labels."
        )
    unknown = [d for d in don_ids if not _is_missing(d) and d not in position]
    if unknown:
        raise ValueError(
            f"{len(unknown)} donor ids in mtc_ids are not in data_don's index "
            f"(first: {unknown[:5]}). mtc_ids must hold data_don's index labels."
        )
    matched = (rec_id_to_don_id[r] for r in rec_labels)
    return np.array([-1 if _is_missing(d) else position[d] for d in matched], dtype=int)


def _is_missing(label) -> bool:
    """Whether an index label is missing (None, NaN, NaT or pd.NA)."""
    return bool(pd.api.types.is_scalar(label) and pd.isna(label))


def _donate(data_rec, data_don, donor_positions, var) -> pd.Series:
    """Donor values of ``var`` in recipient order (missing where no donor)."""
    values = data_don[var].reset_index(drop=True)
    if (donor_positions < 0).any() and values.dtype.kind in "iub":
        # NumPy integers and booleans can't hold a missing value. Going
        # through float would also round integers above 2**53.
        values = values.convert_dtypes()
    donated = values.reindex(donor_positions)  # -1 is in no RangeIndex
    donated.index = data_rec.index
    return donated
