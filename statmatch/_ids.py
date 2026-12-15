"""Shared construction of the ``mtc.ids`` table."""

import numpy as np
import pandas as pd


def match_ids(
    data_rec: pd.DataFrame, data_don: pd.DataFrame, donor_positions: np.ndarray
) -> pd.DataFrame:
    """Recipient and donor index labels for each match, in recipient order.

    ``donor_positions`` holds 0-based donor row positions, with -1 for a
    recipient that got no donor (its ``don.id`` is then missing). Labels, not
    positions, are what ``create_fused`` looks up, as in R's StatMatch.
    """
    donor_positions = np.asarray(donor_positions, dtype=int)
    found = donor_positions >= 0
    if found.all():
        don_ids = data_don.index.take(donor_positions)
    else:
        don_ids = np.full(donor_positions.size, None, dtype=object)
        don_ids[found] = data_don.index.take(donor_positions[found])
    return pd.DataFrame({"rec.id": data_rec.index, "don.id": don_ids})
