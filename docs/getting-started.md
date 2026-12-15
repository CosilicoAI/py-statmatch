# Getting Started

## Installation

### From GitHub

py-statmatch is not on PyPI. Install it from GitHub at a release tag:

```bash
pip install "py-statmatch @ git+https://github.com/PolicyEngine/py-statmatch.git@v0.2.0"
```

This project doesn't hold the `py-statmatch` name on PyPI, so don't
`pip install py-statmatch`: it would install whatever someone else publishes
under that name.

The baseline that the imputation paper (PolicyEngine/imputation-paper) pins is
tag `imputation-paper-baseline` (commit 094a242). It is 0.1.0 with a
packaging fix.

### From Source

For development or to get the latest features:

```bash
git clone https://github.com/PolicyEngine/py-statmatch.git
cd py-statmatch
pip install -e ".[dev]"
```

## Basic Usage

The main function in py-statmatch is `nnd_hotdeck`, which performs Nearest Neighbor Distance Hot Deck matching:

```python
from statmatch import nnd_hotdeck
import pandas as pd

# Load your data
donor_df = pd.read_csv("donors.csv")
recipient_df = pd.read_csv("recipients.csv")

# Perform matching
result = nnd_hotdeck(
    data_rec=recipient_df, data_don=donor_df, match_vars=["var1", "var2", "var3"]
)
```

## Understanding the Results

The `nnd_hotdeck` function returns a dictionary:

1. **`mtc.ids`**: A DataFrame mapping recipient index labels to donor index labels
2. **`noad.index`**: An array of donor indices (0-based) for each recipient
3. **`dist.rd`**: An array of distances between matched recipients and donors
4. **`noad`**: The number of donors at the smallest distance (unconstrained matching only)

### Example: Creating a Fused Dataset

```python
# Perform matching
result = nnd_hotdeck(
    data_rec=recipients, data_don=donors, match_vars=["age", "income", "education"]
)

# Create fused dataset
fused_data = recipients.copy()

# Add variables from donors
for col in ["job_satisfaction", "health_score"]:
    fused_data[col] = donors.iloc[result["noad.index"]][col].values

# Add matching quality information
fused_data["match_distance"] = result["dist.rd"]
fused_data["donor_id"] = result["noad.index"]
```

## Common Parameters

### Distance Functions

py-statmatch supports various distance metrics:

- `"euclidean"` (default): Standard Euclidean distance
- `"manhattan"`: City-block distance
- `"mahalanobis"`: Accounts for variable correlations
- `"minimax"`: Maximum absolute difference
- `"cosine"`: Cosine distance (undefined for an all-zero record)

### Donation Classes

Match within specific groups using the `don_class` parameter:

```python
result = nnd_hotdeck(
    data_rec=recipients,
    data_don=donors,
    match_vars=["age", "income"],
    don_class="region",  # Match only within same region
)
```

### Constrained Matching

Limit how many times each donor can be used:

```python
result = nnd_hotdeck(
    data_rec=recipients,
    data_don=donors,
    match_vars=["age", "income"],
    k=3,  # Each donor used at most 3 times
    constr_alg="hungarian",  # or 'lpsolve'
)
```

## Handling Missing Values

`nnd_hotdeck` replaces missing matching values with column means, pooled over both data sets, and warns that it did. `rand_hotdeck` follows R instead: it leaves out donors whose distance is missing, and stops if a recipient has none left.

```python
import numpy as np

# Data with missing values
donors_with_na = pd.DataFrame(
    {
        "x1": [1.0, 2.0, np.nan, 4.0],
        "x2": [2.0, np.nan, 6.0, 8.0],
        "y": [10, 20, 30, 40],
    }
)

# Matching works, with a warning
result = nnd_hotdeck(
    data_rec=recipients, data_don=donors_with_na, match_vars=["x1", "x2"]
)
```

## Next Steps

- See {doc}`examples/index` for more detailed examples
- Check the {doc}`api-reference` for all available options
- Read about the {doc}`methodology` to understand the algorithms