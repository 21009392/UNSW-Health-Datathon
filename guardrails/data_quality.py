import numpy as np


def check_data_quality(ratings, weights):
    ratings = np.asarray(ratings, dtype=float)
    weights = np.asarray(weights, dtype=float)

    if ratings.shape != weights.shape:
        raise ValueError("Incorrect input dimensions")

    missing = np.isnan(ratings)

    invalid = (
        np.isinf(ratings)
        | (~missing & ((ratings < 0) | (ratings > 5)))
    )

    available = ~missing & ~invalid

    return {
        "count_coverage": float(available.mean()),
        "weighted_coverage": float(
            weights[available].sum()
        ),
        "missing_count": int(missing.sum()),
        "invalid_count": int(invalid.sum()),
        "complete": bool(available.all()),
        "valid": not bool(invalid.any())
    }