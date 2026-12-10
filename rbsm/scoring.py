import numpy as np

# Existing RBSM risk calculation:
#   R_old = (sum of all ratings) / (5 * indicators) * 100
# Proposed:
#   R_new = 100 * (sum of all w * rating / 5) 
def calculate_risk_score(ratings, weights):
    ratings = np.asarray(ratings, dtype=float)
    weights = np.asarray(weights, dtype=float)

    if ratings.shape != weights.shape:
        raise ValueError("Ratings and weights do not match")

    if not np.all(np.isfinite(ratings)):
        raise ValueError("Missing or invalid ratings")

    if np.any((ratings < 0) | (ratings > 5)):
        raise ValueError("Ratings must be between 0 and 5")

    if not np.all(np.isfinite(weights)):
        raise ValueError("Invalid weights")

    if np.any(weights < 0) or not np.isclose(
        weights.sum(), 1.0, atol=1e-6, rtol=0
    ):
        raise ValueError("Invalid weight vector")

    contributions = 100 * weights * (ratings / 5)

    return {
        "risk_score": float(contributions.sum()),
        "contributions": contributions.tolist()
    }