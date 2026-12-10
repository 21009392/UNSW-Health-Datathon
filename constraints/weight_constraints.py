import numpy as np

# Non-negative weights + weight bounds between 0 and 1.
#   i.e. 0 <= w_i <= 1
# Optionally we can set limits to each weight
#   i.e. l_i <= w_i <= u_i

def get_weight_bounds(
    indicator_names,
    indicator_limits=None
):
    indicator_limits = indicator_limits or {}

    return [
        indicator_limits.get(name, (0.0, 1.0))
        for name in indicator_names
    ]

# Sum-to-one weights: All weights sum to one.
def get_weight_constraints(n_indicators):
    return [
        {
            "type": "eq",
            "fun": lambda theta: (
                np.sum(theta[:n_indicators]) - 1.0
            )
        }
    ]