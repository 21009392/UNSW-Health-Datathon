import numpy as np
from scipy.optimize import linprog


def check_feasibility(
    indicator_names,
    bounds,
    domain_mapping,
    domain_limits=None
):
    n = len(indicator_names)
    domain_limits = domain_limits or {}

    A_ub = []
    b_ub = []

    for domain, (lower, upper) in domain_limits.items():

        mask = np.array([
            float(domain_mapping[name] == domain)
            for name in indicator_names
        ])

        A_ub.append(mask)
        b_ub.append(upper)

        A_ub.append(-mask)
        b_ub.append(-lower)

    result = linprog(
        c=np.zeros(n),
        A_ub=np.array(A_ub) if A_ub else None,
        b_ub=np.array(b_ub) if b_ub else None,
        A_eq=np.ones((1, n)),
        b_eq=np.array([1.0]),
        bounds=bounds,
        method="highs"
    )

    return {
        "feasible": bool(result.success),
        "initial_weights": (
            result.x if result.success else None
        ),
        "message": result.message
    }