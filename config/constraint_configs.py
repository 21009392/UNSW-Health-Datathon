DOMAINS = [
    "Clinical",
    "Customer",
    "Quality",
    "Operational",
    "People"
]

DOMAIN_LIMITS = {
    domain: (0.10, 0.40)
    for domain in DOMAINS
}

CONSTRAINT_CONFIGS = {
    "C0": {
        "default_bounds": (0.0, 1.0),
        "domain_limits": {}
    },

    "C1": {
        "default_bounds": (0.0, 0.25),
        "domain_limits": {}
    },

    "C2": {
        "default_bounds": (0.0, 1.0),
        "domain_limits": DOMAIN_LIMITS
    },

    "C3": {
        "default_bounds": (0.0, 0.25),
        "domain_limits": DOMAIN_LIMITS
    }
}