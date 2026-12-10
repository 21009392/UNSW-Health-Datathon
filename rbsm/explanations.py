import pandas as pd


def explain_risk_score(
    indicator_names,
    ratings,
    weights,
    domain_mapping
):
    df = pd.DataFrame({
        "indicator": indicator_names,
        "rating": ratings,
        "weight": weights
    })

    df["domain"] = df["indicator"].map(
        domain_mapping
    )

    df["weight_pct"] = df["weight"] * 100

    df["risk_contribution"] = (
        df["weight"] * df["rating"] * 20
    )

    domain_summary = (
        df.groupby("domain")[
            ["weight_pct", "risk_contribution"]
        ]
        .sum()
        .reset_index()
    )

    return {
        "indicator_summary": df.sort_values(
            "risk_contribution",
            ascending=False
        ),
        "domain_summary": domain_summary
    }