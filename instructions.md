# RBSM Weight Constraints and Scoring — Instructions for Use

## 1. Overview

This module supports the L2-Regularised Constrained Ordinal Regression model by providing:

- Non-negative and normalised weight constraints.
- Configurable indicator-specific weight bounds.
- Configurable domain-specific weight bounds.
- Constraint feasibility checking.
- Learned weight validation.
- Weighted RBSM scoring.
- Indicator and domain contribution analysis.
- Data quality guardrails.

The module does not learn weights independently. It defines the permissible weighting space within which the ordinal regression model optimises its objective function.

## 2. Directory Structure

```text
project/
├── models/
│
├── constraints/
│   ├── __init__.py
│   ├── weight_constraints.py
│   ├── domain_constraints.py
│   ├── feasibility.py
│   └── validation.py
│
├── config/
│   └── constraint_configs.py
│
├── rbsm/
│   ├── __init__.py
│   ├── scoring.py
│   └── explanations.py
│
├── guardrails/
│   ├── __init__.py
│   └── data_quality.py
│
└── tests/
    ├── test_constraints.py
    └── test_rbsm.py
```

## 3. Installation

Run the following command from the project root:

```bash
pip install numpy pandas scipy pytest
```

## 4. Input Requirements

The model and constraint modules must use the same indicator ordering.

| Input | Requirement |
|---|---|
| Indicator names | Ordered list of unique strings |
| Domain mapping | Dictionary mapping each indicator to its domain |
| Training risk ratings | Normalised between 0 and 1 |
| Operational risk ratings | Original ratings between 0 and 5 |
| Indicator weights | Non-negative values summing to 1 |
| Star Rating target | Reversed ordinal categories: 1–5 |

The reversed ordinal target is calculated as:

```python
y_train = 6 - star_ratings
```

This ensures that higher target values represent greater risk.

### Example indicator names

```python
indicator_names = [
    "Falls",
    "Medication Incidents",
    "Pressure Injury",
    "Care Minutes",
    "Staff Turnover"
]
```

### Example domain mapping

```python
domain_mapping = {
    "Falls": "Clinical",
    "Medication Incidents": "Clinical",
    "Pressure Injury": "Clinical",
    "Care Minutes": "Operational",
    "Staff Turnover": "People"
}
```

These are illustrative names. Use the actual indicator names and all eligible domains from the cleaned dataset.

## 5. Instructions for Person 1 — Model Training

### Step 1: Import the constraint modules

```python
from constraints.weight_constraints import (
    get_weight_bounds,
    get_weight_constraints
)

from constraints.domain_constraints import (
    get_domain_constraints
)

from constraints.feasibility import (
    check_feasibility
)

from constraints.validation import (
    validate_weights
)

from config.constraint_configs import (
    CONSTRAINT_CONFIGS
)
```

### Step 2: Select a constraint configuration

Four experimental configurations are available.

| Configuration | Indicator bounds | Domain bounds |
|---|---|---|
| C0 | 0–100% | Unrestricted |
| C1 | 0–25% | Unrestricted |
| C2 | 0–100% | 10–40% |
| C3 | 0–25% | 10–40% |
| C4 | 0-30% | Unrestricted |
All configurations enforce non-negativity and sum-to-one.

Start with C0 to verify that the model works before introducing additional constraints.

```python
config = CONSTRAINT_CONFIGS["C0"]
```

### Step 3: Generate indicator weight bounds

```python
n = len(indicator_names)

weight_bounds = get_weight_bounds(
    indicator_names,
    default_bounds=config["default_bounds"]
)
```

The returned bounds restrict the permissible range of each indicator weight.

### Step 4: Generate mathematical constraints

```python
constraints = get_weight_constraints(n)

constraints += get_domain_constraints(
    indicator_names,
    domain_mapping,
    config["domain_limits"]
)
```

These constraints enforce:

- All indicator weights sum to one.
- All configured domain weight limits are satisfied.

Non-negativity and individual limits are enforced through `weight_bounds`.

### Step 5: Check constraint feasibility

```python
feasibility = check_feasibility(
    indicator_names,
    weight_bounds,
    domain_mapping,
    config["domain_limits"]
)

if not feasibility["feasible"]:
    raise ValueError(feasibility["message"])

initial_weights = feasibility["initial_weights"]
```

Do not proceed with training if the constraints are infeasible.

The returned initial weights provide a feasible starting point for optimisation.

### Step 6: Construct the complete parameter vector

The agreed model parameter structure is:

```text
[w1, w2, ..., wn, a, tau1, tau2, tau3, tau4]
```

Where:

- `w1 ... wn`: indicator weights.
- `a`: positive scaling parameter.
- `tau1 ... tau4`: ordinal classification thresholds.

```python
import numpy as np

initial_parameters = np.concatenate([
    initial_weights,
    [1.0],
    [-1.5, -0.5, 0.5, 1.5]
])
```

The scale and threshold initialisations are illustrative starting values. Person 1 may replace them with more suitable initialisations.

### Step 7: Append model parameter bounds

```python
bounds = weight_bounds + [
    (0.0, None),    # Scaling parameter
    (None, None),   # Threshold 1
    (None, None),   # Threshold 2
    (None, None),   # Threshold 3
    (None, None)    # Threshold 4
]
```

### Step 8: Append ordinal threshold constraints

```python
constraints.append({
    "type": "ineq",
    "fun": lambda theta: (
        np.diff(theta[n + 1:n + 5]) - 1e-4
    )
})
```

This ensures that the ordinal thresholds remain strictly ordered.

### Step 9: Train the model

Pass the generated bounds and constraints into the SLSQP optimiser.

```python
from scipy.optimize import minimize

result = minimize(
    fun=ordinal_loss,
    x0=initial_parameters,
    args=(X_train, y_train, regularisation),
    method="SLSQP",
    bounds=bounds,
    constraints=constraints,
    options={
        "maxiter": 1000,
        "ftol": 1e-8
    }
)
```

The `ordinal_loss` function is implemented by Person 1 and must include the agreed L2 regularisation penalty.

The constraint modules do not modify the objective function. They restrict the solutions that the optimiser can accept.

### Step 10: Check optimisation success

```python
if not result.success:
    raise RuntimeError(result.message)

learned_weights = result.x[:n]
scale = result.x[n]
thresholds = result.x[n + 1:n + 5]

if not np.all(np.isfinite(result.x)):
    raise ValueError("Invalid model parameters")

if scale <= 1e-6:
    raise ValueError(
        "Model has negligible predictive scale"
    )

if np.any(np.diff(thresholds) <= 0):
    raise ValueError("Invalid ordinal thresholds")
```

A model with a negligible scaling parameter does not provide meaningful evidence of indicator importance.

### Step 11: Validate learned weights

```python
valid, errors = validate_weights(
    learned_weights,
    indicator_names,
    weight_bounds,
    domain_mapping,
    config["domain_limits"]
)

if not valid:
    raise ValueError(errors)
```

Do not deploy weights that fail validation.

### Step 12: Export learned weights

```python
import pandas as pd

weight_table = pd.DataFrame({
    "indicator": indicator_names,
    "domain": [
        domain_mapping[name]
        for name in indicator_names
    ],
    "weight": learned_weights,
    "weight_pct": learned_weights * 100
})

weight_table.to_csv(
    "learned_weights_C0.csv",
    index=False
)
```

Use a distinct filename for each target, constraint configuration and experimental run.

## 6. Instructions for Person 2 — Weighted RBSM Scoring

Once the learned weights have been validated, they can be used to calculate facility risk scores.

### Step 1: Import the scoring modules

```python
from rbsm.scoring import calculate_risk_score

from rbsm.explanations import explain_risk_score

from guardrails.data_quality import (
    check_data_quality
)
```

### Step 2: Load learned weights

```python
weight_table = pd.read_csv(
    "learned_weights_C0.csv"
)

indicator_names = (
    weight_table["indicator"].tolist()
)

learned_weights = (
    weight_table["weight"].to_numpy()
)

domain_mapping = dict(zip(
    weight_table["indicator"],
    weight_table["domain"]
))
```

Validate the loaded weights against their original constraint configuration before use.

### Step 3: Prepare facility ratings

Facility ratings must use the original 0–5 risk scale and match the indicator ordering of the learned weights.

For a dictionary of facility ratings:

```python
facility_ratings = np.array([
    facility_data.get(name, np.nan)
    for name in indicator_names
], dtype=float)
```

Check for unexpected indicator names separately.

### Step 4: Check data quality

```python
quality = check_data_quality(
    facility_ratings,
    learned_weights
)

print(quality)

if not quality["valid"]:
    raise ValueError("Invalid facility ratings")

if not quality["complete"]:
    raise ValueError("Incomplete facility ratings")
```

Incomplete inputs should not be scored unless an agreed imputation policy has been applied.

Do not silently renormalise the available weights.

### Step 5: Calculate the weighted RBSM score

```python
result = calculate_risk_score(
    facility_ratings,
    learned_weights
)

print(result["risk_score"])
```

The resulting score ranges from 0 to 100.

Higher values represent greater risk. This score is a weighted risk index, not a calibrated probability of a poor Star Rating.

### Step 6: Generate explanations

```python
explanations = explain_risk_score(
    indicator_names,
    facility_ratings,
    learned_weights,
    domain_mapping
)

print(explanations["indicator_summary"])

print(explanations["domain_summary"])
```

The explanations show:

- Fixed indicator weights.
- Current indicator risk ratings.
- Individual indicator contributions.
- Total domain weights.
- Current domain risk contributions.

### Step 7: Export explanations

```python
explanations["indicator_summary"].to_csv(
    "indicator_contributions.csv",
    index=False
)

explanations["domain_summary"].to_csv(
    "domain_contributions.csv",
    index=False
)
```

## 7. Instructions for the Experiments Team

Train and evaluate the same ordinal regression model under each constraint configuration.

```python
for config_name in ["C0", "C1", "C2", "C3"]:

    config = CONSTRAINT_CONFIGS[config_name]

    # Construct constraints
    # Check feasibility
    # Train ordinal regression
    # Validate learned weights
    # Evaluate predictions
    # Export results
```

Keep the dataset, target definition and temporal evaluation splits consistent across configurations.

Tune regularisation and select configurations using validation data only.

### Recommended comparisons

| Comparison | Research objective |
|---|---|
| Equal weights vs C0 | Determine whether learned weights improve performance |
| C0 vs C1 | Evaluate individual weight restrictions |
| C0 vs C2 | Evaluate domain weight restrictions |
| C0 vs C3 | Evaluate combined restrictions |
| With vs without clinical indicators | Measure additional predictive information |

### Recommended evaluation metrics

| Metric | Purpose |
|---|---|
| MAE | Star Rating prediction error |
| Quadratic Weighted Kappa | Agreement between ordered Star Ratings |
| Accuracy | Exact Star Rating prediction |
| AUPRC | Identification of poor Star outcomes, where sufficient positive cases exist |
| Recall@K | Identification of at-risk facilities for prioritisation |
| Weight stability | Consistency across training periods |
| Constraint satisfaction | Mathematical validity |
| Domain weight distribution | Assessment of domain imbalance |

Evaluate the operational weighted RBSM separately from the ordinal model's Star Rating predictions.

## 8. Running Unit Tests

From the project root:

```bash
pytest tests/ -v
```

Tests should verify:

- Non-negative weights.
- Weights summing to one.
- Indicator and domain constraint satisfaction.
- Detection of infeasible configurations.
- Rejection of invalid weights.
- Correct minimum and maximum risk scores.
- Equivalence to the original RBSM when using equal weights on identical complete inputs.
- Monotonicity of the weighted risk score.
- Correct indicator and domain contributions.
- Detection of missing and invalid ratings.

## 9. Troubleshooting

| Error | Possible cause | Solution |
|---|---|---|
| Infeasible constraints | Conflicting weight limits | Review indicator and domain bounds |
| Optimisation failure | Numerical instability or unsuitable initialisation | Check loss, initial parameters and regularisation |
| Incorrect dimensions | Indicator count mismatch | Check feature ordering and parameter structure |
| Invalid domain mapping | Missing indicator-domain association | Update domain mapping |
| Weights do not sum to one | Optimisation tolerance or failed convergence | Inspect optimisation results |
| Negligible predictive scale | Weak predictor signal or unsuitable model fit | Investigate model and data |
| Invalid risk rating | Input outside 0–5 | Check data preprocessing |
| Missing ratings | Incomplete facility data | Apply the agreed missing-data policy |

## 10. Responsibilities

| Component | Owner |
|---|---|
| Ordinal regression | Person 1 |
| Objective function and L2 regularisation | Person 1 |
| Numerical optimiser | Person 1 |
| Ordinal threshold constraints | Person 1 |
| Indicator weight constraints | Person 2 |
| Domain weight constraints | Person 2 |
| Constraint feasibility | Person 2 |
| Weight validation | Person 2 |
| Weighted RBSM scoring | Person 2 |
| Indicator and domain explanations | Person 2 |
| Data quality guardrails | Person 2 |
| Model evaluation | Experiments Team |
| Data preprocessing and temporal alignment | Data Team |

## 11. Important Notes

- Exclude contemporaneous Star Ratings from the predictors to prevent target leakage.
- Keep indicator ordering consistent throughout training, validation and scoring.
- Learn weights from training data only.
- Do not use the final test set to select constraints or regularisation parameters.
- Indicator and domain limits in C1–C3 are experimental rather than clinically approved requirements.
- Clinical and business rule engines are optional extensions, not part of the core weighting framework.
- Learned weights represent predictive associations, not causal effects.
- Fixed weights should remain unchanged across facilities and reporting periods until formal recalibration.
- The integration examples assume the agreed parameter structure and require testing against the final ordinal regression implementation.
