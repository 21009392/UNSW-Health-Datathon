
# UNSW Health Data Science Datathon 2026

## 1. Project Overview

This project aims to improve Uniting's Risk-Based Support Model (RBSM) through explainable, evidence-based weighting of risk indicators across residential aged care facilities.

## 2. Problem Statement

Uniting's existing Risk-Based Support Model assigns equal weights to risk indicators, overlooking differences in their predictive importance and creating disproportionate influence across risk domains.

Our objective is to develop and validate an explainable, data-driven weighting framework that uses historical risk indicators to predict future Star Ratings, identify emerging quality risks and improve the prioritisation of residential aged care facilities requiring support.

### Limitations of the Existing System

| Problem | Explanation |
|---|---|
| Equal indicator weighting | Every risk indicator receives equal weight regardless of predictive value. |
| Unequal domain influence | Domains with more indicators automatically contribute more to the overall risk score. |
| Limited predictive capability | The existing system assesses current risk rather than explicitly forecasting future quality outcomes. |
| Differences in consequences | Indicators with different potential consequences for residents receive equal weight. |

## 3. Existing RBSM Methodology

Each indicator receives a risk rating between 0 and 5:

- 0 represents the lowest risk.
- 5 represents the highest risk.

The overall risk percentage is calculated as:

$$
R = \frac{\sum_{i=1}^{n}r_i}{5n}\times100
$$

### Existing Domain Influence

| Domain | Indicators | Maximum Points | Potential Influence |
|---|---:|---:|---:|
| Clinical | 7 | 35 | 33.33% |
| Customer | 4 | 20 | 19.05% |
| Quality | 2 | 10 | 9.52% |
| Operational | 4 | 20 | 19.05% |
| People | 4 | 20 | 19.05% |
| **Total** | **21** | **105** | **100%** |

Clinical indicators have 3.5 times the potential influence of Quality indicators simply because there are more of them, not because they have been proven to be more important.

## 4. Research Questions

The challenge brief identifies three primary research questions.

### RQ1: Indicator Importance

Which RBSM risk indicators have stable links to later poor Star outcomes?

- Identify the most predictive risk indicators.
- Evaluate their consistency across facilities.
- Evaluate their stability over time.

### RQ2: Target-Specific Relationships

Do those links differ by type of Star Rating?

Investigate whether different Star Rating outcomes require different indicator weights.

### RQ3: Clinical Indicator Contribution

Do Clinical risk indicators add predictive information beyond Operational, People and Customer risk indicators?

Compare otherwise equivalent predictive models with and without Clinical indicators to determine their additional predictive value.

## 5. Proposed Solution

Develop a simple, transparent, evidence-based predictive risk model that learns indicator weights from historical data.

### System Architecture

```mermaid
flowchart TD
    A[Historical RBSM Data] --> B[Data Preprocessing]
    B --> C[Temporal Feature Alignment]
    C --> D[Explainable Weighting Models]
    D --> E[Future Star Rating Predictions]
    E --> F[Facility Risk Prioritisation]
    F --> G[Earlier Targeted Support]
```

### Proposed Weighted Risk Score

$$
R = \frac{\sum_{i=1}^{n}w_i r_i}
{5\sum_{i=1}^{n}w_i}\times100
$$

Where:

- $r_i$ = risk rating of indicator $i$.
- $w_i$ = assigned weight of indicator $i$.
- $n$ = number of included indicators.
- $R$ = overall risk percentage.

The objective is to identify defensible indicator weights that improve the ability to anticipate future poor-quality outcomes.

This formula represents our proposed approach rather than a mandatory formula specified by the organisers.

### Prediction Targets

The model will investigate five Star Rating outcomes:

- Overall Star Rating
- Compliance
- Quality
- Resident Experience
- Staffing

The existing Star Rating indicator must be excluded or appropriately lagged when predicting future ratings to prevent data leakage.

## 6. Success Criteria

| Requirement | Expected Outcome |
|---|---|
| Predictive | Anticipates future quality outcomes using historical information. |
| Explainable | Clearly demonstrates why individual indicators matter. |
| Transparent | Produces risk scores that staff can understand. |
| Reliable | Performs consistently across facilities and time periods. |
| Evidence-based | Supports weighting decisions with historical evidence. |
| Practical | Helps Uniting prioritise facilities requiring support. |
| Leakage-free | Does not use future outcomes to make predictions. |

A simple and explainable solution is preferable to an unnecessarily complicated model that cannot be interpreted or justified.

## 7. Open Design Decisions

The challenge brief leaves several methodological decisions open to participants:

- Machine learning algorithms
- Prediction horizons
- Evaluation metrics
- Indicator weighting methodology
- Domain weighting methodology
- Feature engineering
- Missing data handling
- Model validation strategies
- Final user interface

These decisions should be justified through experimentation and evaluation.

Actual Star Rating release dates and Uniting's missing-data policy also require confirmation.

## 8. Project Objectives

### Technical Objective

Predict future Star Rating outcomes using historical RBSM risk indicators.

### Research Objective

Develop and compare defensible, explainable weighting approaches that improve upon the existing equal-weight RBSM.

### Business Objective

Enable Uniting to identify emerging quality risks earlier and prioritise residential aged care facilities requiring support.

## 9. Reference

UNSW Health Data Science Datathon 2026 — Challenge Brief, pages 2–6.
