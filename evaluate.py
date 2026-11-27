
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression


# ==========================================
# 1. LOAD CUSTOMER DATA AND PREDICTIONS
# ==========================================

print("\nLoading customer data...")

df = pd.read_csv("data/customers.csv")

predictions = pd.read_csv(
    "data/uplift_predictions.csv"
)

print("Customer data loaded:", len(df))
print("Predictions loaded:", len(predictions))


# ==========================================
# 2. RECREATE THE TEST DATA SPLIT
# ==========================================

features = [
    "tenure",
    "monthly_usage",
    "support_tickets",
    "payment_delay",
    "plan_type"
]

X = df[features]
y = df["renewed"]
treatment = df["offer_received"]

X_train, X_test, y_train, y_test, t_train, t_test = (
    train_test_split(
        X,
        y,
        treatment,
        test_size=0.25,
        random_state=42,
        stratify=treatment
    )
)

print("\nTest data prepared.")


# ==========================================
# 3. CALCULATE AVERAGE TREATMENT EFFECT
# ==========================================

# Observed difference between treated and control groups

treated_rate = y_test[t_test == 1].mean()

control_rate = y_test[t_test == 0].mean()

observed_ate = treated_rate - control_rate

# Synthetic ground-truth ATE
# Used ONLY for evaluating our model

true_ate = df.loc[
    X_test.index,
    "true_uplift"
].mean()

print("\n===================================")
print("AVERAGE TREATMENT EFFECT (ATE)")
print("===================================")

print("Observed ATE:", round(observed_ate, 4))

print("True synthetic ATE:", round(true_ate, 4))


# ==========================================
# 4. ESTIMATE PROPENSITY SCORES
# ==========================================

numeric_features = [
    "tenure",
    "monthly_usage",
    "support_tickets",
    "payment_delay"
]

categorical_features = ["plan_type"]

preprocessor = ColumnTransformer(
    transformers=[
        ("num", "passthrough", numeric_features),

        (
            "cat",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features
        )
    ]
)

propensity_model = Pipeline([
    ("preprocessor", preprocessor),

    (
        "classifier",
        LogisticRegression(max_iter=1000)
    )
])

propensity_model.fit(X_train, t_train)

propensity_scores = propensity_model.predict_proba(
    X_test
)[:, 1]

# Prevent division by very small probabilities
propensity_scores = np.clip(
    propensity_scores,
    0.05,
    0.95
)

print("\n===================================")
print("PROPENSITY SCORE ANALYSIS")
print("===================================")

print(
    "Average propensity score:",
    round(propensity_scores.mean(), 4)
)

print(
    "Minimum propensity score:",
    round(propensity_scores.min(), 4)
)

print(
    "Maximum propensity score:",
    round(propensity_scores.max(), 4)
)


# ==========================================
# 5. CALCULATE IPW ATE
# ==========================================

T = t_test.to_numpy()

Y = y_test.to_numpy()

ipw_ate = np.mean(
    (T * Y / propensity_scores)
    -
    ((1 - T) * Y / (1 - propensity_scores))
)

print("\nIPW estimated ATE:", round(ipw_ate, 4))


# ==========================================
# 6. CHECK TREATMENT OVERLAP
# ==========================================

treated_scores = propensity_scores[T == 1]

control_scores = propensity_scores[T == 0]

treated_min = treated_scores.min()
treated_max = treated_scores.max()

control_min = control_scores.min()
control_max = control_scores.max()

common_lower = max(treated_min, control_min)

common_upper = min(treated_max, control_max)

print("\n===================================")
print("TREATMENT OVERLAP ANALYSIS")
print("===================================")

print(
    "Treated propensity range:",
    round(treated_min, 3),
    "to",
    round(treated_max, 3)
)

print(
    "Control propensity range:",
    round(control_min, 3),
    "to",
    round(control_max, 3)
)

if common_lower <= common_upper:

    treated_overlap = np.mean(
        (treated_scores >= common_lower)
        & (treated_scores <= common_upper)
    )

    control_overlap = np.mean(
        (control_scores >= common_lower)
        & (control_scores <= common_upper)
    )

    print("Common propensity range:",
          round(common_lower, 3),
          "to",
          round(common_upper, 3))

    print(
        "Treated customers in common range:",
        round(treated_overlap * 100, 2),
        "%"
    )

    print(
        "Control customers in common range:",
        round(control_overlap * 100, 2),
        "%"
    )

else:

    print("No common propensity range found.")


# ==========================================
# 7. COMBINE PREDICTIONS WITH GROUND TRUTH
# ==========================================

evaluation = predictions.merge(
    df[
        [
            "true_p0",
            "true_p1",
            "true_uplift",
            "true_propensity"
        ]
    ].rename_axis("customer_id").reset_index(),
    on="customer_id",
    how="left"
)

if len(evaluation) != len(predictions):
    raise ValueError("Some customer ground-truth records are missing.")

if evaluation["true_uplift"].isna().any():
    raise ValueError("Missing ground-truth uplift values.")

# Add estimated propensity scores

propensity_df = pd.DataFrame({
    "customer_id": X_test.index,
    "estimated_propensity": propensity_scores
})

evaluation = evaluation.merge(
    propensity_df,
    on="customer_id",
    how="left"
)


# ==========================================
# 8. EVALUATE UPLIFT PREDICTIONS
# ==========================================

uplift_mae = np.mean(
    np.abs(
        evaluation["predicted_uplift"]
        - evaluation["true_uplift"]
    )
)

print("\n===================================")
print("UPLIFT MODEL EVALUATION")
print("===================================")

print(
    "Mean Absolute Uplift Error:",
    round(uplift_mae, 4)
)

print(
    "Average predicted uplift:",
    round(evaluation["predicted_uplift"].mean(), 4)
)

print(
    "Average true uplift:",
    round(evaluation["true_uplift"].mean(), 4)
)


# ==========================================
# 9. SELECT TOP 20% CUSTOMERS
# ==========================================

budget_percentage = 0.20

number_to_select = max(
    1,
    int(np.ceil(len(evaluation) * budget_percentage))
)

print("\n===================================")
print("20% RETENTION BUDGET ALLOCATION")
print("===================================")

print("Test customers:", len(evaluation))

print("Customers selected:", number_to_select)


# ==========================================
# 10. COMPARE THREE STRATEGIES
# ==========================================

# Strategy A: Random selection

random_customers = evaluation.sample(
    n=number_to_select,
    random_state=42
)

# Strategy B: Churn-based selection
# Select customers with the lowest
# predicted renewal probability without offer

churn_customers = evaluation.nsmallest(
    number_to_select,
    "predicted_p0"
)

# Strategy C: Uplift-based selection
# Select customers with highest predicted uplift

uplift_customers = evaluation.nlargest(
    number_to_select,
    "predicted_uplift"
)


# ==========================================
# 11. CALCULATE STRATEGY PERFORMANCE
# ==========================================

def evaluate_strategy(name, selected):

    average_true_uplift = selected[
        "true_uplift"
    ].mean()

    total_incremental_renewals = selected[
        "true_uplift"
    ].sum()

    return {
        "Strategy": name,

        "Customers Selected": len(selected),

        "Average True Uplift": average_true_uplift,

        "Expected Incremental Renewals":
            total_incremental_renewals
    }


strategy_results = pd.DataFrame([

    evaluate_strategy(
        "Random",
        random_customers
    ),

    evaluate_strategy(
        "Churn-based",
        churn_customers
    ),

    evaluate_strategy(
        "Uplift-based",
        uplift_customers
    )

])


print("\n===================================")
print("STRATEGY COMPARISON")
print("===================================")

print(
    strategy_results.round(4).to_string(index=False)
)


# ==========================================
# 12. SAVE EVALUATION RESULTS
# ==========================================

evaluation.to_csv(
    "data/evaluation_results.csv",
    index=False
)

strategy_results.to_csv(
    "data/strategy_comparison.csv",
    index=False
)

uplift_customers.to_csv(
    "data/recommended_customers.csv",
    index=False
)

print("\n===================================")
print("EVALUATION COMPLETED SUCCESSFULLY!")
print("===================================")

print("Saved files:")

print("1. data/evaluation_results.csv")

print("2. data/strategy_comparison.csv")

print("3. data/recommended_customers.csv")

print("\n===================================")
