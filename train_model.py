
import os
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline


# ==========================================
# 1. LOAD CUSTOMER DATASET
# ==========================================

print("\nLoading customer dataset...")

df = pd.read_csv("data/customers.csv")

print("Dataset loaded successfully!")
print("Total customers:", len(df))


# ==========================================
# 2. SELECT FEATURES AND TARGET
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


# ==========================================
# 3. SPLIT TRAINING AND TEST DATA
# ==========================================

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

print("\nTraining and testing data prepared.")

print("Training records:", len(X_train))
print("Testing records:", len(X_test))


# ==========================================
# 4. CREATE MODEL FUNCTION
# ==========================================

def create_model():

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

    model = Pipeline([
        ("preprocessor", preprocessor),

        (
            "classifier",
            RandomForestClassifier(
                n_estimators=300,
                min_samples_leaf=10,
                random_state=42,
                n_jobs=-1
            )
        )
    ])

    return model


# ==========================================
# 5. TRAIN MODEL FOR OFFER CUSTOMERS
# ==========================================

print("\nTraining treated customer model...")

treated_mask = t_train == 1

X_treated = X_train.loc[treated_mask]

y_treated = y_train.loc[treated_mask]

model_treated = create_model()

model_treated.fit(X_treated, y_treated)

print("Treated model trained successfully!")


# ==========================================
# 6. TRAIN MODEL FOR NON-OFFER CUSTOMERS
# ==========================================

print("\nTraining control customer model...")

control_mask = t_train == 0

X_control = X_train.loc[control_mask]

y_control = y_train.loc[control_mask]

model_control = create_model()

model_control.fit(X_control, y_control)

print("Control model trained successfully!")


# ==========================================
# 7. PREDICT RENEWAL PROBABILITIES
# ==========================================

print("\nPredicting customer renewal probabilities...")

# Probability of renewal WITH offer
p1 = model_treated.predict_proba(X_test)[:, 1]

# Probability of renewal WITHOUT offer
p0 = model_control.predict_proba(X_test)[:, 1]


# ==========================================
# 8. CALCULATE CUSTOMER UPLIFT
# ==========================================

uplift = p1 - p0


# ==========================================
# 9. CREATE PREDICTION DATASET
# ==========================================

results = pd.DataFrame({

    "customer_id": X_test.index,

    "offer_received": t_test.values,

    "actual_renewal": y_test.values,

    "predicted_p1": p1,

    "predicted_p0": p0,

    "predicted_uplift": uplift

})


# ==========================================
# 10. RANK CUSTOMERS BY UPLIFT
# ==========================================

results = results.sort_values(
    by="predicted_uplift",
    ascending=False
)

results["uplift_rank"] = range(1, len(results) + 1)


# ==========================================
# 11. SAVE MODELS AND PREDICTIONS
# ==========================================

os.makedirs("models", exist_ok=True)

joblib.dump(
    model_treated,
    "models/treated_model.pkl"
)

joblib.dump(
    model_control,
    "models/control_model.pkl"
)

results.to_csv(
    "data/uplift_predictions.csv",
    index=False
)


# ==========================================
# 12. DISPLAY FINAL RESULTS
# ==========================================

print("\n======================================")
print("CAUSAL ML MODEL TRAINING COMPLETED!")
print("======================================")

print("Training customers:", len(X_train))

print("Testing customers:", len(X_test))

print("Treated training customers:", treated_mask.sum())

print("Control training customers:", control_mask.sum())

print(
    "Average predicted uplift:",
    round(results["predicted_uplift"].mean(), 4)
)

print("\nTOP 10 CUSTOMERS BY UPLIFT:")

print(
    results[
        [
            "customer_id",
            "predicted_p1",
            "predicted_p0",
            "predicted_uplift"
        ]
    ].head(10).to_string(index=False)
)

print("\nFiles saved successfully!")

print("1. models/treated_model.pkl")
print("2. models/control_model.pkl")
print("3. data/uplift_predictions.csv")

print("\n======================================")
