
import os
import numpy as np
import pandas as pd

# Set random seed for reproducibility
np.random.seed(42)

# Total number of customers
N = 5000


# ==========================================
# 1. GENERATE CUSTOMER INFORMATION
# ==========================================

tenure = np.random.randint(1, 61, N)

usage = np.random.normal(50, 20, N).clip(1, 100)

support_tickets = np.random.poisson(2, N)

payment_delay = np.random.poisson(1.5, N)

plan_type = np.random.choice(
    ["Basic", "Standard", "Premium"],
    N,
    p=[0.4, 0.4, 0.2]
)

premium = (plan_type == "Premium").astype(int)

standard = (plan_type == "Standard").astype(int)


# ==========================================
# 2. RENEWAL PROBABILITY WITHOUT OFFER
# ==========================================

logit = (
    -0.8
    + 0.035 * tenure
    + 0.018 * usage
    - 0.35 * support_tickets
    - 0.35 * payment_delay
    + 0.35 * premium
    + 0.15 * standard
)

p0 = 1 / (1 + np.exp(-logit))


# ==========================================
# 3. RENEWAL PROBABILITY WITH OFFER
# ==========================================

offer_effect = (
    0.08
    + 0.10 * (support_tickets >= 3)
    + 0.08 * (payment_delay >= 2)
)

p1 = 1 / (1 + np.exp(-(logit + offer_effect)))


# ==========================================
# 4. ASSIGN RETENTION OFFERS
# ==========================================

propensity = 1 / (
    1 + np.exp(-(
        -0.5
        + 0.02 * tenure
        - 0.15 * support_tickets
        + 0.15 * premium
    ))
)

offer_received = np.random.binomial(
    1,
    propensity,
    N
)


# ==========================================
# 5. GENERATE ACTUAL RENEWAL OUTCOMES
# ==========================================

renewal_probability = np.where(
    offer_received == 1,
    p1,
    p0
)

renewed = np.random.binomial(
    1,
    renewal_probability,
    N
)


# ==========================================
# 6. CREATE CUSTOMER DATASET
# ==========================================

df = pd.DataFrame({
    "tenure": tenure,
    "monthly_usage": usage,
    "support_tickets": support_tickets,
    "payment_delay": payment_delay,
    "plan_type": plan_type,
    "offer_received": offer_received,
    "renewed": renewed,

    # Hidden ground truth for model evaluation
    "true_p0": p0,
    "true_p1": p1,
    "true_uplift": p1 - p0,
    "true_propensity": propensity
})


# ==========================================
# 7. SAVE DATASET AS CSV
# ==========================================

os.makedirs("data", exist_ok=True)

df.to_csv("data/customers.csv", index=False)


# ==========================================
# 8. DISPLAY GENERATION RESULTS
# ==========================================

print("\n================================")
print("CUSTOMER DATASET GENERATED!")
print("================================")

print("Total customers:", len(df))

print("Dataset shape:", df.shape)

print("Offers received:", offer_received.sum())

print("Customers renewed:", renewed.sum())

print("Renewal rate:", round(df["renewed"].mean() * 100, 2), "%")

print("CSV saved at: data/customers.csv")

print("================================")
