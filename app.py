import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px


# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="CausalLift AI Dashboard",
    page_icon="📊",
    layout="wide"
)
# CUSTOMER DATA UPLOAD

st.sidebar.divider()
st.sidebar.subheader("Upload Customer Data")

uploaded_file = st.sidebar.file_uploader(
    "Upload customer CSV",
    type=["csv"]
)

if uploaded_file is not None:

    uploaded_df = pd.read_csv(uploaded_file)

    st.sidebar.success("Dataset uploaded successfully!")

    st.sidebar.write(
        "Total customers:",
        len(uploaded_df)
    )

    st.subheader("Uploaded Customer Dataset")

    st.dataframe(
        uploaded_df.head(10),
        use_container_width=True
    )

# ==========================================
# 2. LOAD DATA
# ==========================================

@st.cache_data
def load_data():

    customers = pd.read_csv("data/customers.csv")

    predictions = pd.read_csv(
        "data/uplift_predictions.csv"
    )

    evaluation = pd.read_csv(
        "data/evaluation_results.csv"
    )

    strategies = pd.read_csv(
        "data/strategy_comparison.csv"
    )

    recommended = pd.read_csv(
        "data/recommended_customers.csv"
    )

    return (
        customers,
        predictions,
        evaluation,
        strategies,
        recommended
    )


try:

    (
        customers,
        predictions,
        evaluation,
        strategies,
        recommended
    ) = load_data()

except Exception as e:

    st.error(
        "Unable to load project data. "
        "Please run generate_data.py, "
        "train_model.py and evaluate.py first."
    )

    st.exception(e)

    st.stop()


# ==========================================
# 3. SIDEBAR
# ==========================================

st.sidebar.title("🚀 CausalLift AI")

st.sidebar.write(
    "AI-Powered Customer Retention Platform"
)

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard Overview",
        "Customer Analysis",
        "Uplift Predictions",
        "Recommended Customers",
        "Strategy Comparison"
    ]
)

st.sidebar.divider()

st.sidebar.info(
    "Dataset: 5,000 synthetic customers"
)


# ==========================================
# 4. DASHBOARD OVERVIEW
# ==========================================

if page == "Dashboard Overview":

    st.title("📊 Customer Retention Dashboard")

    st.write(
        "Analyze customer behavior, predict renewal "
        "probabilities and identify customers who "
        "may benefit most from retention offers."
    )

    total_customers = len(customers)

    renewal_rate = (
        customers["renewed"].mean() * 100
    )

    offer_rate = (
        customers["offer_received"].mean() * 100
    )

    average_uplift = (
        predictions["predicted_uplift"].mean() * 100
    )

    # KPI cards

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Customers",
        f"{total_customers:,}"
    )

    col2.metric(
        "Renewal Rate",
        f"{renewal_rate:.2f}%"
    )

    col3.metric(
        "Customers Offered",
        f"{customers['offer_received'].sum():,}"
    )

    col4.metric(
        "Average Predicted Uplift",
        f"{average_uplift:.2f} pp"
    )

    st.divider()

    # Customer renewal distribution

    left, right = st.columns(2)

    with left:

        st.subheader("Customer Renewal Distribution")

        renewal_data = customers[
            "renewed"
        ].value_counts().rename(
            index={
                0: "Not Renewed",
                1: "Renewed"
            }
        ).reset_index()

        renewal_data.columns = [
            "Status",
            "Customers"
        ]

        fig = px.pie(
            renewal_data,
            names="Status",
            values="Customers",
            hole=0.45,
            title="Renewal Status"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    with right:

        st.subheader("Offer Distribution")

        offer_data = customers[
            "offer_received"
        ].value_counts().rename(
            index={
                0: "No Offer",
                1: "Offer Received"
            }
        ).reset_index()

        offer_data.columns = [
            "Offer Status",
            "Customers"
        ]

        fig = px.bar(
            offer_data,
            x="Offer Status",
            y="Customers",
            color="Offer Status",
            title="Offer Distribution"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    st.divider()

    st.subheader("Subscription Plan Distribution")

    plan_data = customers[
        "plan_type"
    ].value_counts().reset_index()

    plan_data.columns = [
        "Subscription Plan",
        "Customers"
    ]

    fig = px.bar(
        plan_data,
        x="Subscription Plan",
        y="Customers",
        color="Subscription Plan",
        title="Customers by Subscription Plan"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )


# ==========================================
# 5. CUSTOMER ANALYSIS
# ==========================================

elif page == "Customer Analysis":

    st.title("👥 Customer Analysis")

    st.write(
        "Explore customer characteristics "
        "and subscription behavior."
    )

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("Customer Tenure")

        fig = px.histogram(
            customers,
            x="tenure",
            nbins=30,
            title="Customer Tenure Distribution"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    with col2:

        st.subheader("Monthly Usage")

        fig = px.histogram(
            customers,
            x="monthly_usage",
            nbins=30,
            title="Monthly Usage Distribution"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    st.subheader("Customer Records")

    st.dataframe(
        customers.drop(
            columns=[
                "true_p0",
                "true_p1",
                "true_uplift",
                "true_propensity"
            ],
            errors="ignore"
        ),
        use_container_width=True
    )


# ==========================================
# 6. UPLIFT PREDICTIONS
# ==========================================

elif page == "Uplift Predictions":

    st.title("🎯 Customer Uplift Predictions")

    st.write(
        "Compare predicted renewal probability "
        "with and without retention offers."
    )

    col1, col2 = st.columns(2)

    with col1:

        fig = px.histogram(
            predictions,
            x="predicted_uplift",
            nbins=35,
            title="Predicted Customer Uplift Distribution"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    with col2:

        fig = px.scatter(
            predictions,
            x="predicted_p0",
            y="predicted_p1",
            color="predicted_uplift",
            title="Renewal Probability Comparison",
            labels={
                "predicted_p0": "Without Offer",
                "predicted_p1": "With Offer"
            }
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    st.subheader("Customer Uplift Scores")

    st.dataframe(
        predictions.sort_values(
            "predicted_uplift",
            ascending=False
        ),
        use_container_width=True
    )


# ==========================================
# 7. RECOMMENDED CUSTOMERS
# ==========================================

elif page == "Recommended Customers":

    st.title("⭐ Recommended Customers")

    st.write(
        "Customers selected using the highest "
        "predicted uplift scores."
    )

    st.metric(
        "Recommended Customers",
        f"{len(recommended):,}"
    )

    st.caption(
        "This is 20% of the held-out test customers "
        "evaluated by the model, not 20% of all 5,000."
    )

    display_recommended = recommended.drop(
        columns=[
            "true_p0",
            "true_p1",
            "true_uplift",
            "true_propensity"
        ],
        errors="ignore"
    )

    st.dataframe(
        display_recommended,
        use_container_width=True
    )

    st.download_button(
        label="Download Recommended Customers",
        data=display_recommended.to_csv(
            index=False
        ),
        file_name="recommended_customers.csv",
        mime="text/csv"
    )


# ==========================================
# 8. STRATEGY COMPARISON
# ==========================================

elif page == "Strategy Comparison":

    st.title("📈 Retention Strategy Comparison")

    st.write(
        "Compare three strategies for selecting "
        "customers for retention offers."
    )

    st.dataframe(
        strategies.round(4),
        use_container_width=True
    )

    fig = px.bar(
        strategies,
        x="Strategy",
        y="Expected Incremental Renewals",
        color="Strategy",
        title="Expected Incremental Renewals by Strategy"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    fig = px.bar(
        strategies,
        x="Strategy",
        y="Average True Uplift",
        color="Strategy",
        title="Average True Uplift by Strategy"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.info(
        "True uplift is available here only because "
        "this is a synthetic evaluation dataset. "
        "In real customer data, individual true "
        "uplift is not directly observable."
    )


# ==========================================
# 9. FOOTER
# ==========================================

st.sidebar.divider()

st.sidebar.caption(
    "CausalLift AI | Customer Retention Project"
)

st.sidebar.caption(
    "Built with Python, Scikit-learn and Streamlit"
)