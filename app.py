import streamlit as st
import pandas as pd
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt
import seaborn as sns
# -----------------------------
# PAGE TITLE
# -----------------------------
st.title("🧠 Smart Pricing Strategy Dashboard")

st.write("Analyze product pricing and predict future sales.")

# -----------------------------
# LOAD DATASET
# -----------------------------
df = pd.read_csv("../data/pricing_data.csv")

# -----------------------------
# CREATE REVENUE COLUMN
# -----------------------------
df["Revenue"] = df["Price"] * df["Units_Sold"]
# KPI CALCULATIONS

total_revenue = df["Revenue"].sum()

avg_rating = df["Rating"].mean()

total_products = df["Product"].nunique()

best_product = df.groupby("Product")["Revenue"].sum().idxmax()

# KPI CARDS

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "💰 Total Revenue",
    f"₹{total_revenue:,}"
)

col2.metric(
    "⭐ Average Rating",
    round(avg_rating, 2)
)

col3.metric(
    "📦 Products",
    total_products
)

col4.metric(
    "🏆 Best Product",
    best_product
)

# -----------------------------
# SHOW DATASET
# -----------------------------
# SIDEBAR FILTER

st.sidebar.title("🔍 Product Filter")

selected_product = st.sidebar.selectbox(
    "Choose Product",
    df["Product"].unique()
)

filtered_df = df[
    df["Product"] == selected_product
]
st.subheader("📊 Dataset")

st.dataframe(filtered_df)

# -----------------------------
# MACHINE LEARNING MODEL
# -----------------------------
X = df[["Price", "Competitor_Price", "Discount"]]

y = df["Units_Sold"]

model = LinearRegression()

model.fit(X, y)

# -----------------------------
# USER INPUTS
# -----------------------------
st.subheader("🎛️ Price Prediction Tool")

price = st.slider(
    "Select Product Price",
    1000,
    70000,
    5000
)

competitor = st.slider(
    "Select Competitor Price",
    1000,
    70000,
    4500
)

discount = st.slider(
    "Select Discount %",
    0,
    50,
    10
)

# -----------------------------
# PREDICTION
# -----------------------------
input_data = pd.DataFrame(
    [[price, competitor, discount]],
    columns=[
        "Price",
        "Competitor_Price",
        "Discount"
    ]
)

prediction = model.predict(input_data)

# -----------------------------
# SHOW PREDICTION
# -----------------------------
st.subheader("📈 Predicted Sales")

st.success(
    f"Expected Units Sold: {int(prediction[0])}"
)

# -----------------------------
# SMART BUSINESS SUGGESTIONS
# -----------------------------
st.subheader("💡 Smart Suggestions")

if price > competitor:
    st.warning(
        "⚠️ Your product price is higher than competitors."
    )

if discount > 20:
    st.info(
        "🔥 High discounts may improve sales."
    )
if prediction[0] > 150:
    st.success(
        "🚀 Excellent sales expected!"
    )

elif prediction[0] > 80:
    st.info(
        "📈 Moderate sales expected."
    )

else:
    st.error(
        "📉 Low sales expected."
    )

# -----------------------------
# REVENUE CHART
# -----------------------------
st.subheader("💰 Revenue Chart")

st.bar_chart(
    df.set_index("Product")["Revenue"]
)
# PIE CHART

st.subheader("🥧 Revenue Contribution")

pie_data = df.groupby(
    "Product"
)["Revenue"].sum()

st.pyplot(
    pie_data.plot.pie(
        autopct="%1.1f%%",
        figsize=(6,6)
    ).figure
)
# HEATMAP

st.subheader("🌡️ Correlation Heatmap")

fig, ax = plt.subplots(figsize=(8,5))

sns.heatmap(
    df.corr(numeric_only=True),
    annot=True,
    cmap="coolwarm",
    ax=ax
)

st.pyplot(fig)
# DOWNLOAD BUTTON

csv = df.to_csv(
    index=False
).encode("utf-8")

st.download_button(
    "📥 Download Report",
    csv,
    "pricing_report.csv",
    "text/csv"
)