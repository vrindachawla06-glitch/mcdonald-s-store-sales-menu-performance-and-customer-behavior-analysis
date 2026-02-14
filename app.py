import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import re
from scipy import stats
from sklearn.preprocessing import MinMaxScaler

st.set_page_config(page_title="McDonald's Analytics Dashboard", layout="wide")
st.title("🍔 McDonald's Store Sales & Customer Behavior Analytics")

# ---------------------------------------------------
# 1️⃣ Generate Synthetic Dataset (1000 rows)
# ---------------------------------------------------

def generate_mcd_data():
    np.random.seed(42)

    stores = ["Store_A", "Store_B", "Store_C", "Store_D", "Store_E"]
    categories = ["Burger", "Fries", "Beverage", "Dessert", "Combo"]

    dates = pd.date_range("2024-01-01", periods=1000, freq="H")

    df = pd.DataFrame({
        "order_id": range(1, 1001),
        "store": np.random.choice(stores, 1000),
        "order_datetime": np.random.choice(dates, 1000),
        "menu_category": np.random.choice(categories, 1000),
        "item_price": np.random.uniform(2, 15, 1000),
        "quantity": np.random.randint(1, 5, 1000),
        "customer_age": np.random.randint(15, 60, 1000)
    })

    df["total_bill"] = df["item_price"] * df["quantity"]

    # messy column for regex cleaning
    df["store_code"] = df["store"] + "-ID" + df["order_id"].astype(str)

    return df

# ---------------------------------------------------
# 2️⃣ Upload Dataset
# ---------------------------------------------------

uploaded_file = st.file_uploader("Upload McDonald's Dataset (CSV) or use generated data")

if uploaded_file:
    df = pd.read_csv(uploaded_file)
else:
    df = generate_mcd_data()

# ---------------------------------------------------
# 3️⃣ Data Cleaning
# ---------------------------------------------------

df.drop_duplicates(inplace=True)
df.dropna(inplace=True)

df["order_datetime"] = pd.to_datetime(df["order_datetime"])

# Regex: Extract store name
df["clean_store"] = df["store_code"].apply(lambda x: re.findall(r"[A-Za-z_]+", x)[0])

# ---------------------------------------------------
# 4️⃣ Feature Engineering
# ---------------------------------------------------

df["hour"] = df["order_datetime"].dt.hour
df["day_of_week"] = df["order_datetime"].dt.day_name()
df["is_weekend"] = df["day_of_week"].isin(["Saturday", "Sunday"])

df["order_size_flag"] = np.where(df["quantity"] >= 3, "Large Order", "Small Order")

# ---------------------------------------------------
# 5️⃣ Normalization
# ---------------------------------------------------

scaler = MinMaxScaler()
df[["bill_normalized"]] = scaler.fit_transform(df[["total_bill"]])

# ---------------------------------------------------
# Sidebar Filters
# ---------------------------------------------------

store_filter = st.sidebar.multiselect(
    "Select Store",
    df["clean_store"].unique(),
    default=df["clean_store"].unique()
)

df = df[df["clean_store"].isin(store_filter)]

# ---------------------------------------------------
# KPI CARDS
# ---------------------------------------------------

col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Orders", len(df))
col2.metric("Total Revenue", round(df["total_bill"].sum(), 2))
col3.metric("Average Order Value", round(df["total_bill"].mean(), 2))
col4.metric("Avg Items per Order", round(df["quantity"].mean(), 2))

st.markdown("---")

# ---------------------------------------------------
# 1️⃣ Highest Revenue Menu Items
# ---------------------------------------------------

st.subheader("💰 Revenue by Menu Category")

menu_revenue = df.groupby("menu_category")["total_bill"].sum().sort_values(ascending=False)
st.write(menu_revenue)

fig1, ax1 = plt.subplots()
menu_revenue.plot(kind="bar", ax=ax1)
st.pyplot(fig1)

# ---------------------------------------------------
# 2️⃣ Weekend vs Weekday Sales (Hypothesis Test)
# ---------------------------------------------------

st.subheader("📊 Weekend vs Weekday Revenue (T-Test)")

weekend = df[df["is_weekend"] == True]["total_bill"]
weekday = df[df["is_weekend"] == False]["total_bill"]

t_stat, p_value = stats.ttest_ind(weekend, weekday)

st.write("T-Statistic:", round(t_stat, 3))
st.write("P-Value:", round(p_value, 4))

if p_value < 0.05:
    st.success("Weekend revenue is significantly different!")
else:
    st.info("No significant difference between weekend and weekday revenue.")

# ---------------------------------------------------
# 3️⃣ Order Size Impact
# ---------------------------------------------------

st.subheader("📦 Order Size vs Total Bill")

fig2, ax2 = plt.subplots()
sns.boxplot(data=df, x="order_size_flag", y="total_bill", ax=ax2)
st.pyplot(fig2)

correlation = df["quantity"].corr(df["total_bill"])
st.write("Correlation between quantity and total bill:", round(correlation, 2))

# ---------------------------------------------------
# 4️⃣ Peak Sales Hours
# ---------------------------------------------------

st.subheader("⏰ Sales by Hour")

hour_sales = df.groupby("hour")["total_bill"].sum()

fig3, ax3 = plt.subplots()
hour_sales.plot(ax=ax3)
st.pyplot(fig3)

# ---------------------------------------------------
# 5️⃣ Store Performance
# ---------------------------------------------------

st.subheader("🏪 Store Performance Comparison")

store_perf = df.groupby("clean_store")["total_bill"].sum().sort_values()

st.write(store_perf)

fig4, ax4 = plt.subplots()
store_perf.plot(kind="bar", ax=ax4)
st.pyplot(fig4)

low_perf = store_perf.head(2)
st.write("⚠️ Stores needing improvement:")
st.write(low_perf)

