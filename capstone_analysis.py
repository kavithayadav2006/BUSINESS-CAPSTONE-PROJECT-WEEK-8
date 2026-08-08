# ==========================================
# Business Capstone Project
# Complete Business Analysis
# ==========================================

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import os
from scipy import stats
from sklearn.linear_model import LinearRegression

# ==========================================
# Create folders
# ==========================================

os.makedirs("visualizations", exist_ok=True)
os.makedirs("reports", exist_ok=True)

# ==========================================
# Load Datasets
# ==========================================

sales = pd.read_csv("data/sales_data.csv")
customers = pd.read_csv("data/customer_churn.csv")

print("Datasets Loaded Successfully!")

# ==========================================
# Data Cleaning
# ==========================================

sales.drop_duplicates(inplace=True)
sales.fillna(0, inplace=True)

customers.drop_duplicates(inplace=True)
customers.fillna(0, inplace=True)

sales.to_csv("data/cleaned_data.csv", index=False)

# ==========================================
# Convert Date
# ==========================================

sales["Date"] = pd.to_datetime(sales["Date"])
sales["Month"] = sales["Date"].dt.strftime("%B")

# ==========================================
# Dataset Information
# ==========================================

print("\n========== SALES DATA ==========")
print(sales.head())

print("\nShape :", sales.shape)

print("\nColumns")
print(sales.columns)

print("\nMissing Values")
print(sales.isnull().sum())

print("\n========== CUSTOMER DATA ==========")
print(customers.head())

print("\nShape :", customers.shape)

# ==========================================
# Business Analysis
# ==========================================

total_revenue = sales["Total_Sales"].sum()
average_revenue = sales["Total_Sales"].mean()
highest_sale = sales["Total_Sales"].max()
lowest_sale = sales["Total_Sales"].min()

best_product = (
    sales.groupby("Product")["Quantity"]
    .sum()
    .idxmax()
)

print("\n========== BUSINESS REPORT ==========")

print(f"Total Revenue : ₹{total_revenue:,.2f}")
print(f"Average Revenue : ₹{average_revenue:,.2f}")
print(f"Highest Sale : ₹{highest_sale:,.2f}")
print(f"Lowest Sale : ₹{lowest_sale:,.2f}")
print(f"Best Selling Product : {best_product}")

# ==========================================
# Customer Analysis
# ==========================================

total_customers = len(customers)

average_monthly = customers["MonthlyCharges"].mean()

average_total = customers["TotalCharges"].mean()

churn_rate = customers["Churn"].mean() * 100

print("\n========== CUSTOMER REPORT ==========")

print("Total Customers :", total_customers)
print(f"Average Monthly Charge : ₹{average_monthly:.2f}")
print(f"Average Total Charge : ₹{average_total:.2f}")
print(f"Customer Churn Rate : {churn_rate:.2f}%")

# ==========================================
# Descriptive Statistics
# ==========================================

print("\n========== DESCRIPTIVE STATISTICS ==========")

print(sales["Total_Sales"].describe())

# ==========================================
# Correlation
# ==========================================

correlation = sales[
    ["Quantity", "Price", "Total_Sales"]
].corr()

print("\n========== CORRELATION ==========")

print(correlation)

# ==========================================
# Hypothesis Test
# ==========================================

east = sales[sales["Region"] == "East"]["Total_Sales"]
west = sales[sales["Region"] == "West"]["Total_Sales"]

t_stat, p_value = stats.ttest_ind(east, west)

print("\n========== HYPOTHESIS TEST ==========")

print("T Statistic :", t_stat)
print("P Value :", p_value)

# ==========================================
# Regression
# ==========================================

X = sales[["Quantity"]]
Y = sales["Total_Sales"]

model = LinearRegression()

model.fit(X, Y)

r2 = model.score(X, Y)

print("\nRegression R² :", round(r2, 4))

# ==========================================
# BAR CHART
# ==========================================

product_sales = sales.groupby("Product")["Total_Sales"].sum()

plt.figure(figsize=(8,5))
product_sales.plot(kind="bar")
plt.title("Sales by Product")
plt.xlabel("Product")
plt.ylabel("Total Sales")
plt.tight_layout()
plt.savefig("visualizations/sales_bar.png")
plt.close()

# ==========================================
# LINE CHART
# ==========================================

daily_sales = sales.groupby("Date")["Total_Sales"].sum()

plt.figure(figsize=(8,5))
daily_sales.plot()
plt.title("Sales Trend")
plt.xlabel("Date")
plt.ylabel("Total Sales")
plt.tight_layout()
plt.savefig("visualizations/sales_line.png")
plt.close()

# ==========================================
# PIE CHART
# ==========================================

region_sales = sales.groupby("Region")["Total_Sales"].sum()

plt.figure(figsize=(6,6))
plt.pie(
    region_sales,
    labels=region_sales.index,
    autopct="%1.1f%%"
)
plt.title("Sales by Region")
plt.savefig("visualizations/sales_pie.png")
plt.close()

# ==========================================
# HEATMAP
# ==========================================

plt.figure(figsize=(6,5))

sns.heatmap(
    correlation,
    annot=True,
    cmap="Blues"
)

plt.title("Correlation Heatmap")

plt.tight_layout()

plt.savefig("visualizations/correlation_heatmap.png")

plt.close()

# ==========================================
# CHURN CHART
# ==========================================

plt.figure(figsize=(6,4))

customers["Churn"].value_counts().plot(
    kind="bar"
)

plt.title("Customer Churn")

plt.xlabel("Churn")

plt.ylabel("Customers")

plt.tight_layout()

plt.savefig("visualizations/churn_chart.png")

plt.close()

# ==========================================
# INTERACTIVE DASHBOARD
# ==========================================

fig = px.bar(
    sales,
    x="Product",
    y="Total_Sales",
    color="Region",
    title="Interactive Sales Dashboard"
)

fig.write_html("visualizations/dashboard.html")

# ==========================================
# EXECUTIVE SUMMARY
# ==========================================

with open(
    "reports/executive_summary.md",
    "w",
    encoding="utf-8"
) as file:

    file.write("# Executive Summary\n\n")

    file.write(
        f"Total Revenue : ₹{total_revenue:,.2f}\n\n"
    )

    file.write(
        f"Best Product : {best_product}\n\n"
    )

    file.write(
        f"Customer Churn Rate : {churn_rate:.2f}%\n\n"
    )

    file.write(
        "Recommendation:\n"
    )

    file.write(
        "- Focus on best-selling products.\n"
    )

    file.write(
        "- Reduce customer churn.\n"
    )

    file.write(
        "- Improve marketing in low-performing regions.\n"
    )

# ==========================================
# TECHNICAL REPORT
# ==========================================

with open(
    "reports/technical_report.md",
    "w",
    encoding="utf-8"
) as file:

    file.write("# Technical Report\n\n")

    file.write(
        "## Dataset Analysis\n\n"
    )

    file.write(str(sales.describe()))

    file.write("\n\n")

    file.write("## Correlation Matrix\n\n")

    file.write(str(correlation))

# ==========================================
# FINAL MESSAGE
# ==========================================

print("\n===================================")
print("Business Capstone Project Completed!")
print("===================================")

print("\nGenerated Files:")

print("✔ sales_bar.png")
print("✔ sales_line.png")
print("✔ sales_pie.png")
print("✔ correlation_heatmap.png")
print("✔ churn_chart.png")
print("✔ dashboard.html")
print("✔ executive_summary.md")
print("✔ technical_report.md")

print("\nCheck the visualizations and reports folders.")