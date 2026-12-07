#ISM2411 Capstone — Retail Analysis
#Author: Jordan Clyne
#Date:   12/06/2024

#Business Questions:
#  1. Was the overall trend in revenue increasing or decreasing over the year?
#  2. Which product category generated the most revenue? Is that consistent through all four quarters?
#  3. How do customer categories differ in terms of average order value?

#AI Disclosure: 
#Microsoft Copilot through VS code was used to assist in troubleshooting issues with GitHub.

import pandas as pd
pd.set_option("display.max_columns", None)
pd.set_option("display.width", None)
import matplotlib.pyplot as plt

print("---Exercise 1: Load---")
DATA_FILE = "data/capstone_retail.csv"
df = pd.read_csv(DATA_FILE)
print("Raw shape:", df.shape)
print(df.head())
df.info()
print(df.isnull().sum())
print(df.describe())

# Observations:
# Shape: 5000 rows, 6 columns
# Column names are not in snake_case and will need to be renamed
# Columns Order Data, Region, and Quantity Sold have non-null counts < 5000, indicating missing values
# Order Date is classified as an object, but should be a datetime type
# Unit Price is classified as an object, but should be a float type
# Max quantity sold is unusually high (9999), which may indicate an outlier or data entry error

print("Exercise 2: Clean---")

# Standardize column names
df.columns = df.columns.str.lower().str.replace(" ", "_")

# Drop rows missing essential information (order_date, product_category)
# Orders without dates cannot be used to analyze trends over time
# Order without product categories cannot be used to analyze sales by category
df = df.dropna(subset=["order_date", "product_category"])

# Parse order_date — coerce bad dates to NaT
# This allows dates to be used for time analysis while identifying and handling invalid dates
df["order_date"] = pd.to_datetime(df["order_date"], errors="coerce")

# Fix unit_price: strip "$" and ",", convert to float
# This allows prices to be used for calculations, which is not possible if they're stored as strings
df["unit_price"] = df["unit_price"].str.replace("$", "", regex=False)
df["unit_price"] = df["unit_price"].str.replace(",", "", regex=False).astype(float)

# Exclude returns (negative unit_price)
# Reason: question focuses on forward sales; returns analyzed separately
df = df[df["unit_price"] >= 0]

# Remove impossible values that describe() reveals
# Reason: a quantity of 9999 is a placeholder someone typed, not a real order
df = df[df["quantity_sold"] != 9999]

# Fill missing quantity_sold with median (low %, aggregate impact minimal)
# This means the data can still be used for analysis without losing too many rows
df["quantity_sold"] = df["quantity_sold"].fillna(df["quantity_sold"].median())

# Fix category typos: case and spaces first, then the misspellings
# that value_counts() shows
df["product_category"] = df["product_category"].str.strip().str.title()

# Prints the counts of each product category to identify typos and inconsistencies
print(df["product_category"].value_counts())
# value_counts() shows that "Electronix" and "Furnitu Re" are typos of "Electronics" and "Furniture", respectively
df["product_category"] = df["product_category"].replace(
    {"Electronix": "Electronics", "Furnitu Re": "Furniture"}
)

# Remove duplicates
df = df.drop_duplicates()

print("Clean shape:", df.shape)

# ---Exercise 3: Derived Columns---
df["revenue"] = df["unit_price"] * df["quantity_sold"]
df["month"] = df["order_date"].dt.month
df["quarter"] = df["order_date"].dt.quarter

print("Exercise 4: Descriptive Summary---")
print("Descriptive Stats (cleaned data):")
print(df.describe())
print("Revenue by Region:")
print(df.groupby("region")["revenue"].sum().sort_values(ascending=False))
print("Revenue by Product Category:")
print(df.groupby("product_category")["revenue"].sum().sort_values(ascending=False))
print("Revenue by Month:")
print(df.groupby("month")["revenue"].sum())   

print("---Business Question 1---")
# Was the overall trend in revenue increasing or decreasing over the year?
print(f"Monthly Revenue:\n{df.groupby('month')['revenue'].sum()}")
print(f"Percentage Change from January to December: {((df.groupby('month')['revenue'].sum().iloc[-1] - df.groupby('month')['revenue'].sum().iloc[0]) / df.groupby('month')['revenue'].sum().iloc[0]) * 100:.2f}%")

plt.figure(figsize=(10, 6))
plt.plot(df.groupby("month")["revenue"].sum(), marker="o")
plt.title("Monthly Revenue Trend")
plt.xlabel("Month")
plt.ylabel("Revenue")
plt.xticks(range(1, 13))
plt.tight_layout()
plt.grid()
plt.savefig("charts/monthly_revenue.png", dpi=150, bbox_inches="tight")
plt.show()

# Analysis: Overall, revenue increased over the year, including a particularly strong increase in Q4.

print("---Business Question 2---")
# Which product categories generated the most and least revenue? Is that consistent through all four quarters?
plt.figure(figsize=(10, 6))
# Group by quarter and product category, then sum revenue
quarterly_revenue = df.groupby(["quarter", "product_category"])["revenue"].sum().unstack()
quarterly_revenue.plot(kind="bar", stacked=True)
print(f"Quarterly Revenue by Product Category:\n{quarterly_revenue}")
print(f"Total Revenue by Product Category:\n{df.groupby('product_category')['revenue'].sum()}")
print(f"Total Revenue: {df['revenue'].sum()}")

plt.title("Quarterly Revenue by Product Category")
plt.xlabel("Quarter")
plt.ylabel("Revenue")
plt.xticks(rotation=0)
plt.tight_layout()  
plt.grid()
plt.savefig("charts/quarterly_revenue_by_category.png", dpi=150, bbox_inches="tight")
plt.show()

# Analysis: Electronics generated the most revenue overall, and it was the top category in each quarter.

print("---Business Question 3---")
# How do customer categories differ in terms of average order value and average order size?
customer_avg_order_value = df.groupby("customer_segment")["revenue"].mean()
customer_order_size = df.groupby("customer_segment")["quantity_sold"].mean()
print("Average Order Value by Customer Segment:")
print(customer_avg_order_value)
print("Average Order Size by Customer Segment:")
print(customer_order_size)

plt.figure(figsize=(10, 6))
customer_avg_order_value.plot(kind="bar", color="skyblue")
plt.title("Average Order Value by Customer Segment")
plt.xlabel("Customer Segment")
plt.ylabel("Average Order Value")
plt.xticks(rotation=45)
plt.tight_layout()
plt.grid()
plt.savefig("charts/avg_order_value_by_segment.png", dpi=150, bbox_inches="tight")
plt.show()

#Analysis: The Corporate segment showed the highest average order value ($648.30) by a significant margin.

print("---Save Cleaned Data---")
df.to_csv("data/clean_data.csv", index=False)
print("\nCapstone complete. Clean data saved to data/clean_data.csv")