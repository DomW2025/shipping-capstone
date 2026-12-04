

# ============================================================
# SHIPPING AND DELIVERY CAPSTONE
# ============================================================

# 1. IMPORT LIBRARIES

import pandas as pd
import matplotlib.pyplot as plt


# 2. LOAD DATASET

df = pd.read_csv("data/capstone_shipments.csv")

print("ORIGINAL DATASET SIZE")
print(df.shape)


# 3. DATA CLEANING

# Standardize column names
df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")

# Remove exact duplicate rows
original_rows = len(df)

df = df.drop_duplicates()

removed_rows = original_rows - len(df)

print("\nDUPLICATE ROWS REMOVED")
print(removed_rows)

print("\nDATASET SIZE AFTER REMOVING DUPLICATES")
print(df.shape)

print("\nSTANDARDIZED COLUMN NAMES")
print(df.columns.tolist())

# Clean text columns by removing extra spaces
df["warehouse"] = df["warehouse"].str.strip().str.title()
# Standardize carrier names and remove extra spaces
df["carrier"] = df["carrier"].str.strip().str.title()
df["carrier"] = df["carrier"].str.replace(r"\s+", " ", regex=True)
# Correct misspelled carrier name
df["carrier"] = df["carrier"].replace({
    "Costal Express": "Coastal Express"
})
# Investigate unusual shipment quantities
print("\nUNUSUAL SHIPMENT QUANTITIES")

print(df[df["units"].isin([0, 9999])])
df["product_category"] = df["product_category"].str.strip().str.title()




# Convert shipment dates into date format
df["ship_date"] = pd.to_datetime(df["ship_date"], errors="coerce")


# Remove dollar signs and commas from monetary columns
df["order_value"] = df["order_value"].astype(str).str.replace("$", "", regex=False)
df["order_value"] = df["order_value"].str.replace(",", "", regex=False)

df["freight_cost"] = df["freight_cost"].astype(str).str.replace("$", "", regex=False)
df["freight_cost"] = df["freight_cost"].str.replace(",", "", regex=False)


# Convert monetary columns into numbers
df["order_value"] = pd.to_numeric(df["order_value"], errors="coerce")
df["freight_cost"] = pd.to_numeric(df["freight_cost"], errors="coerce")


# Convert shipment quantity and delivery days into numbers
df["units"] = pd.to_numeric(df["units"], errors="coerce")
df["promised_days"] = pd.to_numeric(df["promised_days"], errors="coerce")
df["actual_days"] = pd.to_numeric(df["actual_days"], errors="coerce")


# Display updated data types
print("\nUPDATED COLUMN TYPES")
print(df.dtypes)

# Check for missing values in each column
print("\nMISSING VALUES AFTER CONVERSION")
print(df.isnull().sum())


# Check numerical columns for unusual values
print("\nNUMERICAL DATA SUMMARY")
print(df.describe())


# Check category values
print("\nWAREHOUSE VALUES")
print(df["warehouse"].value_counts(dropna=False))

print("\nCARRIER VALUES")
print(df["carrier"].value_counts(dropna=False))

print("\nPRODUCT CATEGORY VALUES")
print(df["product_category"].value_counts(dropna=False))

# Investigate exact carrier names
print("\nEXACT CARRIER LABELS")

for carrier in sorted(df["carrier"].dropna().unique()):
    print(repr(carrier), "-", len(df[df["carrier"] == carrier]))

# 4. PREPARE DATA FOR ANALYSIS

# Create a column showing whether each shipment was late
# Shipments without actual delivery times are excluded from this calculation
delivery_data = df.dropna(subset=["actual_days", "promised_days"]).copy()

delivery_data["late"] = (
    delivery_data["actual_days"] > delivery_data["promised_days"]
)

# Create a month column using the shipment date
df["ship_month"] = df["ship_date"].dt.month

# Display delivery performance
print("\nDELIVERY PERFORMANCE")
print(delivery_data["late"].value_counts())

print("\nLATE DELIVERY RATE")
print(round(delivery_data["late"].mean() * 100, 2), "%")

# Display the number of shipments available for delivery analysis
print("\nSHIPMENTS AVAILABLE FOR DELIVERY ANALYSIS")
print(len(delivery_data))

# Examine numerical values in more detail
print("\nDETAILED NUMERICAL SUMMARY")

print(df[[
    "units",
    "order_value",
    "freight_cost",
    "promised_days",
    "actual_days"
]].describe().to_string())
# Investigate unusual shipment quantities
# Investigate unusual shipment quantities.
# Zero-unit shipments were retained because they contain order values and freight costs.
# Shipments with 9,999 units were retained as potential outliers because
# there is not enough information to confirm that their values are incorrect.
print("\nSHIPMENTS WITH ZERO UNITS")
print(df[df["units"] == 0].to_string(index=False))

print("\nSHIPMENTS WITH 9999 UNITS")
print(df[df["units"] == 9999].to_string(index=False))

# 4. BUSINESS ANALYSIS

# Business question 1: which carrier is the one who is late most often and is the cheaper option worth it?
# Calculate shipment totals and late deliveries for each carrier
carrier_analysis = delivery_data.groupby("carrier").agg(
    total_shipments=("late", "count"),
    late_shipments=("late", "sum"),
    average_freight_cost=("freight_cost", "mean")
)

# Calculate the percentage of shipments delivered late
carrier_analysis["late_rate"] = (
    carrier_analysis["late_shipments"] /
    carrier_analysis["total_shipments"] * 100
)

# Sort carriers from highest to lowest late-delivery rate
carrier_analysis = carrier_analysis.sort_values(
    by="late_rate", ascending=False
)

print("\nLATE DELIVERIES BY CARRIER")
print(carrier_analysis.round(2))
# Business question 2: which warehouse ships late the most and in which months?
# Calculate delivery performance for each warehouse
warehouse_analysis = delivery_data.groupby("warehouse").agg(
    total_shipments=("late", "count"),
    late_shipments=("late", "sum")
)

# Calculate the late-delivery percentage
warehouse_analysis["late_rate"] = (
    warehouse_analysis["late_shipments"] /
    warehouse_analysis["total_shipments"] * 100
)

# Sort warehouses from highest to lowest late-delivery rate
warehouse_analysis = warehouse_analysis.sort_values(
    by="late_rate", ascending=False
)

print("\nLATE DELIVERIES BY WAREHOUSE")
print(warehouse_analysis.round(2))
# Calculate late deliveries by month
monthly_analysis = delivery_data.dropna(subset=["ship_date"]).copy()

monthly_analysis["ship_month"] = monthly_analysis["ship_date"].dt.month

monthly_results = monthly_analysis.groupby("ship_month").agg(
    total_shipments=("late", "count"),
    late_shipments=("late", "sum")
)

monthly_results["late_rate"] = (
    monthly_results["late_shipments"] /
    monthly_results["total_shipments"] * 100
)

print("\nLATE DELIVERIES BY MONTH")
print(monthly_results.round(2))
# 8. BUSINESS QUESTION 3
# How much freight did on-time guarantees refund?
# Identify shipments with freight refunds
refunds = df[df["freight_cost"] < 0].copy()

# Calculate the total amount refunded
total_refunds = refunds["freight_cost"].sum() * -1

# Calculate the number of refunded shipments
refund_count = len(refunds)

# Calculate refunds by carrier
refunds_by_carrier = refunds.groupby("carrier").agg(
    refund_count=("freight_cost", "count"),
    total_refunded=("freight_cost", "sum")
)

# Convert negative totals into positive refund amounts
refunds_by_carrier["total_refunded"] = (
    refunds_by_carrier["total_refunded"] * -1
)

print("\nFREIGHT REFUND ANALYSIS")
print("Total refunded: $", round(total_refunds, 2))
print("Number of refunded shipments:", refund_count)

print("\nREFUNDS BY CARRIER")
print(refunds_by_carrier.round(2))
# 5. VISUALIZATIONS

# Charts will go here.
# CHART 1: LATE DELIVERY RATE BY CARRIER

plt.figure(figsize=(10, 6))

plt.bar(carrier_analysis.index, carrier_analysis["late_rate"])

plt.title("Late Delivery Rate by Carrier")
plt.xlabel("Carrier")
plt.ylabel("Late Delivery Rate (%)")
plt.xticks(rotation=20)

plt.tight_layout()
plt.savefig("charts/carrier_performance.png")
plt.show()
plt.close()

# CHART 2: LATE DELIVERY RATE BY WAREHOUSE

plt.figure(figsize=(10, 6))

plt.bar(warehouse_analysis.index, warehouse_analysis["late_rate"])

plt.title("Late Delivery Rate by Warehouse")
plt.xlabel("Warehouse")
plt.ylabel("Late Delivery Rate (%)")

plt.tight_layout()
plt.savefig("charts/warehouse_performance.png")
plt.show()
plt.close()

# CHART 3: MONTHLY LATE DELIVERY RATE

plt.figure(figsize=(10, 6))

plt.plot(monthly_results.index, monthly_results["late_rate"], marker="o")

plt.title("Monthly Late Delivery Rate")
plt.xlabel("Month")
plt.ylabel("Late Delivery Rate (%)")
plt.xticks(range(1, 13))

plt.tight_layout()
plt.savefig("charts/monthly_delays.png")
plt.show()
plt.close()

# CHART 4: FREIGHT REFUNDS BY CARRIER

plt.figure(figsize=(10, 6))

plt.bar(refunds_by_carrier.index, refunds_by_carrier["total_refunded"])

plt.title("Freight Refunds by Carrier")
plt.xlabel("Carrier")
plt.ylabel("Total Refunds ($)")
plt.xticks(rotation=20)

plt.tight_layout()
plt.savefig("charts/freight_refunds.png")
plt.show()
plt.close()

# 6. EXPORT CLEAN DATA

# Save cleaned dataset here.
# 10. SAVE CLEANED DATASET

df.to_csv("data/clean_data.csv", index=False)

print("\nCLEANED DATASET SAVED")
print("Final dataset size:", df.shape)