# ============================================
# Day 13 - Inferential Statistics & A/B Testing
# ============================================

import pandas as pd
from scipy.stats import ttest_ind

# ==========================
# LOAD DATA
# ==========================

orders = pd.read_csv("Capstone Orders.csv")
customers = pd.read_csv("Capstone Customers.csv")

# ==========================
# CHECK DATA
# ==========================

print("Orders Shape:", orders.shape)
print("Customers Shape:", customers.shape)

print("\nMissing Values in Orders")
print(orders.isnull().sum())

print("\nMissing Values in Customers")
print(customers.isnull().sum())

# ==========================
# CLEAN ORDERS TABLE
# ==========================

# Remove duplicate rows
orders = orders.drop_duplicates()

# Fix Category names
orders["Category"] = orders["Category"].str.strip()
orders["Category"] = orders["Category"].str.title()

# Fill missing Sales values
orders["Sales"] = orders["Sales"].fillna(
    orders["Sales"].median()
)

# Fill missing Profit values
orders["Profit"] = orders["Profit"].fillna(
    orders["Profit"].median()
)

# Convert negative quantity to positive
orders["Quantity"] = orders["Quantity"].abs()

# Convert OrderDate into date format
orders["OrderDate"] = pd.to_datetime(
    orders["OrderDate"]
)

# Remove duplicate OrderID
orders = orders.drop_duplicates(
    subset="OrderID"
)

print("\nOrders Cleaned Successfully")

# ==========================
# CLEAN CUSTOMERS TABLE
# ==========================

# Remove duplicate rows
customers = customers.drop_duplicates()

# Remove spaces from Region
customers["Region"] = customers["Region"].str.strip()

# Fix Region names
customers["Region"] = customers["Region"].str.title()

# Fill missing Region
customers["Region"] = customers["Region"].fillna(
    customers["Region"].mode()[0]
)

# Fill missing Segment
customers["Segment"] = customers["Segment"].fillna(
    customers["Segment"].mode()[0]
)

# Convert JoinDate into date format
customers["JoinDate"] = pd.to_datetime(
    customers["JoinDate"]
)

# Remove duplicate CustomerID
customers = customers.drop_duplicates(
    subset="CustomerID"
)

print("\nCustomers Cleaned Successfully")

# ==========================
# VERIFY CLEANING
# ==========================

print("\nRegions Available")
print(customers["Region"].unique())

print("\nNumber of Regions")
print(customers["Region"].nunique())

# ==========================
# MERGE DATA
# ==========================

df = pd.merge(
    orders,
    customers,
    on="CustomerID",
    how="inner"
)

# ==========================
# CHECK AFTER MERGE
# ==========================

print("\nMerged Shape")
print(df.shape)

print("\nRegions")
print(df["Region"].unique())

print("\nRegion Count")
print(df["Region"].nunique())

print("\nCategories")
print(df["Category"].unique())

print("\nCategory Count")
print(df["Category"].nunique())

# ==========================
# FINAL CHECK
# ==========================

print("\nMissing Values After Cleaning")
print(df.isnull().sum())

# =====================================================
# PART A - SAMPLING
# =====================================================

print("\n" + "="*50)
print("PART A - SAMPLING")
print("="*50)

#------------------------------------------------------
# Sample 1
#------------------------------------------------------

sample1 = df.sample(n=50, random_state=1)
sample1_mean = sample1["Sales"].mean()

#------------------------------------------------------
# Sample 2
#------------------------------------------------------

sample2 = df.sample(n=50, random_state=42)
sample2_mean = sample2["Sales"].mean()

#------------------------------------------------------
# Full Dataset Mean
#------------------------------------------------------

full_mean = df["Sales"].mean()

print("\nMean Sales (Sample 1):", round(sample1_mean, 2))
print("Mean Sales (Sample 2):", round(sample2_mean, 2))
print("Mean Sales (Full Dataset):", round(full_mean, 2))

#------------------------------------------------------
# Written Answer
#------------------------------------------------------

print("\nExplanation:")
print("""
The two sample means are different because each sample contains
different orders selected randomly.

A sample represents only a portion of the population, so its average
may vary from sample to sample.

This shows that relying on a single sample can be misleading, which is
why statisticians often use larger samples and repeated sampling.
""")

# =====================================================
# PART B - COMPARING TWO GROUPS
# =====================================================

print("\n" + "="*50)
print("PART B - COMPARING TWO GROUPS")
print("="*50)

#------------------------------------------------------
# Clean Region values
#------------------------------------------------------

df["Region"] = df["Region"].astype(str).str.strip().str.title()

#------------------------------------------------------
# Choose two regions
#------------------------------------------------------

north = df[df["Region"] == "North"]["Profit"].dropna()
south = df[df["Region"] == "South"]["Profit"].dropna()

print("\nNorth Region Mean Profit:", round(north.mean(), 2))
print("South Region Mean Profit:", round(south.mean(), 2))

#------------------------------------------------------
# T-Test
#------------------------------------------------------

t_stat, p_value = ttest_ind(
    north,
    south,
    equal_var=False
)

print("\nT-Statistic:", round(t_stat, 4))
print("P-Value:", round(p_value, 4))

#------------------------------------------------------
# Interpretation
#------------------------------------------------------

if p_value < 0.05:
    result = "Statistically Significant"
else:
    result = "Not Statistically Significant"

print("\nResult:", result)

print("\nInterpretation:")
if p_value < 0.05:
    print(f"""
The p-value is {p_value:.4f}, which is less than 0.05.

Therefore, we reject the null hypothesis and conclude that
the profit difference between North and South regions is
statistically significant.

However, business importance depends on the actual profit gap.
A statistically significant result does not always mean it has
a large practical impact on business decisions.
""")
else:
    print(f"""
The p-value is {p_value:.4f}, which is greater than 0.05.

Therefore, we fail to reject the null hypothesis and cannot
conclude that the profit difference is statistically significant.

This does not prove the regions are identical; it only means
there is insufficient evidence from the sample.
""")


