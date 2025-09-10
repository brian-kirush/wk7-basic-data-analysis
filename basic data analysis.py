# 📌 Data Analysis and Visualization Assignment
# Author: [Your Name]
# Date: [Submission Date]

# ==============================
# Import Required Libraries
# ==============================
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris

# ==============================
# Task 1: Load and Explore the Dataset
# ==============================

try:
    # Load the Iris dataset
    iris = load_iris(as_frame=True)
    df = iris.frame  # Convert to Pandas DataFrame
    
    print("✅ Dataset loaded successfully!")
except Exception as e:
    print("❌ Error loading dataset:", e)

# Display the first 5 rows
print("\n📌 First 5 Rows of the Dataset:")
print(df.head())

# Check data types and missing values
print("\n📌 Dataset Info:")
print(df.info())

print("\n📌 Missing Values in Each Column:")
print(df.isnull().sum())

# Clean dataset (no missing values in Iris, but example if needed)
df = df.dropna()

# ==============================
# Task 2: Basic Data Analysis
# ==============================

# Basic statistics
print("\n📌 Statistical Summary:")
print(df.describe())

# Grouping by species and computing mean
group_means = df.groupby("target").mean()
print("\n📌 Mean values per species:")
print(group_means)

# Observations
print("\n📌 Observations:")
print("1. Iris-setosa generally has the smallest petal dimensions.")
print("2. Iris-virginica has the largest petals and sepals.")
print("3. Iris-versicolor lies between the two in most features.")

# ==============================
# Task 3: Data Visualization
# ==============================

# Set style
sns.set(style="whitegrid")

# 1️⃣ Line chart - sepal length trend (index vs sepal length)
plt.figure(figsize=(8,5))
plt.plot(df.index, df["sepal length (cm)"], label="Sepal Length")
plt.title("Line Chart: Sepal Length Trend")
plt.xlabel("Index")
plt.ylabel("Sepal Length (cm)")
plt.legend()
plt.show()

# 2️⃣ Bar chart - average petal length per species
plt.figure(figsize=(8,5))
sns.barplot(x="target", y="petal length (cm)", data=df, ci=None, palette="viridis")
plt.title("Bar Chart: Average Petal Length per Species")
plt.xlabel("Species")
plt.ylabel("Average Petal Length (cm)")
plt.show()

# 3️⃣ Histogram - distribution of sepal width
plt.figure(figsize=(8,5))
plt.hist(df["sepal width (cm)"], bins=15, color="skyblue", edgecolor="black")
plt.title("Histogram: Sepal Width Distribution")
plt.xlabel("Sepal Width (cm)")
plt.ylabel("Frequency")
plt.show()

# 4️⃣ Scatter plot - Sepal length vs Petal length
plt.figure(figsize=(8,5))
sns.scatterplot(x="sepal length (cm)", y="petal length (cm)", hue="target", data=df, palette="deep")
plt.title("Scatter Plot: Sepal Length vs Petal Length")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Petal Length (cm)")
plt.legend(title="Species")
plt.show()
