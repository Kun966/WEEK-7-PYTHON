# ================================================================
# Final Assignment: Analyzing Data with Pandas and Visualizing Results
# Dataset: Iris (built-in from sklearn)
# ================================================================

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris

# ----------------------------
# Task 1: Load and Explore the Dataset
# ----------------------------
try:
    # Load Iris dataset
    iris = load_iris(as_frame=True)
    df = iris.frame  # already a pandas DataFrame
    df['species'] = df['target'].map(dict(enumerate(iris.target_names)))  # add species names

    print("✅ Dataset loaded successfully!")
    print("\n--- First 5 rows ---")
    print(df.head())

    print("\n--- Info ---")
    print(df.info())

    print("\n--- Missing Values ---")
    print(df.isnull().sum())

    # No missing values in Iris, but example cleaning step:
    df = df.dropna()  

except FileNotFoundError:
    print("❌ File not found. Please check the dataset path.")
except Exception as e:
    print("⚠️ An error occurred:", e)

# ----------------------------
# Task 2: Basic Data Analysis
# ----------------------------
print("\n--- Basic Statistics ---")
print(df.describe())

print("\n--- Grouped Statistics (mean of numerical columns per species) ---")
grouped = df.groupby('species').mean()
print(grouped)

# Interesting finding example:
print("\n🔎 Observation: Iris-virginica tends to have the largest sepal/petal measurements.")

# ----------------------------
# Task 3: Data Visualization
# ----------------------------

plt.style.use('seaborn-v0_8')  # nicer style

# 1. Line Chart (trend example: petal length by index, grouped by species)
for species, subset in df.groupby('species'):
    plt.plot(subset.index, subset['petal length (cm)'], label=species)
plt.title("Petal Length Trend by Species")
plt.xlabel("Index")
plt.ylabel("Petal Length (cm)")
plt.legend()
plt.show()

# 2. Bar Chart (average petal length per species)
grouped['petal length (cm)'].plot(kind='bar', color=['teal', 'orange', 'purple'])
plt.title("Average Petal Length by Species")
plt.xlabel("Species")
plt.ylabel("Average Petal Length (cm)")
plt.show()

# 3. Histogram (distribution of sepal width)
df['sepal width (cm)'].plot(kind='hist', bins=20, color='skyblue', edgecolor='black')
plt.title("Distribution of Sepal Width")
plt.xlabel("Sepal Width (cm)")
plt.ylabel("Frequency")
plt.show()

# 4. Scatter Plot (sepal length vs petal length)
colors = {"setosa": "blue", "versicolor": "green", "virginica": "red"}
for species, subset in df.groupby('species'):
    plt.scatter(subset['sepal length (cm)'], subset['petal length (cm)'],
                label=species, color=colors[species])
plt.title("Sepal Length vs Petal Length")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Petal Length (cm)")
plt.legend()
plt.show()

print("\n✅ All visualizations created successfully!")
