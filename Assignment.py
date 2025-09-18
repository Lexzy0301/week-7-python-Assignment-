# Load and Explore the Dataset
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris

# Load dataset (Iris sales dataset from sklearn for demonstration)
try:
    iris = load_iris(as_frame=True)
    df = iris.frame
    print("✅ Dataset loaded successfully!")
except FileNotFoundError:
    print("❌ Error: Dataset not found!")

# Show first rows
print("\n🔎 First 5 rows of the dataset:")
print(df.head())

# Check structure
print("\n📐 Dataset info:")
print(df.info())

# Check missing values
print("\n❓ Missing values in dataset:")
print(df.isnull().sum())

# Clean dataset (if missing values exist)
df = df.dropna()


# Basic statistics
print("\n📊 Basic Statistics:")
print(df.describe())

# Grouping by categorical column ("target" = species in iris dataset)
grouped = df.groupby("target").mean()
print("\n📊 Average values by species:")
print(grouped)

# Simple finding
print("\n💡 Finding: Iris-Virginica generally has larger petal length/width than other species.")

# Set style
sns.set(style="whitegrid")

#Line Chart (Trends over index, e.g., sepal length over samples)
plt.figure(figsize=(8,5))
plt.plot(df.index, df["sepal length (cm)"], label="Sepal Length", color="blue")
plt.title("Line Chart: Sepal Length over Samples")
plt.xlabel("Sample Index")
plt.ylabel("Sepal Length (cm)")
plt.legend()
plt.show()

#Bar Chart (Average petal length per species)
plt.figure(figsize=(8,5))
sns.barplot(x="target", y="petal length (cm)", data=df, estimator="mean", palette="Blues_d")
plt.title("Bar Chart: Avg Petal Length per Species")
plt.xlabel("Species")
plt.ylabel("Petal Length (cm)")
plt.show()

#Histogram (Distribution of sepal width)
plt.figure(figsize=(8,5))
plt.hist(df["sepal width (cm)"], bins=15, color="green", edgecolor="black")
plt.title("Histogram: Sepal Width Distribution")
plt.xlabel("Sepal Width (cm)")
plt.ylabel("Frequency")
plt.show()

#Scatter Plot (Sepal Length vs Petal Length)
plt.figure(figsize=(8,5))
sns.scatterplot(x="sepal length (cm)", y="petal length (cm)", hue="target", palette="Set1", data=df)
plt.title("Scatter Plot: Sepal Length vs Petal Length")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Petal Length (cm)")
plt.legend(title="Species")
plt.show()


print("\n📌 Observations:")
print("1. Petal length/width is highly distinguishing between species (Virginica has the longest petals).")
print("2. Sepal width shows a relatively normal distribution across species.")
print("3. Clear positive correlation between sepal length and petal length.")
print("4. Data is clean and balanced across species, no missing values.")
