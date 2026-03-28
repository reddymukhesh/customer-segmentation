
# ================================================================
# PROJECT: Customer Segmentation Using Machine Learning
# Algorithm: K-Means Clustering (Unsupervised ML)
# Dataset: Mall Customers (download from Kaggle)
# Libraries: NumPy, Pandas, Scikit-learn, Matplotlib, Seaborn
# ================================================================


# ────────────────────────────────────────
# STEP 1: IMPORT LIBRARIES
# ────────────────────────────────────────
# numpy  → fast vectorized math on arrays (no slow Python loops)
# pandas → load CSV, explore data, handle missing values
# matplotlib/seaborn → visualize clusters
# StandardScaler → scale features so K-Means treats them equally
# KMeans → the clustering algorithm
# silhouette_score → measure how good the clusters are

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score


# ────────────────────────────────────────
# STEP 2: LOAD AND EXPLORE THE DATASET
# ────────────────────────────────────────
# Dataset: 200 mall customers with 5 columns:
# CustomerID, Genre, Age, Annual Income (k$), Spending Score (1-100)
# Download: https://www.kaggle.com/datasets/vjchoudhary7/customer-segmentation-tutorial

df = pd.read_csv('/home/mukhesh/Downloads/Mall_Customers.csv')

print("=" * 50)
print("STEP 2: DATASET EXPLORATION")
print("=" * 50)

print("\nFirst 5 rows:")
print(df.head())

print(f"\nShape: {df.shape}")
# Expected output: (200, 5)
# 200 customers, 5 columns

print("\nData Types and Non-Null Count:")
df.info()
# Tells us if any column is wrong type (e.g., numbers stored as text)

print("\nStatistical Summary:")
print(df.describe())
# Shows: count, mean, std, min, 25%, 50%, 75%, max
# Use this to spot outliers or impossible values


# ────────────────────────────────────────
# STEP 3: HANDLE MISSING VALUES
# ────────────────────────────────────────
# In real-world data, missing values (NaN) are very common.
# ML algorithms break or give wrong results if NaN values exist.
# 
# Strategy:
#   Numerical columns → fill with MEDIAN (not mean)
#   Reason: median is ROBUST TO OUTLIERS.
#   Example: if 99 people earn $50k and 1 earns $1M,
#     mean = ~$59k (skewed by outlier)
#     median = $50k (unaffected — middle value)
#
#   Categorical columns → fill with MODE (most frequent value)
#   Reason: you can't average "Male" and "Female"

print("\n" + "=" * 50)
print("STEP 3: MISSING VALUES")
print("=" * 50)

print("\nMissing values before fix:")
print(df.isnull().sum())

# Fill numerical columns with median
numerical_cols = ['Age', 'Annual Income (k$)', 'Spending Score (1-100)']
for col in numerical_cols:
    median_val = df[col].median()
    df[col] = df[col].fillna(median_val)

# Fill categorical column with mode
df['Genre'] = df['Genre'].fillna(df['Genre'].mode()[0])

print("\nMissing values after fix (all should be 0):")
print(df.isnull().sum())


# ────────────────────────────────────────
# STEP 4: FEATURE SELECTION + NUMPY CONVERSION
# ────────────────────────────────────────
# We select only meaningful features for clustering.
# CustomerID is just a row number — no predictive value.
#
# .values converts pandas DataFrame → NumPy array
# WHY? NumPy vectorized operations are 10-100x faster than
# Python loops. Operations like np.mean() run on the entire
# array at once using optimized C code internally.
#
# dtype=float ensures all values are floating-point numbers,
# which is required for distance calculations in K-Means.

print("\n" + "=" * 50)
print("STEP 4: FEATURE SELECTION")
print("=" * 50)

features = ['Age', 'Annual Income (k$)', 'Spending Score (1-100)']
X = df[features].values
X = np.array(X, dtype=float)

print(f"\nFeature matrix shape: {X.shape}")
# Expected: (200, 3)

# NumPy vectorized operations — no loops needed
print("\nFeature means (via NumPy vectorization):")
print(np.round(np.mean(X, axis=0), 2))
# axis=0 means "calculate going down each column"
# result: [mean_age, mean_income, mean_spending_score]


# ────────────────────────────────────────
# STEP 5: FEATURE SCALING (STANDARDSCALER)
# ────────────────────────────────────────
# THIS IS THE MOST CRITICAL PREPROCESSING STEP FOR K-MEANS.
#
# K-Means finds clusters using EUCLIDEAN DISTANCE.
# Problem: features have very different ranges:
#   Age:           18 to 70  (range: 52)
#   Annual Income: 15 to 137 (range: 122 — much larger)
#   Spending Score: 1 to 100 (range: 99)
#
# Without scaling, Annual Income dominates the distance calculation.
# Age and Spending Score get nearly ignored.
# The resulting clusters would be almost entirely based on income — WRONG.
#
# StandardScaler formula: z = (x - mean) / std
# After scaling: every feature has mean=0 and std=1.
# Now a 1-unit change means the same thing across ALL features.
#
# Why StandardScaler over MinMaxScaler?
#   MinMaxScaler compresses to [0,1] but is sensitive to outliers.
#   One extreme value shrinks all other values.
#   StandardScaler handles outliers more gracefully.

print("\n" + "=" * 50)
print("STEP 5: FEATURE SCALING")
print("=" * 50)

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
# fit_transform = fit (calculate mean & std) + transform (apply formula) in one step

print("\nBefore scaling — Column ranges:")
print(f"  Age:            {X[:,0].min():.1f} to {X[:,0].max():.1f}")
print(f"  Annual Income:  {X[:,1].min():.1f} to {X[:,1].max():.1f}")
print(f"  Spending Score: {X[:,2].min():.1f} to {X[:,2].max():.1f}")

print("\nAfter scaling — Mean (should be ~0):")
print("  ", np.round(np.mean(X_scaled, axis=0), 4))

print("\nAfter scaling — Std (should be ~1):")
print("  ", np.round(np.std(X_scaled, axis=0), 4))


# ────────────────────────────────────────
# STEP 6: ELBOW METHOD — FIND OPTIMAL K
# ────────────────────────────────────────
# K-Means requires us to specify K (number of clusters) in advance.
# But how do we know the right K? We use the ELBOW METHOD.
#
# Process:
#   1. Train K-Means with K = 1, 2, 3, ..., 10
#   2. Record INERTIA for each K
#      Inertia = sum of squared distances from each point to its cluster center
#      Lower inertia = tighter, better clusters
#   3. Plot inertia vs K — look for the "elbow" where the
#      decrease in inertia slows sharply. That's our optimal K.
#
# Also plot Silhouette Score to double-confirm:
#   Silhouette closer to 1.0 = better separated clusters

print("\n" + "=" * 50)
print("STEP 6: FINDING OPTIMAL K (ELBOW METHOD)")
print("=" * 50)

inertia_values = []
silhouette_values = []
K_range = range(2, 11)

for k in K_range:
    km = KMeans(
        n_clusters=k,
        init='k-means++',  # spreads initial centroids far apart — better start
        n_init=10,          # run 10 times, keep best — protects against bad luck
        max_iter=300,       # stop after 300 updates if not converged
        random_state=42     # same seed = same result every time (reproducibility)
    )
    km.fit(X_scaled)
    inertia_values.append(km.inertia_)
    silhouette_values.append(silhouette_score(X_scaled, km.labels_))
    print(f"  K={k}: Inertia={km.inertia_:.2f}, Silhouette={silhouette_values[-1]:.4f}")

# Plot both charts side by side
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].plot(list(K_range), inertia_values, 'bo-', linewidth=2, markersize=8)
axes[0].axvline(x=5, color='red', linestyle='--', alpha=0.7, label='Optimal K=5')
axes[0].set_xlabel('Number of Clusters K')
axes[0].set_ylabel('Inertia (WCSS)')
axes[0].set_title('Elbow Method — Find Optimal K')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

axes[1].plot(list(K_range), silhouette_values, 'rs-', linewidth=2, markersize=8)
axes[1].set_xlabel('Number of Clusters K')
axes[1].set_ylabel('Silhouette Score')
axes[1].set_title('Silhouette Score vs K')
axes[1].grid(True, alpha=0.3)

plt.suptitle('Determining Optimal Number of Clusters', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.show()


# ────────────────────────────────────────
# STEP 7: TRAIN FINAL K-MEANS MODEL (K=5)
# ────────────────────────────────────────
# From the elbow curve we determined K=5 is optimal.
# Now we train the final model and assign each customer
# to one of 5 clusters using .labels_
#
# .labels_ gives an array like [2, 0, 4, 1, 3, 2, ...]
# Each number is the cluster ID for that customer row.
# We add this as a new column 'Cluster' to our DataFrame.

print("\n" + "=" * 50)
print("STEP 7: TRAINING FINAL MODEL")
print("=" * 50)

OPTIMAL_K = 5

kmeans = KMeans(
    n_clusters=OPTIMAL_K,
    init='k-means++',
    n_init=10,
    max_iter=300,
    random_state=42
)
kmeans.fit(X_scaled)

df['Cluster'] = kmeans.labels_

final_score = silhouette_score(X_scaled, kmeans.labels_)
print(f"\nFinal Silhouette Score: {final_score:.4f}")
# >0.4 is decent | >0.6 is good | mall dataset gives ~0.44-0.55

print("\nNumber of customers in each cluster:")
print(df['Cluster'].value_counts().sort_index())


# ────────────────────────────────────────
# STEP 8: ANALYZE CLUSTER PROFILES
# ────────────────────────────────────────
# Cluster numbers (0-4) are meaningless alone.
# We calculate the average Age, Income, and Spending Score
# per cluster to understand what each group actually represents.
# This is where we turn math into business strategy.

print("\n" + "=" * 50)
print("STEP 8: CLUSTER ANALYSIS")
print("=" * 50)

cluster_profile = df.groupby('Cluster')[
    ['Age', 'Annual Income (k$)', 'Spending Score (1-100)']
].mean().round(1)

cluster_profile['Count'] = df.groupby('Cluster').size()
print("\nCluster Profiles:")
print(cluster_profile)

# Name the clusters (numbers depend on your run — adjust as needed)
cluster_names = {
    0: 'Low Income, Low Spending   (Budget-Conscious)',
    1: 'High Income, Low Spending  (Careful Spenders)',
    2: 'High Income, High Spending (VIP Customers)',
    3: 'Low Income, High Spending  (Impulsive Buyers)',
    4: 'Average Income, Avg Score  (Standard Customers)'
}

print("\nBusiness Interpretation:")
for k, v in cluster_names.items():
    print(f"  Cluster {k}: {v}")


# ────────────────────────────────────────
# STEP 9: VISUALIZE THE CLUSTERS
# ────────────────────────────────────────
# We plot Income vs Spending Score colored by cluster.
# This is the classic visualization for this project.
# 
# We also inverse_transform() the cluster centers
# to convert them from scaled space back to original
# (real dollar and score values) before plotting.

print("\n" + "=" * 50)
print("STEP 9: VISUALIZATIONS")
print("=" * 50)

colors = ['#e74c3c', '#2980b9', '#27ae60', '#f39c12', '#8e44ad']

# --- CHART 1: Scatter Plot ---
plt.figure(figsize=(11, 7))
for cid in range(5):
    mask = df['Cluster'] == cid
    plt.scatter(
        df[mask]['Annual Income (k$)'],
        df[mask]['Spending Score (1-100)'],
        c=colors[cid],
        label=cluster_names[cid],
        s=100, alpha=0.8,
        edgecolors='white', linewidth=0.5
    )

centers = scaler.inverse_transform(kmeans.cluster_centers_)
plt.scatter(centers[:, 1], centers[:, 2],
             c='black', marker='X', s=250,
             label='Cluster Centers', zorder=10)

plt.xlabel('Annual Income (k$)', fontsize=13)
plt.ylabel('Spending Score (1-100)', fontsize=13)
plt.title('Customer Segmentation — K-Means Clustering', fontsize=15, fontweight='bold')
plt.legend(bbox_to_anchor=(1.02, 1), loc='upper left')
plt.tight_layout()
plt.show()

# --- CHART 2: Cluster Profile Heatmap ---
plt.figure(figsize=(9, 4))
hm = df.groupby('Cluster')[
    ['Age', 'Annual Income (k$)', 'Spending Score (1-100)']
].mean()
sns.heatmap(hm, annot=True, fmt='.1f',
             cmap='YlOrRd', linewidths=0.5, cbar=True)
plt.title('Heatmap: Average Feature Values per Cluster',
          fontsize=13, fontweight='bold')
plt.tight_layout()
plt.show()


# ────────────────────────────────────────
# DONE! FINAL SUMMARY
# ────────────────────────────────────────

print("\n" + "=" * 50)
print("PROJECT COMPLETE — SUMMARY")
print("=" * 50)
print(f"  Dataset:           200 Mall Customers")
print(f"  Algorithm:         K-Means Clustering")
print(f"  Optimal Clusters:  K = {OPTIMAL_K}")
print(f"  Silhouette Score:  {final_score:.4f}")
print(f"  Key Insight:       5 distinct customer groups identified")
print(f"  Business Value:    Enables targeted marketing per segment")
print("=" * 50)
