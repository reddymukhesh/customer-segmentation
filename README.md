nano README.md
```
This opens a text editor inside the terminal. Type or paste this:
```
# Customer Segmentation Using Machine Learning

## Overview
Groups 200 mall customers into 5 segments using K-Means Clustering
based on Age, Annual Income, and Spending Score.

## Libraries
- Python, NumPy, Pandas, Scikit-learn, Matplotlib, Seaborn

## Algorithm
K-Means Clustering (Unsupervised Machine Learning)

## Dataset
Mall Customers dataset from Kaggle (200 rows, 5 columns)

## Steps
1. Data Loading and Exploration
2. Missing Value Handling (Median imputation)
3. Feature Scaling (StandardScaler)
4. Optimal K via Elbow Method + Silhouette Score
5. K-Means Clustering with K=5
6. Cluster Analysis and Visualization

## Results
5 customer segments identified:
- VIP Customers (High Income, High Spending)
- Careful Spenders (High Income, Low Spending)
- Impulsive Buyers (Low Income, High Spending)
- Budget-Conscious (Low Income, Low Spending)
- Standard Customers (Average Income, Average Spending)
