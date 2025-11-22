import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import seaborn as sns

np.random.seed(42)
n_samples = 200
df = pd.DataFrame({
    'CustomerID': range(1, n_samples + 1),
    'Gender': np.random.choice(['Male', 'Female'], n_samples),
    'Age': np.random.randint(18, 70, n_samples),
    'Annual Income (k$)': np.concatenate([
        np.random.randint(20, 50, n_samples//4),
        np.random.randint(45, 80, n_samples//2),
        np.random.randint(75, 120, n_samples//4)
    ]),
    'Spending Score (1-100)': np.concatenate([
        np.random.randint(70, 100, n_samples//4),
        np.random.randint(40, 60, n_samples//2),
        np.random.randint(1, 35, n_samples//4)
    ])
})
df = df.sample(frac=1).reset_index(drop=True)

X = df[['Annual Income (k$)', 'Spending Score (1-100)']]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

wcss = []
max_k = 11

for i in range(1, max_k):
    kmeans = KMeans(n_clusters=i, init='k-means++', random_state=42, n_init=10)
    kmeans.fit(X_scaled)
    wcss.append(kmeans.inertia_)

plt.figure(figsize=(10, 6))
plt.plot(range(1, max_k), wcss, marker='o', linestyle='--')
plt.title('Elbow Method')
plt.xlabel('Number of Clusters (K)')
plt.ylabel('WCSS (Inertia)')
plt.grid(True)
plt.show()

optimal_k = 5
kmeans_final = KMeans(n_clusters=optimal_k, init='k-means++', random_state=42, n_init=10)
y_kmeans = kmeans_final.fit_predict(X_scaled)

df['Cluster'] = y_kmeans

plt.figure(figsize=(12, 8))
sns.scatterplot(
    x='Annual Income (k$)', 
    y='Spending Score (1-100)', 
    hue='Cluster', 
    data=df, 
    palette='viridis', 
    s=100,
    alpha=0.8,
    legend='full'
)

centroids = scaler.inverse_transform(kmeans_final.cluster_centers_)
plt.scatter(
    centroids[:, 0],
    centroids[:, 1],
    marker='X', 
    s=300,
    color='red', 
    label='Centroids',
    edgecolors='black'
)

plt.title('Customer Segments using K-Means Clustering (K=5)')
plt.xlabel('Annual Income (k$)')
plt.ylabel('Spending Score (1-100)')
plt.legend(title='Customer Cluster')
plt.grid(True)
plt.show()

cluster_summary = df.groupby('Cluster')[['Annual Income (k$)', 'Spending Score (1-100)']].mean().round(2)
print(cluster_summary)
