
# Implementation of K-Means Clustering
# for Customer Segmentation

# Step 1: Import required libraries
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

print("Libraries Imported Successfully")

# Step 2: Create Customer Dataset
data = {
    'Annual Income': [15, 16, 17, 18, 19, 20,
                      60, 62, 65, 68, 70, 72,
                      25, 27, 30, 32, 35, 38,
                      80, 85, 90, 95, 100, 105],
    'Spending Score': [39, 81, 6, 77, 40, 76,
                       50, 45, 60, 55, 48, 52,
                       30, 35, 32, 38, 40, 42,
                       85, 90, 88, 92, 95, 98]
}

df = pd.DataFrame(data)

print("\nCustomer Dataset:")
print(df)

# Step 3: Select input features
X = df[['Annual Income', 'Spending Score']]

# Step 4: Create K-Means Model
kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)

# Step 5: Train the model
kmeans.fit(X)

# Step 6: Predict customer clusters
df['Cluster'] = kmeans.labels_

print("\nCustomer Segmentation:")
print(df)

# Step 7: Display cluster centers
print("\nCluster Centers:")
print(kmeans.cluster_centers_)

# Step 8: Visualize the clusters
plt.figure(figsize=(8, 5))

plt.scatter(
    X['Annual Income'],
    X['Spending Score'],
    c=kmeans.labels_,
    cmap='rainbow',
    s=100
)

plt.scatter(
    kmeans.cluster_centers_[:, 0],
    kmeans.cluster_centers_[:, 1],
    color='black',
    marker='X',
    s=200,
    label='Centroids'
)

plt.xlabel('Annual Income')
plt.ylabel('Spending Score')
plt.title('K-Means Customer Segmentation')
plt.legend()
plt.show()

print("\nProgram Completed Successfully")
