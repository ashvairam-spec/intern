from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
customers = [
    [15, 39],
    [16, 81],
    [17, 6],
    [18, 77],
    [19, 40],
    [20, 76],
    [21, 6],
    [22, 94],
    [23, 3],
    [24, 72]
]
kmeans = KMeans(n_clusters=3, random_state=42)
kmeans.fit(customers)
labels = kmeans.labels_
print("Customer Groups:")
for i, label in enumerate(labels):
    print(f"Customer {i+1}: Cluster {label}")
centers = kmeans.cluster_centers_
x = [point[0] for point in customers]
y = [point[1] for point in customers]

plt.scatter(x, y, c=labels, cmap='rainbow', s=100)
plt.scatter(centers[:, 0], centers[:, 1], color='black', marker='X', s=200)

plt.title("Customer Segmentation using K-Means")
plt.xlabel("Annual Income")
plt.ylabel("Spending Score")

plt.show()