import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs

k = 10
X,y = make_blobs(n_samples = 500,n_features = 2,centers = k,random_state = 100)





clusters = {}
np.random.seed(24)

for idx in range(k):
    rng = np.random.default_rng()
    center = 10*(2 * rng.random(X.shape[1]) - 1)
    points = []
    cluster = {
        'center' : center,
        'points': []
    }

    clusters[idx] = cluster

# Define Euclidean distance:
# √(∑(p1-p2)^2)

def distance(p1, p2):
    return np.sqrt(np.sum((p1-p2)**2))

def assign_clusters(X, clusters):
    for idx in range(len(X)):
        dist = []

        curr_x = X[idx]

        for i in clusters:
            dist.append(distance(curr_x, clusters[i]['center']))
        
        curr_cluster = np.argmin(dist)
        clusters[curr_cluster]['points'].append(curr_x)
    return clusters

def update_clusters(X, clusters):
    for i in clusters:
        points = np.array(clusters[i]['points'])

        if len(points) == 0:
            continue

        clusters[i]['center'] = points.mean(axis=0)
        clusters[i]['points'] = []

    return clusters

def pred_cluster(X, clusters):
    pred = []
    for i in range(X.shape[0]):
        dist = []
        for j in range(k):
            dist.append(distance(X[i],clusters[j]['center']))
        pred.append(np.argmin(dist))
    return pred



for _ in range(10):
    assign_clusters(X, clusters)
    update_clusters(X, clusters)

assign_clusters(X, clusters)

y_hat = np.array(pred_cluster(X, clusters))


fig = plt.figure(0)
plt.grid(True)
labels = y_hat
colors = ['red', 'orange', 'yellow','green', 'blue', 'purple', 'indigo', 'violet', 'black', 'brown']
for i in range(len(X)):
    plt.scatter(X[i, 0], X[i, 1], color=colors[labels[i]])
plt.show()

nfig = plt.figure(1)
plt.grid(True)
for i in range(len(X)):
    plt.scatter(X[i, 0], X[i, 1], color=colors[y[i]])
plt.show()

y_hat = y_hat.reshape(-1, 1)

dataset = np.hstack([X, y_hat])
print(dataset)