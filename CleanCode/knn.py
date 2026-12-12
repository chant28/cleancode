import numpy as np
import numpy.ma as ma
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs

X, y = make_blobs(n_samples = 500, n_features=4, centers=10, random_state=100)

def select_rp(data):
    idx = np.random.randint(data.shape[0])
    return data[idx], idx

def prep_data(data, val):
    rp, idx = select_rp(data)
    rp_y = val[idx]                              

    X_new = np.delete(data, idx, axis=0)
    y_new = np.delete(val, idx, axis=0)
    return rp, rp_y, X_new, y_new, idx

rp, rp_y, X_new, y_new, idx = prep_data(X, y)

nfig = plt.figure(1)
plt.grid(True)
colors = ['red', 'orange', 'yellow','green', 'blue', 'purple', 'indigo', 'violet', 'black', 'brown']
for i in range(len(X)):
    plt.scatter(X[i, 0], X[i, 1], color=colors[y[i]])
plt.scatter(X[idx, 0], X[idx, 1], color="blue")
plt.show()

def distance(p1, p2):
    return np.sqrt(np.sum((p1-p2)**2))

def avg_distance(data, p):
    sum = 0
    for i in range(len(data)):
        sum += distance(p, data[i])
    return sum / len(data)

def pred(data, val, p):
    cats = np.unique(val)
    clusters = [data[val == c] for c in cats]
    distances = [avg_distance(clusters[c], p) for c in range(len(clusters))]
    return cats[np.argmin(distances)]

def test(epochs):
    success = 0
    for _ in range(epochs):
        prep_data(X, y)
        if (pred(X, y, rp) == rp_y):
            success += 1
    print(success / epochs)

test(500)