import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import make_classification

X, y = make_classification(100, 3, 2, 1, 0, 4, 1)

print(X)
nfig = plt.figure()
ax = nfig.add_subplot(projection='3d')
colors = ['red', 'orange', 'yellow','green', 'blue', 'purple', 'indigo', 'violet', 'black', 'brown']
for i in range(len(X)):
    ax.scatter(X[i, 0], X[i, 1], X[i,2], color=colors[y[i]])
plt.show()

def sigmoid(x):
    return 1/(1+np.exp(-x))

class Perceptron():
    def __init__(self, data, lr):
        self.data = data
        self.lr = lr
        self.weights = np.ones(data[0].shape)

    def loss(self):
        

    # w_new = w_old - lr * grad(loss w/ respect to w)
    # loss function