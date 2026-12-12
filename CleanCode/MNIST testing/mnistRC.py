import numpy as np
import pandas as pd
import os
import gzip
from matplotlib import pyplot as plt

BATCH_SIZE = 32

def normalize(df):
    return (df - df.mean()) / df.std()

def load_mnist_images(filename):
    with gzip.open(filename, 'rb') as f:
        # Read header information
        magic_number = int.from_bytes(f.read(4), 'big')
        num_images = int.from_bytes(f.read(4), 'big')
        num_rows = int.from_bytes(f.read(4), 'big')
        num_cols = int.from_bytes(f.read(4), 'big')

        # Read image data
        images = np.frombuffer(f.read(), dtype=np.uint8)
        images = images.reshape(num_images, num_rows * num_cols)
    return images

def load_mnist_labels(filename):
    with gzip.open(filename, 'rb') as f:
        # Read header information
        magic_number = int.from_bytes(f.read(4), 'big')
        num_labels = int.from_bytes(f.read(4), 'big')

        # Read label data
        labels = np.frombuffer(f.read(), dtype=np.uint8)
    return labels

def read(imageset, image):
    plt.imshow(imageset[image].reshape(28,28), cmap='gray')
    plt.axis('off')
    plt.show()

def softmax(z):
    exp = np.exp(z)
    return exp / exp.sum(axis=0) # Sum a row, z is a matrix where rows are classes and columns are batches

# Normal cross entropy with vectors
def loss(p, q):
    log_q = np.log(q)
    return -1 * (p @ log_q)

def ave_loss(y, y_pred):
    return np.mean(-np.sum(y * np.log(y_pred + 1e-15), axis=0)) # Matrix trick to mean across diagonal of y @ y_pred

# Make one hot matrix where each row has a 1 depending on which index
def one_hot(y):
    one_hot = np.zeros((y.size,10))
    one_hot[np.arange(y.size), y] = 1
    return one_hot.T


images = load_mnist_images('/Users/tylerchan/Desktop/Code Projects/ML-stuff/MNIST testing/train-images-idx3-ubyte.gz').astype(np.float32)
labels = load_mnist_labels('/Users/tylerchan/Desktop/Code Projects/ML-stuff/MNIST testing/train-labels-idx1-ubyte.gz')
test_images = load_mnist_images('/Users/tylerchan/Desktop/Code Projects/ML-stuff/MNIST testing/t10k-images-idx3-ubyte.gz').astype(np.float32)
test_labels = load_mnist_labels('/Users/tylerchan/Desktop/Code Projects/ML-stuff/MNIST testing/t10k-labels-idx1-ubyte.gz')

# print(images.shape)
print(labels.shape)
# print(test_images.dtype)
# print(test_labels.dtype)

class Batcher:
    def __init__(self, imageset, labelset, batch_size):
        rows = labelset.shape[0]
        # Produce shuffled image sets and labels and permute them the same.
        rng = np.random.default_rng()
        permuted_indices = rng.permutation(rows) # Define a random permutation along the number of labels there are

        shuffled_imageset = imageset[permuted_indices]
        shuffled_labels = labelset[permuted_indices]

        # Create batches by splitting the main set
        self.batches = [
            shuffled_imageset[i : i + batch_size] 
            for i in range(0, rows, batch_size)
        ]
        self.batch_labels = [
            shuffled_labels[i : i + batch_size] 
            for i in range(0, rows, batch_size)
        ]
        
    
    # Indexing methods

    def __getitem__(self, index):
        return (self.batches[index], self.batch_labels[index])
    
    def __len__(self):
        return len(self.batches)

batches = Batcher(images, labels, BATCH_SIZE)


class Model:
    def __init__(self):
        # Model architecture (784 -> 10 -> 10). Define all linear trainable transformations
        rng = np.random.default_rng() # Random weight init
        self.hidden1 = rng.random((10,784))
        self.b1 = rng.random((10, 1))
        self.hidden2 = rng.random((10,10))
        self.b2 = rng.random((10, 1))
        self.out = rng.random((10,10))
        self.b3 = rng.random((10, 1))
    
    def forward(self, input):
        # Forward pass
        z1 = self.hidden1 @ input.T + self.b1
        a1 = np.tanh(z1)
        z2 = self.hidden2 @ a1 + self.b2
        a2 = np.tanh(z2)
        z3 = self.out @ a2 + self.b3
        return z3
    
    def backprop(self, y, y_pred):
        delta_out = loss(y,y_pred)

model = Model()


y_pred = softmax(model.forward(batches[0][0]))
y = one_hot(batches[0][1])


# DEBUG
