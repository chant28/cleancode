import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import torch.nn.functional as F
import os
import gzip
from matplotlib import pyplot as plt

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

images = load_mnist_images('/Users/tylerchan/Desktop/Code Projects/ML-stuff/MNIST testing/train-images-idx3-ubyte.gz')
labels = load_mnist_labels('/Users/tylerchan/Desktop/Code Projects/ML-stuff/MNIST testing/train-labels-idx1-ubyte.gz')
test_images = load_mnist_images('/Users/tylerchan/Desktop/Code Projects/ML-stuff/MNIST testing/t10k-images-idx3-ubyte.gz')
test_labels = load_mnist_labels('/Users/tylerchan/Desktop/Code Projects/ML-stuff/MNIST testing/t10k-labels-idx1-ubyte.gz')



class MnistData(Dataset): 

    def __init__(self, x, y):
        self.data_x = torch.tensor(x, dtype=torch.float32) / 255.0  # normalize here
        self.data_y = torch.tensor(y, dtype=torch.long)
    
    def __len__(self): 
        return self.data_x.shape[0]
    
    def getX(self):
        return self.data_x
    
    def getY(self):
        return self.data_y

    def __getitem__(self, k): 
        return self.data_x[k], self.data_y[k]
    

mnistdata = MnistData(images, labels)
loader = DataLoader(mnistdata, batch_size = 64, shuffle = True)

testdata = MnistData(test_images, test_labels)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class Model(nn.Module): # inherit from the nn.Module class

    def __init__(self): 
        # This is the constructor. 
        super().__init__() # call constructor of the parent class
        
        # Specify all the component modules inside of __init__. 

        # Two hidden layers, one 784x10, another 10x10
        self.hidden1 = nn.Linear(784,10)
        self.hidden2 = nn.Linear(10,10)
        self.out_layer = nn.Linear(10,10)

    def forward(self, x):
        # Need to implement the forward method to specify computation flow
        z1 = self.hidden1(x) # input x -> hidden1 (1x784 * 784x10)
        a1 = F.relu(z1) # hidden1 -> relu activation (1x10)
        z2 = self.hidden2(a1) # activation -> hidden2 (1x10 * 10x10)
        a2 = F.relu(z2) #hidden2 -> activation (1x10)
        z3 = self.out_layer(a2) #activation -> outlayer (1x10 * 10x10)
        return z3  # pred vector (1x10)
    
model = Model()
model.to(DEVICE)

def evaluate(model, data_x, data_y):
    correct = 0
    loss = 0.0
    model.eval()  
    
    with torch.no_grad(): # turn off automatic gradient computation and storage -- not needed since we are no longer training. 
        for i in range(data_x.shape[0]):  # since you're feeding one image at a time
            x = data_x[i].view(1, -1)
            y = torch.tensor(data_y[i]).unsqueeze(0)

            prediction = model(x)                 # raw class scores. We are just interested in the max, so no need to use softmax.
            loss_fn = nn.CrossEntropyLoss()
            predicted = torch.argmax(prediction)  # predicted class index -- the one with the max score.
            loss += loss_fn(prediction, y)
            

            if predicted == y:
                correct += 1

    accuracy = correct / data_x.shape[0]
    return accuracy, (loss/data_x.shape[0])

def train(model, dataloader, valset, epochs=100, learning_rate=0.01):
    
    loss_fn = nn.CrossEntropyLoss() # define cross entropy loss
    
    #register the model's parameters with the optimizer, so it knows what to update. 
    optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate) 

    model.train() 
    
    for epoch in range(epochs):
        total_loss = 0.0
        correct = 0
        n = 0
        for x,y in dataloader:
            n+=1
            x = x.view(x.size(0), -1).to(DEVICE)
            y = y.to(DEVICE)# flatten to [batch_size, 784]
            prediction = model(x)            # raw class scores  
            _, predicted = torch.max(prediction, dim=1)

            sims = torch.eq(predicted, y)
            simsum = sims.sum().item()/len(y)
            loss = loss_fn(prediction, y)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            correct += (simsum - correct)/n
            total_loss += loss.item()

        valacc, valloss = evaluate(model, testdata.getX(), testdata.getY())

        print(f"Epoch {epoch+1}: Train Loss = {total_loss/len(dataloader)} Train Accuracy = {correct} Val Accuracy = {valacc} Val Loss = {valloss}")

train(model, loader, testdata)
