import numpy as np
from matplotlib import pyplot as plt

#loads nps for images and labels in training
xTrain = np.fromfile('data/train-images.idx3-ubyte', dtype=np.uint8, offset=16)
yTrain = np.fromfile('data/train-labels.idx1-ubyte', dtype=np.uint8, offset=8)

#one image per row, 784 pixels per image (using -1, np can calculate rows (# images) for us)
xTrain = np.reshape(xTrain, (-1, 784))

#checks shape
print(xTrain.shape)
print(yTrain.shape)

#loads nps for test data
xTest = np.fromfile('data/t10k-images.idx3-ubyte', dtype=np.uint8, offset=16)
yTest = np.fromfile('data/t10k-labels.idx1-ubyte', dtype=np.uint8, offset=8)

xTest = np.reshape(xTest, (-1, 784))

print(xTest.shape)
print(yTest.shape)

def showImage(xSet, ySet, index):
    #takes image at index
    elem = xSet[index]
    #reshape from (784, ) to (28,28), proper image dimensions
    elem = np.reshape(elem, (28, 28))
    plt.imshow(elem, cmap="gray")
    plt.show()
    print(ySet[index])
showImage(xTrain, yTrain, 0)
    

#convert inputs from 0 to 1
xTrain = xTrain/255
xTest = xTest/255
print(xTrain.min())
print(xTrain.max())

def calcOneHot(labels):
    # rows = # of labels, columns = all possible digits (0-9)
    oneHot = np.zeros((len(labels) ,10))
    for i in range(len(labels)):
        #for whichever label we are on, the column whose number is the label should be set to 1 
        oneHot[i, labels[i]] = 1
    return oneHot

yTrainOneHot = calcOneHot(yTrain)
yTestOneHot = calcOneHot(yTest)
print(yTrain[0])
print(yTrainOneHot[0])
print(yTest[0])
print(yTestOneHot[0])