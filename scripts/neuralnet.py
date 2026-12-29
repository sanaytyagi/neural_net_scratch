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
#showImage(xTrain, yTrain, 0)
    

#convert inputs from 0 to 1
xTrain = xTrain/255
xTest = xTest/255
# print(xTrain.min())
# print(xTrain.max())

def calcOneHot(labels):
    # rows = # of labels, columns = all possible digits (0-9)
    oneHot = np.zeros((len(labels) ,10))
    for i in range(len(labels)):
        #for whichever label we are on, the column whose number is the label should be set to 1 
        oneHot[i, labels[i]] = 1
    return oneHot

yTrainOneHot = calcOneHot(yTrain)
yTestOneHot = calcOneHot(yTest)
# print(yTrain[0])
# print(yTrainOneHot[0])
# print(yTest[0])
# print(yTestOneHot[0])

#makes sure our weights are initialized the same across runs
np.random.seed(0)
def initParams(inputSize, hiddenSize, outputSize):
    #weights for hidden layer, takes in input size (pixels) and neuron # (hidden)
    w1 = np.random.randn(inputSize, hiddenSize) * 0.01
    b1 = np.zeros(hiddenSize,)
    w2 = np.random.randn(hiddenSize, outputSize) * 0.01
    b2 = np.zeros(outputSize,)
    return w1, b1, w2, b2

weight1, bias1, weight2, bias2 = initParams(784, 128, 10)
# print(weight1.shape)
# print(bias1.shape)
# print(weight2.shape)
# print(bias2.shape)

#first 64 images
xBatch = xTrain[:64]

#turns negative neuron outputs to 0
def relu(z):
    return np.maximum(z, 0)

#turns each image's 10 scores into probabilities
#1. e^z makes every score positive
#2. add up 10 values for each image separately (axis = 1)
# divide by that total, each image's probabilities add to 1
def softmax(z):
    expZ = np.exp(z)
    totals = np.sum(expZ, axis=1,keepdims=True)
    return expZ / totals

def forwardpass(X, w1, b1, w2, b2):
    #x*w + b, multiplies each of the pixel values by the neuron weight, adds them up, then adds bias --> neuron val
    z1 = X @ w1 + b1
    a1 = relu(z1)
    #multiply each of the hidden values by weight2 vals for a num, adds them up, adds bias, puts that in output array for that number,
    #repeat for each image
    z2 = a1 @ w2 + b2
    a2 = softmax(z2)
    return z1, a1, z2, a2 #return all 4 vals

z1, a1, z2, a2 = forwardpass(xBatch, weight1, bias1, weight2, bias2)
# print(a2.shape)
# print(a2[0])
# print(np.sum(a2[0]))

#using -log(prob) to calculate loss
def calcLoss(probs, oneHot):
    logProbs = -np.log(probs) # log of every probability
    picked = logProbs * oneHot # each image's 10 values gets multiplied by that image's one-hot row
    lossPerImage = np.sum(picked,axis=1) # one loss per image, (64,)
    return np.mean(lossPerImage) # one number for mean loss

yBatch = yTrainOneHot[:64] # first 64 labels to go with xBatch
print(calcLoss(a2, yBatch)) #expecting high value