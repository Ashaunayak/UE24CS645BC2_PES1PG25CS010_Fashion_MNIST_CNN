# Fashion MNIST CNN From Scratch

## Project Name
UE24CS645BC2_PES1PG25CS010_Fashion_MNIST_CNN

## Student Details
Name: Asha Nayak  
USN: PES1PG25CS010  

## Objective
The objective of this assignment is to build a Convolutional Neural Network from basic principles for classifying Fashion MNIST images.

## Dataset
Fashion MNIST contains 70,000 grayscale images of clothing and accessories. Each image is of size 28×28 pixels and belongs to one of 10 classes.

## CNN Layers Implemented
The following CNN layers are implemented manually:

1. Convolution Layer
2. ReLU Activation Layer
3. MaxPooling Layer
4. Flatten Layer
5. Fully Connected Softmax Layer

## Model Architecture

Input Image: 28×28 grayscale image  

Convolution Layer:
- 8 filters
- Filter size: 3×3

Activation:
- ReLU activation function

Pooling:
- MaxPooling with 2×2 window

Flatten:
- Converts feature maps into a one-dimensional vector

Fully Connected Layer:
- Softmax classifier with 10 output classes

## Fashion MNIST Classes

1. T-shirt/top
2. Trouser
3. Pullover
4. Dress
5. Coat
6. Sandal
7. Shirt
8. Sneaker
9. Bag
10. Ankle boot

## How to Run the Project

### Step 1: Install requirements

```bash
pip install -r requirements.txt