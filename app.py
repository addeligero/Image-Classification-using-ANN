import pandas as pd
import keras
import math
import numpy as np
import matplotlib.pyplot as plt
from keras.models import Sequential
from keras.layers import Dense

# Load and preprocess training data
input_data = pd.read_csv('train.csv')
y = input_data['label']
input_data.drop(columns='label', axis=1, inplace=True)
X = input_data.values / 255.0   # normalize

# Display first 16 images
numbers_to_display = 16
num_cells = int(math.sqrt(numbers_to_display))
plt.figure(figsize=(5, 5))
for i in range(numbers_to_display):
    plt.subplot(num_cells, num_cells, i + 1)
    plt.xticks([])
    plt.yticks([])
    pixels = np.array(X[i] * 255, dtype='uint8')  # for display
    pixels = pixels.reshape((28, 28))
    plt.imshow(pixels, cmap=plt.cm.binary)
    plt.xlabel(y.iloc[i])
plt.show()

# One-hot encode labels
y = pd.get_dummies(y)

# Build the neural network
classifier = Sequential()
classifier.add(Dense(units=600, activation='relu', input_dim=784))
classifier.add(Dense(units=400, activation='relu'))
classifier.add(Dense(units=200, activation='relu'))
classifier.add(Dense(units=10, activation='softmax'))

classifier.compile(optimizer='sgd', loss='categorical_crossentropy', metrics=['accuracy'])
classifier.fit(X, y, batch_size=10, epochs=10)

# Load test data and normalize
test_data = pd.read_csv('test1.csv')
test_data = test_data / 255.0

# Predict
y_pred = classifier.predict(test_data)
y_pred_classes = np.argmax(y_pred, axis=1)

# Display first 9 predictions
numbers_to_display = 9
num_cells = math.ceil(math.sqrt(numbers_to_display))
plt.figure(figsize=(5, 5))
for i in range(numbers_to_display):
    plt.subplot(num_cells, num_cells, i + 1)
    plt.xticks([])
    plt.yticks([])
    pixels = np.array(test_data.iloc[i] * 255, dtype='uint8')
    pixels = pixels.reshape((28, 28))
    plt.imshow(pixels, cmap=plt.cm.binary)
    plt.xlabel(y_pred_classes[i])
plt.show()
