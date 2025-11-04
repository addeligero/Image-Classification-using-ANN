# --- Import Libraries ---
import pandas as pd
import math
import numpy as np
import matplotlib.pyplot as plt
from keras.models import Sequential
from keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.utils import to_categorical

input_data = pd.read_csv('../train.csv')
y = input_data['label']
X = input_data.drop(columns='label', axis=1)
X = X.values / 255.0
X = X.reshape(-1, 28, 28, 1)
y = to_categorical(y, num_classes=10)


numbers_to_display = 16
num_cells = int(math.sqrt(numbers_to_display))
plt.figure(figsize=(5, 5))
for i in range(numbers_to_display):
    plt.subplot(num_cells, num_cells, i + 1)
    plt.xticks([])
    plt.yticks([])
    plt.imshow(X[i].reshape(28, 28), cmap='gray')
plt.show()


model = Sequential()
model.add(Conv2D(32, kernel_size=(3, 3), activation='relu', input_shape=(28, 28, 1)))
model.add(MaxPooling2D(pool_size=(2, 2)))
model.add(Conv2D(64, kernel_size=(3, 3), activation='relu'))
model.add(MaxPooling2D(pool_size=(2, 2)))
model.add(Flatten())
model.add(Dense(128, activation='relu'))
model.add(Dropout(0.3))
model.add(Dense(64, activation='relu'))
model.add(Dense(10, activation='softmax'))
model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

model.fit(X, y, batch_size=64, epochs=10, validation_split=0.1)

test_data = pd.read_csv('../test1.csv')
test_data = test_data.values / 255.0
test_data = test_data.reshape(-1, 28, 28, 1)

y_pred = model.predict(test_data)
y_pred_classes = np.argmax(y_pred, axis=1)

numbers_to_display = 9
num_cells = math.ceil(math.sqrt(numbers_to_display))
plt.figure(figsize=(5, 5))
for i in range(numbers_to_display):
    plt.subplot(num_cells, num_cells, i + 1)
    plt.xticks([])
    plt.yticks([])
    pixels = np.array(test_data[i] * 255, dtype='uint8')
    pixels = pixels.reshape((28, 28))
    plt.imshow(pixels, cmap='gray')
    plt.xlabel(f'Pred: {y_pred_classes[i]}')
plt.show()
