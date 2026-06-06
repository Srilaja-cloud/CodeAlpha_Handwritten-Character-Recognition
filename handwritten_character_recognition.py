# ==========================
# Handwritten Character Recognition using CNN
# MNIST Dataset
# ==========================

# Import Libraries
import tensorflow as tf
from tensorflow.keras.datasets import mnist
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense
import matplotlib.pyplot as plt
import numpy as np

# ==========================
# Load Dataset
# ==========================
(x_train, y_train), (x_test, y_test) = mnist.load_data()

print("Training Images:", x_train.shape)
print("Testing Images:", x_test.shape)

# ==========================
# Normalize Data
# ==========================
x_train = x_train / 255.0
x_test = x_test / 255.0

# ==========================
# Reshape for CNN
# ==========================
x_train = x_train.reshape(-1, 28, 28, 1)
x_test = x_test.reshape(-1, 28, 28, 1)

print("New Shape:", x_train.shape)

# ==========================
# Build CNN Model
# ==========================
model = Sequential([
    Conv2D(32, (3,3), activation='relu', input_shape=(28,28,1)),
    MaxPooling2D((2,2)),

    Conv2D(64, (3,3), activation='relu'),
    MaxPooling2D((2,2)),

    Flatten(),

    Dense(128, activation='relu'),
    Dense(10, activation='softmax')
])

# ==========================
# Compile Model
# ==========================
model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

print("CNN Model Created Successfully")

# ==========================
# Train Model
# ==========================
history = model.fit(
    x_train,
    y_train,
    epochs=5,
    validation_data=(x_test, y_test)
)

# ==========================
# Evaluate Model
# ==========================
test_loss, test_accuracy = model.evaluate(x_test, y_test)

print("\nTest Accuracy:", test_accuracy)

# ==========================
# Make Predictions
# ==========================
predictions = model.predict(x_test)

# Display First 5 Predictions
for i in range(5):
    plt.figure(figsize=(3,3))
    plt.imshow(x_test[i].reshape(28,28), cmap='gray')
    plt.title(
        f"Predicted: {np.argmax(predictions[i])} | Actual: {y_test[i]}"
    )
    plt.axis('off')
    plt.show()

# ==========================
# Save Model
# ==========================
model.save("handwritten_character_recognition_model.h5")

print("Model Saved Successfully")
