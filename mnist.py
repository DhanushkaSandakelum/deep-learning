from tensorflow.keras.datasets import mnist
from tensorflow import keras
from tensorflow.keras import layers
import matplotlib.pyplot as plt

(train_images, train_labels), (test_images, test_labels) = mnist.load_data()

# Visualizing train images
digit = train_images[4]
plt.imshow(digit, cmap=plt.cm.binary)
plt.show()
print(train_labels[4])

# dense connected (fully connected) neural layers
model = keras.Sequential([
    layers.Dense(512, activation="relu"),
    layers.Dense(10, activation="softmax")  # 10 layer softmax classification layer
])

# Preprocessing: training images [0, 255] to [0, 1] interval
model.compile(optimizer="rmsprop", loss="sparse_categorical_crossentropy", metrics=["accuracy"])

train_images = train_images.reshape((60000, 28 * 28)) # This means an array of 60000 matrices of 28x28 integers
train_images = train_images.astype('float32') / 255
test_images = test_images.reshape((10000, 28 * 28))
test_images = test_images.astype('float32') / 255

# Training the model via fitting
model.fit(train_images, train_labels, epochs=5, batch_size=128)

# Using the model to make predictions
test_digits = test_images[0:10]
predictions = model.predict(test_digits)
print(predictions[0].argmax())
print(test_labels[0])

test_loss, test_acc = model.evaluate(test_images, test_labels)
print("Test loss:", test_loss)
print("Test accuracy:", test_acc)

