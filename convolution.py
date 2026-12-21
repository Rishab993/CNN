import tensorflow as tf
import matplotlib.pyplot as plt
import numpy as np

(x_train, y_train), _ = (
    tf.keras.datasets.mnist.load_data()
)

digit = x_train[0].astype(np.float32) / 255.0

vertical_kernel = np.array([
    [-1, 0, 1],
    [-1, 0, 1],
    [-1, 0, 1]
])

horizontal_kernel = np.array([
    [-1, -1, -1],
    [ 0,  0,  0],
    [ 1,  1,  1]
])

def convolution(image, kernel, padding=0):
    padded = np.pad(
        image,
        pad_width=padding,
        mode="constant"
    )
    kernel_height, kernel_width = kernel.shape
    output_height = image.shape[0]
    output_width = image.shape[1]
    output = np.empty(
        (output_height, output_width),
        dtype=np.float32
    )

    for row in range(output_height):
        for column in range(output_width):
            window = padded[
                row:row + kernel_height,
                column:column + kernel_width
            ]
            output[row, column] = np.sum(window * kernel)

    return output

vertical_features = convolution(
    digit, vertical_kernel, padding=1
)

horizontal_features = convolution(
    digit, horizontal_kernel, padding=1
)

plt.figure(figsize=(10, 4))

plt.subplot(1, 3, 1)
plt.imshow(digit, cmap="gray")
plt.title("Original Image")
plt.axis("off")

plt.subplot(1, 3, 2)
plt.imshow(vertical_features, cmap="gray")
plt.title("Vertical Edges")
plt.axis("off")

plt.subplot(1, 3, 3)
plt.imshow(horizontal_features, cmap="gray")
plt.title("Horizontal Edges")
plt.axis("off")

plt.tight_layout()
plt.show()