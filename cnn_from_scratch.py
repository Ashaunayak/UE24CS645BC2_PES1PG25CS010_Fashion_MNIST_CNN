import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.datasets import fashion_mnist


class Conv3x3:
    def __init__(self, num_filters):
        self.num_filters = num_filters
        self.filters = np.random.randn(num_filters, 3, 3) / 9

    def iterate_regions(self, image):
        h, w = image.shape

        for i in range(h - 2):
            for j in range(w - 2):
                image_region = image[i:i + 3, j:j + 3]
                yield image_region, i, j

    def forward(self, input_image):
        self.last_input = input_image
        h, w = input_image.shape
        output = np.zeros((h - 2, w - 2, self.num_filters))

        for image_region, i, j in self.iterate_regions(input_image):
            output[i, j] = np.sum(image_region * self.filters, axis=(1, 2))

        return output

    def backward(self, d_l_d_out, learning_rate):
        d_l_d_filters = np.zeros(self.filters.shape)

        for image_region, i, j in self.iterate_regions(self.last_input):
            for f in range(self.num_filters):
                d_l_d_filters[f] += d_l_d_out[i, j, f] * image_region

        self.filters -= learning_rate * d_l_d_filters
        return None


class ReLU:
    def forward(self, input_data):
        self.last_input = input_data
        return np.maximum(0, input_data)

    def backward(self, d_l_d_out):
        d_l_d_input = d_l_d_out.copy()
        d_l_d_input[self.last_input <= 0] = 0
        return d_l_d_input


class MaxPool2:
    def iterate_regions(self, image):
        h, w, num_filters = image.shape
        new_h = h // 2
        new_w = w // 2

        for i in range(new_h):
            for j in range(new_w):
                image_region = image[(i * 2):(i * 2 + 2), (j * 2):(j * 2 + 2)]
                yield image_region, i, j

    def forward(self, input_data):
        self.last_input = input_data
        h, w, num_filters = input_data.shape
        output = np.zeros((h // 2, w // 2, num_filters))

        for image_region, i, j in self.iterate_regions(input_data):
            output[i, j] = np.amax(image_region, axis=(0, 1))

        return output

    def backward(self, d_l_d_out):
        d_l_d_input = np.zeros(self.last_input.shape)

        for image_region, i, j in self.iterate_regions(self.last_input):
            h, w, f = image_region.shape
            max_values = np.amax(image_region, axis=(0, 1))

            for i2 in range(h):
                for j2 in range(w):
                    for f2 in range(f):
                        if image_region[i2, j2, f2] == max_values[f2]:
                            d_l_d_input[i * 2 + i2, j * 2 + j2, f2] = d_l_d_out[i, j, f2]

        return d_l_d_input


class Flatten:
    def forward(self, input_data):
        self.last_input_shape = input_data.shape
        return input_data.flatten()

    def backward(self, d_l_d_out):
        return d_l_d_out.reshape(self.last_input_shape)


class Softmax:
    def __init__(self, input_len, nodes):
        self.weights = np.random.randn(input_len, nodes) / input_len
        self.biases = np.zeros(nodes)

    def forward(self, input_data):
        self.last_input_shape = input_data.shape
        self.last_input = input_data

        input_data = input_data.flatten()

        self.last_totals = np.dot(input_data, self.weights) + self.biases

        exp_values = np.exp(self.last_totals - np.max(self.last_totals))
        return exp_values / np.sum(exp_values, axis=0)

    def backward(self, d_l_d_out, learning_rate):
        for i, gradient in enumerate(d_l_d_out):
            if gradient == 0:
                continue

            exp_values = np.exp(self.last_totals - np.max(self.last_totals))
            sum_exp = np.sum(exp_values)

            d_out_d_t = -exp_values[i] * exp_values / (sum_exp ** 2)
            d_out_d_t[i] = exp_values[i] * (sum_exp - exp_values[i]) / (sum_exp ** 2)

            d_t_d_w = self.last_input
            d_t_d_b = 1
            d_t_d_inputs = self.weights

            d_l_d_t = gradient * d_out_d_t

            d_l_d_w = d_t_d_w[np.newaxis].T @ d_l_d_t[np.newaxis]
            d_l_d_b = d_l_d_t * d_t_d_b
            d_l_d_inputs = d_t_d_inputs @ d_l_d_t

            self.weights -= learning_rate * d_l_d_w
            self.biases -= learning_rate * d_l_d_b

            return d_l_d_inputs.reshape(self.last_input_shape)


def forward(image, label):
    out = conv.forward(image)
    out = relu.forward(out)
    out = pool.forward(out)
    out = flatten.forward(out)
    out = softmax.forward(out)

    loss = -np.log(out[label] + 1e-7)
    accuracy = 1 if np.argmax(out) == label else 0

    return out, loss, accuracy


def train(image, label, learning_rate=0.005):
    out, loss, accuracy = forward(image, label)

    gradient = np.zeros(10)
    gradient[label] = -1 / (out[label] + 1e-7)

    gradient = softmax.backward(gradient, learning_rate)
    gradient = flatten.backward(gradient)
    gradient = pool.backward(gradient)
    gradient = relu.backward(gradient)
    conv.backward(gradient, learning_rate)

    return loss, accuracy


def evaluate(test_images, test_labels):
    loss = 0
    correct = 0

    for image, label in zip(test_images, test_labels):
        _, l, acc = forward(image, label)
        loss += l
        correct += acc

    total = len(test_images)
    print("Test Loss:", loss / total)
    print("Test Accuracy:", correct / total)


if __name__ == "__main__":
    print("Loading Fashion MNIST dataset...")

    (train_images, train_labels), (test_images, test_labels) = fashion_mnist.load_data()

    train_images = train_images[:3000]
    train_labels = train_labels[:3000]

    test_images = test_images[:200]
    test_labels = test_labels[:200]

    train_images = train_images / 255.0
    test_images = test_images / 255.0

    conv = Conv3x3(8)
    relu = ReLU()
    pool = MaxPool2()
    flatten = Flatten()
    softmax = Softmax(13 * 13 * 8, 10)

    print("Training CNN from scratch...")

    epochs = 5

    for epoch in range(epochs):
        print("\nEpoch", epoch + 1)

        total_loss = 0
        total_correct = 0

        for i, (image, label) in enumerate(zip(train_images, train_labels)):
            loss, accuracy = train(image, label)
            total_loss += loss
            total_correct += accuracy

            if (i + 1) % 100 == 0:
                print(
                    "Step:",
                    i + 1,
                    "Loss:",
                    round(total_loss / 100, 4),
                    "Accuracy:",
                    round(total_correct / 100, 4)
                )
                total_loss = 0
                total_correct = 0

    print("\nEvaluating model...")
    evaluate(test_images, test_labels)

    class_names = [
        "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
        "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"
    ]

    sample_image = test_images[0]
    sample_label = test_labels[0]

    prediction, _, _ = forward(sample_image, sample_label)

    plt.imshow(sample_image, cmap="gray")
    plt.title(
        "Actual: " + class_names[sample_label] +
        " | Predicted: " + class_names[np.argmax(prediction)]
    )
    plt.show()