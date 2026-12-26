
import numpy as np

inputs = np.array([1.0, 2.0])

W1 = np.array([
    [0.2, 0.4],
    [0.5, 0.3],
    [0.8, 0.1]
])

b1 = np.array([0.1, 0.2, 0.3])

W2 = np.array([
    [0.4, 0.6, 0.2]
])

b2 = np.array([0.1])

y_true = np.array([1.0])
learning_rate = 0.1

def forward_propagation(inputs, W1, b1, W2, b2):

    z1 = np.dot(W1, inputs) + b1
    a1 = np.maximum(0, z1)

    z2 = np.dot(W2, a1) + b2
    a2 = 1 / (1 + np.exp(-z2))

    return z1, a1, z2, a2

def binary_cross_entropy(y_true, y_pred):

    epsilon = 1e-7
    y_pred = np.clip(y_pred, epsilon, 1 - epsilon)

    loss = -np.mean(
        y_true * np.log(y_pred)
        + (1 - y_true) * np.log(1 - y_pred)
    )

    return loss


def output_layer_backward(a1, a2, y_true):

    dz2 = a2 - y_true

    dW2 = dz2.reshape(-1, 1) @ a1.reshape(1, -1)

    db2 = dz2

    return dz2, dW2, db2

def hidden_layer_backward(W2, dz2, z1, inputs):

    da1 = np.dot(W2.T, dz2)

    relu_derivative = (z1 > 0).astype(float)

    dz1 = da1 * relu_derivative

    dW1 = np.outer(dz1, inputs)

    db1 = dz1

    return da1, dz1, dW1, db1

def gradient_descent(parameter, learning_rate, gradient):

    return parameter - learning_rate * gradient


def update_parameters(
    W1, b1, W2, b2,
    dW1, db1, dW2, db2,
    learning_rate
):

    W1 = gradient_descent(W1, learning_rate, dW1)
    b1 = gradient_descent(b1, learning_rate, db1)

    W2 = gradient_descent(W2, learning_rate, dW2)
    b2 = gradient_descent(b2, learning_rate, db2)

    return W1, b1, W2, b2

loss_history = []

for iteration in range(100):
    z1, a1, z2, a2 = forward_propagation(
    inputs, W1, b1, W2, b2
)

    old_loss = binary_cross_entropy(y_true, a2)


    dz2, dW2, db2 = output_layer_backward(
    a1, a2, y_true
)

    da1, dz1, dW1, db1 = hidden_layer_backward(
    W2, dz2, z1, inputs
)

    W1, b1, W2, b2 = update_parameters(
    W1, b1, W2, b2,
    dW1, db1, dW2, db2,
    learning_rate
)

    z1, a1, z2, a2 = forward_propagation(
    inputs, W1, b1, W2, b2
)

    new_loss = binary_cross_entropy(y_true, a2)
    loss_history.append(new_loss)

print("Iteration 1:", loss_history[0])
print("Iteration 10:", loss_history[9])
print("Iteration 50:", loss_history[49])
print("Iteration 100:", loss_history[99])
