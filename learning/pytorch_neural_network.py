import torch

inputs = torch.tensor([1.0, 2.0])

W1 = torch.tensor([
    [0.2, 0.4],
    [0.5, 0.3],
    [0.8, 0.1]
],requires_grad=True)

b1 = torch.tensor([0.1, 0.2, 0.3],requires_grad=True)

W2 = torch.tensor([[0.4, 0.6, 0.2]], requires_grad=True)
b2 = torch.tensor([0.1], requires_grad=True)

optimizer = torch.optim.SGD(
    [W1, b1, W2, b2],
    lr=0.1
)

y_true = torch.tensor([1.0])

for epoch in range(100):

    optimizer.zero_grad()

    # Forward propagation
    z1 = torch.matmul(W1, inputs) + b1
    a1 = torch.relu(z1)

    z2 = torch.matmul(W2, a1) + b2
    a2 = torch.sigmoid(z2)

    # Calculate loss
    loss = torch.nn.functional.binary_cross_entropy(a2, y_true)

    # Backpropagation
    loss.backward()

    # Update parameters
    optimizer.step()

    if (epoch + 1) % 10 == 0:
        print(f"Epoch {epoch + 1}: Loss = {loss.item():.6f}")