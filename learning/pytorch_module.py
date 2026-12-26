import torch
import torch.nn as nn

class AllergyNet(nn.Module):
    def __init__(self):
        super().__init__()

        self.hidden=nn.Linear(2,3)
        self.output=nn.Linear(3,1)

    def forward(self, x):
        activated = torch.nn.functional.leaky_relu(
    self.hidden(x),
    negative_slope=0.01
)
        output = torch.sigmoid(self.output(activated))

        return output
torch.manual_seed(42)
model=AllergyNet()
optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

inputs = torch.tensor([
    [1.0, 2.0],
    [2.0, 1.0],
    [3.0, 2.0],
    [1.0, 3.0]
])
y_true = torch.tensor([
    [1.0],
    [0.0],
    [1.0],
    [0.0]
])

for epoch in range(500):
    optimizer.zero_grad()

    predictions = model(inputs)

    loss = nn.functional.binary_cross_entropy(
        predictions, y_true
    )

    loss.backward()
   
    optimizer.step()
    if epoch == 0 or epoch == 499:
        print("Epoch:", epoch + 1)
        print("Predictions:", model(inputs).detach())
        print("Loss:", loss.item())

model.eval()

with torch.no_grad():
    hidden_before_activation = model.hidden(inputs)
    hidden_after_activation = torch.nn.functional.leaky_relu(
        hidden_before_activation,
        negative_slope=0.01
    )

    final_predictions = model(inputs)

    print("Before activation:")
    print(hidden_before_activation)

    print("After Leaky ReLU:")
    print(hidden_after_activation)

    print("Final predictions:")
    print(final_predictions)

    print("\nFinal loss:")
    print(nn.functional.binary_cross_entropy(
        final_predictions, y_true
    ).item())