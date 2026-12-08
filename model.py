"""Mali MLP za MNIST: 784 ulaza -> 64 neurona -> 10 klasa."""

from torch import nn


class MLP(nn.Module):
    def __init__(self, hidden_size: int = 64):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Flatten(),
            nn.Linear(28 * 28, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, 10),
        )

    def forward(self, x):
        # Vracamo logits. CrossEntropyLoss sam primenjuje log-softmax.
        return self.layers(x)
