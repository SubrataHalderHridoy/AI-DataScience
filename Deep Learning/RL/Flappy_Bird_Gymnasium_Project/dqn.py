import torch
import torch.nn as nn


class DQN(nn.Module):
    """Deep Q-Network with two hidden layers."""

    def __init__(self, state_dim: int = 12, action_dim: int = 2, hidden_dim: int = 256):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)

