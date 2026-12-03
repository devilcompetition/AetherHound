"""PyTorch autoencoder for anomaly detection (Week 3).

Trained only on normal frames. A high reconstruction error means the frame
contains something the model has never seen, such as a keyed covert tone.
"""
from torch import nn


class Autoencoder(nn.Module):
    def __init__(self, n_inputs=64, hidden=32, latent=8):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(n_inputs, hidden), nn.ReLU(), nn.Linear(hidden, latent))
        self.decoder = nn.Sequential(
            nn.Linear(latent, hidden), nn.ReLU(), nn.Linear(hidden, n_inputs))

    def forward(self, x):
        return self.decoder(self.encoder(x))
