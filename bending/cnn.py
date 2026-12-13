"""Small convolutional network on the 16 x 16 EIT measurement grid (PyTorch)."""

import numpy as np
import torch
import torch.nn as nn


class EitCnn(nn.Module):
    """Two 3x3 convolution blocks with circular padding (the electrode ring wraps around) and a small head."""

    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1, padding_mode="circular"),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1, padding_mode="circular"),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(32 * 4 * 4, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        return self.layers(x).squeeze(1)


def train_and_predict(x_train, y_train, x_test, useful, seed, epochs=150, batch_size=64):
    """Train the CNN on standardised channel maps (dead channels set to 0) and predict x_test in cm."""
    torch.manual_seed(seed)
    mean, std = x_train.mean(0), x_train.std(0) + 1e-8

    def to_tensor(x):
        grid = np.zeros((len(x), 256))
        grid[:, useful] = (x - mean) / std
        return torch.tensor(grid.reshape(-1, 1, 16, 16), dtype=torch.float32)

    y_mean, y_std = y_train.mean(), y_train.std()
    inputs = to_tensor(x_train)
    target = torch.tensor((y_train - y_mean) / y_std, dtype=torch.float32)

    net = EitCnn()
    optimizer = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2)
    for _ in range(epochs):
        net.train()
        order = torch.randperm(len(inputs))
        for i in range(0, len(inputs), batch_size):
            batch = order[i:i + batch_size]
            optimizer.zero_grad()
            loss = nn.functional.mse_loss(net(inputs[batch]), target[batch])
            loss.backward()
            optimizer.step()
    net.eval()
    with torch.no_grad():
        return net(to_tensor(x_test)).numpy() * y_std + y_mean
