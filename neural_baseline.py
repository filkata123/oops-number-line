"""Experiment F: neural baselines on the same problem. See README.md."""

from itertools import product

import torch
from torch import nn

from oops_demo import N, TEST, true_position

BUCKETS = [(6, 10), (11, 20), (21, 40), (41, 60)]


def binary_value(z):
    """The 2x + u dynamics: reads the string as a binary number."""
    x = 0
    for u in z:
        x = 2 * x + u
    return x


TARGETS = {"walk, x + 2u - 1": true_position, "2x + u": binary_value}

# Generous training set: every string of length 1..N-1 (62 strings).
TRAIN_STRINGS = [z for length in range(1, N) for z in product([0, 1], repeat=length)]


class GRUNet(nn.Module):
    """Standard recurrent network: GRU with 32 hidden units and a linear readout."""
    def __init__(self):
        super().__init__()
        self.gru = nn.GRU(1, 32, batch_first=True)
        self.out = nn.Linear(32, 1)

    def forward(self, u):                     # u: (batch, length, 1)
        h, _ = self.gru(u)
        return self.out(h[:, -1]).squeeze(1)


class AdditiveRNN(nn.Module):
    """Linear additive cell h <- h + w*u + b, starting at 0. Two parameters."""
    def __init__(self):
        super().__init__()
        self.w = nn.Parameter(torch.randn(()))
        self.b = nn.Parameter(torch.randn(()))

    def forward(self, u):
        return (self.w * u + self.b).sum((1, 2))


def by_length(data):
    """Group samples by length so each group is one tensor batch."""
    groups = {}
    for z, y in data:
        groups.setdefault(len(z), []).append((z, y))
    return [(torch.tensor([z for z, _ in g], dtype=torch.float32).unsqueeze(2),
             torch.tensor([y for _, y in g], dtype=torch.float32))
            for g in groups.values()]


def train(model, data, steps=3000):
    batches = by_length(data)
    opt = torch.optim.Adam(model.parameters(), lr=0.01)
    for _ in range(steps):
        opt.zero_grad()
        loss = sum(((model(u) - y) ** 2).sum() for u, y in batches) / len(data)
        loss.backward()
        opt.step()
    return model


@torch.no_grad()
def accuracy(model, data):
    """Fraction of exact predictions after rounding to the nearest integer."""
    correct = sum((model(u).round() == y).sum().item() for u, y in by_length(data))
    return correct / len(data)


def main():
    print(f"train: all {len(TRAIN_STRINGS)} strings of length 1..{N - 1}; "
          f"test: {len(TEST)} strings of length {N}..{10 * N}")
    header = "train   " + "  ".join(f"{lo}-{hi}".rjust(6) for lo, hi in BUCKETS)
    for target_name, target in TARGETS.items():
        train_data = [(z, target(z)) for z in TRAIN_STRINGS]
        test_data = [(z, target(z)) for z, _ in TEST]
        for name, make in [("GRU", GRUNet), ("additive RNN", AdditiveRNN)]:
            print(f"\n{target_name} | {name}  (accuracy by string length)\n  seed  {header}")
            for seed in range(3):
                torch.manual_seed(seed)
                model = train(make(), train_data)
                row = [accuracy(model, train_data)] + [
                    accuracy(model, [(z, y) for z, y in test_data if lo <= len(z) <= hi])
                    for lo, hi in BUCKETS]
                print(f"  {seed:4d}  " + "  ".join(f"{a:6.0%}" for a in row))
                if isinstance(model, AdditiveRNN):
                    print(f"        learned w = {model.w.item():.4f}, b = {model.b.item():.4f}")


if __name__ == "__main__":
    main()
