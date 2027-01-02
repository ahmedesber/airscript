"""Train a small neural network to read letters, and test it on people it has never seen."""
import numpy as np
import torch
from torch import nn

from clean_data import load_clean
from pen_data import load_clean_pen

EPOCHS = 30       # how many times the network sees every training letter
BATCH_SIZE = 64   # how many letters it looks at before each correction


def to_tensors(X, labels):
    """Convert to PyTorch. Letters become (N, 3, 64) and labels become 0 for A ... 25 for Z."""
    inputs = torch.tensor(X).permute(0, 2, 1)
    answers = torch.tensor([ord(label) - ord("A") for label in labels])
    return inputs, answers


def build_network():
    return nn.Sequential(
        # Each Conv1d slides along the letter looking for small patterns, like curves and corners.
        # Each MaxPool1d keeps the strongest signals and halves the length: 64 -> 32 -> 16.
        nn.Conv1d(3, 32, kernel_size=5, padding=2), nn.ReLU(), nn.MaxPool1d(2),
        nn.Conv1d(32, 64, kernel_size=5, padding=2), nn.ReLU(), nn.MaxPool1d(2),
        nn.Conv1d(64, 128, kernel_size=3, padding=1), nn.ReLU(),
        nn.Flatten(),
        nn.Dropout(0.3),  # randomly hides 30% of the signals while training, so it can't just memorize
        nn.Linear(128 * 16, 26),  # one score for each letter
    )


def train(inputs, answers, seed=0):
    torch.manual_seed(seed)
    network = build_network()
    optimizer = torch.optim.Adam(network.parameters(), lr=0.001)
    measure_loss = nn.CrossEntropyLoss()

    for epoch in range(EPOCHS):
        for batch in torch.randperm(len(inputs)).split(BATCH_SIZE):
            optimizer.zero_grad()
            guesses = network(inputs[batch])
            loss = measure_loss(guesses, answers[batch])  # how wrong the guesses are
            loss.backward()   # work out how each weight should change
            optimizer.step()  # change the weights a little

    return network


def test(network, inputs, answers):
    network.eval()  # switch off dropout
    with torch.no_grad():
        guesses = network(inputs).argmax(dim=1)
    return (guesses == answers).sum().item()


if __name__ == "__main__":
    air_X, air_labels, people = load_clean()
    pen_X, pen_labels, _ = load_clean_pen()

    total = 0
    for person in np.unique(people):
        is_test = people == person  # True for this person's letters only

        train_X = np.concatenate([air_X[~is_test], pen_X])
        train_labels = np.concatenate([air_labels[~is_test], pen_labels])

        network = train(*to_tensors(train_X, train_labels))
        correct = test(network, *to_tensors(air_X[is_test], air_labels[is_test]))
        total += correct
        print(f"Tested on {person}: {correct} of {is_test.sum()} ({correct / is_test.sum():.0%})")

    print(f"Everyone: {total} of {len(air_X)} ({total / len(air_X):.0%})")
