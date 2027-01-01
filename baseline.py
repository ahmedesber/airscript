"""Baseline: read a letter by finding the most similar letter in the training set."""
import numpy as np

from clean_data import load_clean


def predict(train_X, train_labels, letter):
    """Return the label of the training letter most similar to `letter`."""
    distances = np.linalg.norm(train_X - letter, axis=1)
    return train_labels[distances.argmin()]


def test_model(X, labels, train, test):
    """Return the model's guesses for the test letters and which were correct."""
    guesses = np.array([predict(X[train], labels[train], letter) for letter in X[test]])
    return guesses, guesses == labels[test]


if __name__ == "__main__":
    X, labels, people = load_clean()
    X = X.reshape(len(X), -1)  # each letter becomes one long row of 192 numbers

    # Honest test: every test letter comes from someone the model has never seen.
    for person in np.unique(people):
        test = people == person
        guesses, correct = test_model(X, labels, ~test, test)
        print(f"Tested on {person}: {correct.sum()} of {len(correct)} ({correct.mean():.0%})")
        mistakes = [f"{r}->{g}" for r, g in zip(labels[test][~correct], guesses[~correct])]
        print("  Mistakes (real->guess):", " ".join(sorted(mistakes)))

    # Misleading test: random letters, so the model has seen the same person's writing.
    scores = []
    for seed in range(20):
        order = np.random.default_rng(seed).permutation(len(X))
        scores.append(test_model(X, labels, order[40:], order[:40])[1].mean())
    print(f"Random split, for comparison only: {np.mean(scores):.0%}")
