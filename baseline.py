"""Baseline: read a letter by finding the most similar letter in the training set."""
import numpy as np

from clean_data import load_clean
from pen_data import load_clean_pen


def predict(train_X, train_labels, letter):
    """Return the label of the training letter most similar to `letter`."""
    distances = np.linalg.norm(train_X - letter, axis=1)
    return train_labels[distances.argmin()]


def count_correct(train_X, train_labels, test_X, test_labels):
    guesses = np.array([predict(train_X, train_labels, letter) for letter in test_X])
    return (guesses == test_labels).sum()


def flatten(X):
    """Turn each letter into one long row of 192 numbers."""
    return X.reshape(len(X), -1)


if __name__ == "__main__":
    air_X, air_labels, people = load_clean()
    pen_X, pen_labels, _ = load_clean_pen()
    air_X, pen_X = flatten(air_X), flatten(pen_X)

    # Every test letter is air-written by someone the model has never seen.
    totals = {"air only": 0, "pen only": 0, "air + pen": 0}
    for person in np.unique(people):
        test = people == person
        training_sets = {
            "air only": (air_X[~test], air_labels[~test]),
            "pen only": (pen_X, pen_labels),
            "air + pen": (
                np.concatenate([air_X[~test], pen_X]),
                np.concatenate([air_labels[~test], pen_labels]),
            ),
        }
        print(f"Tested on {person} ({test.sum()} letters)")
        for name, (train_X, train_labels) in training_sets.items():
            correct = count_correct(train_X, train_labels, air_X[test], air_labels[test])
            totals[name] += correct
            print(f"  trained on {name}: {correct / test.sum():.0%}")

    print("Everyone together")
    for name, correct in totals.items():
        print(f"  trained on {name}: {correct} of {len(air_X)} ({correct / len(air_X):.0%})")
