"""Turn each recorded letter into the same shape so a model can learn from it.

Each letter becomes 64 rows of (x, y, pen_down):
  x, y      position, centered on 0, with the letter's longer side scaled to 1
  pen_down  1 where a new line starts, otherwise 0
"""
import numpy as np

from load_data import load_samples

NUM_POINTS = 64
MIN_MOVE = 0.02  # ignore movements smaller than 2% of the letter's size


def get_lines(points):
    """Split a letter's points into separate lines of fingertip positions."""
    lines = {}
    for p in points:
        lines.setdefault(p["stroke"], []).append(p["tip"])
    return [np.array(line, dtype=float) for line in lines.values()]


def scale(lines):
    """Center the letter and make its longer side 1, without stretching it."""
    everything = np.concatenate(lines)
    low, high = everything.min(axis=0), everything.max(axis=0)
    return [(line - (low + high) / 2) / (high - low).max() for line in lines]


def remove_pauses(line):
    """Drop points where the finger barely moved. This removes pauses and shaking."""
    kept = [line[0]]
    for point in line[1:]:
        if np.linalg.norm(point - kept[-1]) >= MIN_MOVE:
            kept.append(point)
    return np.array(kept)


def line_length(line):
    return np.linalg.norm(np.diff(line, axis=0), axis=1).sum()


def resample(line, count):
    """Place `count` points evenly along a line."""
    steps = np.linalg.norm(np.diff(line, axis=0), axis=1)
    distance = np.concatenate([[0], np.cumsum(steps)])
    targets = np.linspace(0, distance[-1], count)
    return np.column_stack([np.interp(targets, distance, line[:, i]) for i in range(2)])


def share_points(lengths):
    """Divide NUM_POINTS between the lines: 2 each, then the rest by length."""
    spare = NUM_POINTS - 2 * len(lengths)
    exact = spare * np.array(lengths) / sum(lengths)
    counts = np.floor(exact).astype(int)
    for i in np.argsort(counts - exact)[: spare - counts.sum()]:
        counts[i] += 1
    return counts + 2


def clean_letter(points):
    lines = [remove_pauses(line) for line in scale(get_lines(points))]
    lines = [line for line in lines if len(line) > 1]  # drop accidental dots
    counts = share_points([line_length(line) for line in lines])

    rows = []
    for line, count in zip(lines, counts):
        pen_down = np.zeros((count, 1))
        pen_down[0] = 1
        rows.append(np.hstack([resample(line, count), pen_down]))
    return np.concatenate(rows).astype(np.float32)


def load_clean():
    """Return the letters (N, 64, 3), their labels, and who wrote each one."""
    samples = load_samples()
    X = np.stack([clean_letter(s["points"]) for s in samples])
    labels = np.array([s["label"] for s in samples])
    people = np.array([s["participant"] for s in samples])
    return X, labels, people


if __name__ == "__main__":
    X, labels, people = load_clean()
    print("Letters:", X.shape)
    print("Smallest and largest position:", X[:, :, :2].min(), X[:, :, :2].max())
    print("Missing values:", int(np.isnan(X).sum()))
    print("Lines per letter:", X[:, :, 2].sum(axis=1).min(), "to", X[:, :, 2].sum(axis=1).max())
