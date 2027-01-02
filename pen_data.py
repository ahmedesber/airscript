"""Load capital letters written with a pen, in the same format as the air-written ones.

Dataset: UJI Pen Characters (Version 2), CC BY 4.0, https://doi.org/10.24432/C5FG8S
"""
import re
from pathlib import Path
from string import ascii_uppercase

import numpy as np

from clean_data import clean_letter

PEN_FILE = Path(__file__).parent / "data" / "pen" / "ujipenchars2.txt"


def load_pen_samples():
    """Return the letters in the same form as load_data.load_samples()."""
    samples = []
    for line in PEN_FILE.read_text(encoding="utf-8").splitlines():
        words = line.split()
        if line.startswith("WORD"):
            # Example: WORD A trn_UJI_W01-02  (letter, then writer and session)
            letter, writer = words[1], re.sub(r"-\d+$", "", words[2])
            sample = {"participant": "pen_" + writer, "label": letter, "points": []}
            lines_seen = 0
            if letter in ascii_uppercase:
                samples.append(sample)
        elif words and words[0] == "POINTS":
            # Example: POINTS 3 # x1 y1 x2 y2 x3 y3
            numbers = [int(n) for n in words[3:]]
            for x, y in zip(numbers[0::2], numbers[1::2]):
                sample["points"].append({"stroke": lines_seen, "tip": [x, y]})
            lines_seen += 1
    return samples


def load_clean_pen():
    """Return the letters (N, 64, 3), their labels, and who wrote each one."""
    samples = load_pen_samples()
    X = np.stack([clean_letter(s["points"]) for s in samples])
    labels = np.array([s["label"] for s in samples])
    people = np.array([s["participant"] for s in samples])
    return X, labels, people


if __name__ == "__main__":
    X, labels, people = load_clean_pen()
    print("Letters:", X.shape)
    print("Writers:", len(np.unique(people)))
    print("Fewest and most of any letter:", *[f(np.unique(labels, return_counts=True)[1]) for f in (min, max)])
