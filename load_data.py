"""Load the air-writing recordings and report how many letters there are."""
import json
from collections import Counter
from pathlib import Path

DATA_DIR = Path(__file__).parent / "data" / "raw"

# Bad letters found by checking the plots: (session, letter number, starting from 1)
EXCLUDE = {
    ("5NQMEW", 6),   # Q: tracking jumped
    ("5NQMEW", 42),  # should be O, but an L was written
}


def load_samples():
    samples = []
    for path in sorted(DATA_DIR.glob("*.json")):
        data = json.loads(path.read_text())

        # Older files used one continuous movement per letter, so they don't match.
        if data["format"] != "airscript-v2":
            continue

        for number, sample in enumerate(data["samples"], start=1):
            if (data["session"], number) in EXCLUDE:
                continue

            samples.append({
                "participant": data["participant"],  # needed to split train/test by person
                "label": sample["label"],
                "points": sample["points"],
            })

    return samples


if __name__ == "__main__":
    samples = load_samples()
    print("Total letters:", len(samples))
    print("Per person:", dict(Counter(s["participant"] for s in samples)))
    print("Per letter:", dict(sorted(Counter(s["label"] for s in samples).items())))
