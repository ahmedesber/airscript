"""Train the final network on everyone's letters and save it for the website."""
from pathlib import Path

import numpy as np
import onnxruntime
import torch
from torch import nn

from clean_data import NUM_POINTS, load_clean
from pen_data import load_clean_pen
from train import to_tensors, train

MODEL_FILE = Path(__file__).parent / "demo" / "letters.onnx"

if __name__ == "__main__":
    air_X, air_labels, people = load_clean()
    pen_X, pen_labels, _ = load_clean_pen()

    # No test here: train.py already measured how well this recipe works on new people.
    # The website gets the version that has learned from everyone.
    print(f"Training on {len(air_X)} air letters from {len(np.unique(people))} people and {len(pen_X)} pen letters")
    X = np.concatenate([air_X, pen_X])
    inputs, answers = to_tensors(X, np.concatenate([air_labels, pen_labels]))
    network = nn.Sequential(train(inputs, answers), nn.Softmax(dim=1))  # turn scores into chances
    network.eval()

    torch.onnx.export(
        network, (torch.zeros(1, 3, NUM_POINTS),), MODEL_FILE,
        input_names=["letter"], output_names=["chances"], external_data=False, dynamo=True,
    )

    # Check that the saved file gives the same answers as PyTorch.
    session = onnxruntime.InferenceSession(MODEL_FILE)
    for letter in inputs[:200]:
        saved = session.run(None, {"letter": letter[None].numpy()})[0]
        with torch.no_grad():
            original = network(letter[None]).numpy()
        assert np.allclose(saved, original, atol=1e-4), "The saved network gives different answers"
    print(f"Saved {MODEL_FILE.name} ({MODEL_FILE.stat().st_size / 1000:.0f} KB), and it matches PyTorch")
