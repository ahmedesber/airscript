# AirScript

Write a letter in the air with your finger, and a small neural network reads it live in your browser.

**[Try the demo](https://ahmedesber.github.io/airscript/)** (you need a webcam)

![Air-written letters A to Z, recorded with this project](docs/letters.png)

*Real letters written in the air. Each color is a separate line.*

## Results

The network reads **about 89%** of letters correctly for people it has never seen.

![Accuracy rose from 62% to 80%, 86% and 89%](docs/accuracy.png)

Each person is tested by a model that never saw their writing. The test set is still small: 336 letters from 3 people. The neural network scores vary by a few points between training runs, and 89% is the average of four.

## How it works

1. **Track:** MediaPipe finds the fingertip in each camera frame.
2. **Clean:** each letter is scaled to the same size, pauses are removed, and it becomes 64 evenly spaced points that also mark where each line starts.
3. **Read:** a 1D convolutional network gives a score to each of the 26 letters.

The network is trained in PyTorch, exported to ONNX (371 KB) and runs in the browser. Video never leaves the device.

## What I learned

- **Split by person, not at random.** With two writers, a random split scored 87%, but a new person's letters scored only 55%. The random split was testing on handwriting the model already knew.
- **Pen writing helps with air-writing.** A model trained only on pen letters read 79% of air-written ones, so a public dataset made up for having few volunteers.
- **Watch real users.** The demo read my brother's Q as an I. The network was fine: a two-second timer was cutting his letters in half because he pauses longer between lines than I do. A Next button fixed it.
- **Check the data before training.** One recording came from a slow camera and jumped around so much that I left it out, then added a warning to the recording page.

## Limits

- Capital letters A to Z only.
- Only three people have been tested so far, and accuracy differed between them, from about 83% to 95%.
- It always answers with a letter, even if you draw something else.

## Run it

```bash
pip install -r requirements.txt
python3 baseline.py   # nearest neighbour
python3 train.py      # neural network, tested on unseen people
python3 export.py     # train on everyone and save the model for the website
python3 -m http.server 8000
```

Then open <http://localhost:8000>. The demo works straight away, but the Python scripts need recordings. The volunteers' recordings are private, so record your own with the [collection page](https://ahmedesber.github.io/airscript/collect/). See [docs/DATA.md](docs/DATA.md) for the data format and the pen dataset.

## Credits

Pen letters come from [UJI Pen Characters (Version 2)](https://doi.org/10.24432/C5FG8S) by Prat, Castro, Llorens, Marzal and Vilar, under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). I kept only A to Z, and rescaled and resampled each letter.
