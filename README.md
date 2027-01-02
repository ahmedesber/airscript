# AirScript

Real-time air-writing recognition: write a letter in front of your webcam and a model reads it.

**Try it:** <https://ahmedesber.github.io/airscript/>

The network reads about 89% of air-written letters correctly for people it has never seen (average of four training runs, tested on 336 letters from 3 people). It runs entirely in the browser.

**Status:** the demo works. Collecting more handwriting to train and test on.

## Collecting data

`collect/index.html` is a single page that tracks a volunteer's hand with MediaPipe and saves the path of each letter. No video is recorded and nothing is uploaded; each volunteer downloads a JSON file and shares it themselves.

Run it locally from this folder:

```bash
python3 -m http.server 8000
```

Then open <http://localhost:8000/collect/> in Chrome. The camera only works on `localhost` or over `https`, so host the page (for example on GitHub Pages) before sending it to volunteers.

Put the files you receive in `data/raw/`.

## Data format

One JSON file per session. `format` is `airscript-v2` for the current page:

| Field | Meaning |
|---|---|
| `participant` | Random code for the person. **Split train and test by this field.** |
| `session` | Random code for this sitting |
| `handedness` | `right` or `left` |
| `samples` | List of recorded letters |

Each sample:

| Field | Meaning |
|---|---|
| `label` | The letter, `A` to `Z` |
| `recorded_at` | UTC time |
| `aspect` | Camera frame width divided by height |
| `lost_frames` | Frames during the letter where no hand was found |
| `points` | One entry per tracked frame: `stroke` (0 for the first line, 1 for the second, and so on), `t` in ms since the letter began, plus `[x, y]` for `tip`, `thumb`, `wrist` and `knuckle` |

`x` and `y` are in units of frame height. `x` is mirrored so letters read the way the writer saw them, and `y` grows downward. The time between points varies with camera and computer speed, so resample before training.

If a volunteer downloads twice in one session, the files share the same `session` code; keep the one with the most samples.

Files marked `airscript-v1` came from an earlier page where each letter was one continuous movement. They have no `stroke` field, and letters such as A and E include the movements between lines.

## Pen handwriting

Training also uses capital letters from [UJI Pen Characters (Version 2)](https://doi.org/10.24432/C5FG8S) by Prat, Castro, Llorens, Marzal and Vilar, licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We keep only A to Z and rescale and resample each letter. Download it and put `ujipenchars2.txt` in `data/pen/`.

The model is always tested on air-written letters from people it has never seen.
