<div align="center">

# Indian number plate recognition

**Detect plates in local video, compare readings across frames and flag uncertain cases for review.**

[![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Inference](https://img.shields.io/badge/ONNX%20Runtime-CPU-146C60)](https://onnxruntime.ai/)

[Overview](#overview) · [Results](#key-results) · [Quick start](#quick-start) · [Training](#training-on-kaggle) · [Team](#team)

</div>

## Table of contents

[How it works](#how-it-works) · [Usage](#usage) · [Project structure](#project-structure) · [Output files](#output-files) · [Documentation](#documentation) · [Troubleshooting](#troubleshooting) · [Contributing](#contributing) · [Acknowledgements](#acknowledgements) · [License](#license)

## Overview

A plate can be legible in one frame and obscured in the next. This prototype tracks the plate box, combines character scores across frames and withholds the number when readings conflict. It runs on a laptop CPU after you download the models.

The [original notebook export](legacy/ANPR2.py) ran OCR on vehicle crops. The current pipeline uses a separate plate detector. A standalone simulation demonstrates how a citizen could challenge a wrong-vehicle referral. It uses synthetic signal and crossing data. The software cannot issue challans.

## Key results

We evaluated plate **locations** on the third video in [Deepak's Indian vehicle dataset](https://www.kaggle.com/datasets/deepakat002/indian-vehicle-number-plate-yolo-annotation). Its 50 frames contain 84 labelled boxes. A prediction counts once if it overlaps an unmatched label by at least 0.50 intersection over union. The detector confidence threshold is 0.25.

| Detector | Matches | False detections | Missed boxes | Precision | Recall |
|---|---:|---:|---:|---:|---:|
| [Public YOLO11n baseline](https://huggingface.co/morsetechlab/yolov11-license-plate-detection) | 28 | 15 | 56 | 65.1% | 33.3% |

These frames come from one recording. The baseline provider reports overlap in its own training and test data. Overlap with these videos is unknown. The Indian dataset has no verified transcriptions, so exact plate accuracy remains unmeasured.

## How it works

```mermaid
flowchart LR
    V[Video] --> D[Plate boxes] --> T[Track by overlap] --> O[Read crops]
    O --> F[Combine character scores] --> C{Consistent raw reads?}
    C -->|Yes| R[Review candidate]
    C -->|No| U[Withhold text]
```

1. YOLO processes a padded 640 × 640 frame. The tracker skips ambiguous box assignments.
2. FastPlateOCR reads each crop. The vote keeps up to 15 observations and weights them by crop size, sharpness and detection score.
3. A review candidate needs the same supported raw reading on at least two distinct frames, no conflicting valid reading and agreement with the combined result. An unreadable track gets a reason and a null plate.

## Quick start

Use Python 3.11 and Git. The tests and the simulated review run without a Kaggle account, GPU or video.

```sh
git clone --branch city-platform https://github.com/akashsaladi/ANPR.git
cd ANPR
```

Windows PowerShell

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

macOS or Linux

```sh
python3.11 -m venv .venv
source .venv/bin/activate
```

On either platform

```sh
python -m pip install -r requirements.txt
python -m pytest -q
python -m anpr.review
```

The simulation shows a vehicle crossing a stop line on red. A citizen challenges the vehicle identification and a second reviewer dismisses the case.

## Usage

Download the reader, then obtain a detector from [Kaggle training](#training-on-kaggle) or the public baseline. This pinned [baseline download](https://huggingface.co/morsetechlab/yolov11-license-plate-detection/resolve/251a30d7daedca065f56e04b0af04052c907c68f/license-plate-finetune-v1n.onnx) belongs in `models/license-plate-finetune-v1n.onnx`. Its SHA-256 is `693133a1db97a3ba1e90068986f80afb72c3fcddb681e57181a89a9a3dc351d6`.

```sh
python tools/fetch_reader.py
python -m anpr.video input.mp4 --detector models/license-plate-finetune-v1n.onnx --reader models/cct_xs_v2_global.onnx --output runs/review.jsonl
```

Replace `input.mp4` with a video you have permission to process. Use a new output name on every run.

| Option | Effect |
|---|---|
| `--stride 2` | Process alternate frames, the default |
| `--max-frames 30` | Stop after 30 processed frames |
| `--min-reads 3` | Require three matching observations |
| `--detector models/plate.onnx` | Use your trained detector |

### Training on Kaggle

Use a GPU-enabled account. Set the owner in [kernel metadata](training/kaggle/kernel-metadata.json) to your own Kaggle handle before pushing. Keep the kernel private. Internet access is enabled for the training package and pretrained weights. Only the public dataset is attached. The push starts a job that consumes quota.

```sh
python -m pip install kaggle==2.2.6
kaggle auth login
kaggle quota
kaggle kernels push -p training/kaggle --accelerator NvidiaTeslaT4 -t 1800
```

Replace `OWNER` with the handle you used above. Run the output command after the status is complete.

```sh
kaggle kernels status OWNER/amaravati-plate-pilot
kaggle kernels output OWNER/amaravati-plate-pilot -p models
kaggle datasets download deepakat002/indian-vehicle-number-plate-yolo-annotation -p data
python -m anpr.evaluate --archive data/indian-vehicle-number-plate-yolo-annotation.zip --detector models/plate.onnx
```

For a queued job, the [collector](tools/collect_run.py) can wait for a specific version, download its outputs into a new directory and run the evaluator. Download the dataset archive first. Set the version number to the one returned by the push.

```sh
python tools/collect_run.py --kernel OWNER/amaravati-plate-pilot/1 --archive data/indian-vehicle-number-plate-yolo-annotation.zip --dest models/pilot-v1 --wait-minutes 90
```

The [training script](training/kaggle/train.py) uses YOLO11n, 12 epochs, seed 42 and no flips. It checks label bounds and cross-video duplicates. Videos 1 and 2 contribute 110 training frames with 177 boxes. Video 3 supplies the 50 validation frames used to select a checkpoint. Reserve a separate test set for any deployment claim.

## Project structure

```text
anpr/              Video inference, evaluation, decoding, calibration and simulation
legacy/            Original notebook export with Colab-specific paths
tests/             Offline tests with synthetic inputs
tools/             Reader download and Kaggle output collection
training/kaggle/   Private training job and metadata
```

## Output files

- `runs/review.jsonl` contains one record per track, including frame indices, boxes, decision and agreement. The agreement score measures consistency. It cannot establish identity. Treat these records as sensitive.
- The training job writes `best.pt`, `plate.onnx`, `metrics.csv` and `summary.json`. The local evaluator prints aggregate counts. Models, videos and review files stay out of Git.

## Documentation

[Recognition rules](anpr/plates.py) cover a subset of Indian state and Bharat registrations up to ten characters. Unusual layouts and two-line plates can fail. [Calibration](anpr/calibrate.py) is an offline experiment that requires independently labelled tracks. The CLI does not use it to approve cases.

The [appeal simulation](anpr/review.py) has no connection to the video output. A real junction study would need separate evidence of signal timing and which vehicle crossed the line. Count wrong-vehicle referrals per 1,000 passages alongside correct-event recall, including tracking failures.

## Troubleshooting

| Symptom | Action |
|---|---|
| Detector shape error | Use a single-class ONNX export with output shape `[1, 5, 8400]` and no built-in NMS. |
| All tracks unreadable | Inspect crop size, glare, layout and the recorded reasons. Avoid forcing a valid-looking string. |
| Output already exists | Choose a new JSONL path. |
| Kaggle queued | Check kernel status before submitting another job. |

## Contributing

Run the tests and include a synthetic example for each change to tracking or review logic. Keep footage, real plate text and credentials out of issues and pull requests.

## Team

Maintained by [akashsaladi](https://github.com/akashsaladi).

## Acknowledgements

[Ultralytics](https://github.com/ultralytics/ultralytics) and the public YOLO11n baseline use AGPL-3.0 terms. [FastPlateOCR](https://github.com/ankandrew/fast-plate-ocr) uses MIT terms. Kaggle lists Deepak's dataset under CC0. Check applicable terms and footage permissions before reuse.

## License

No project license has been chosen. Please ask before reusing this code.
