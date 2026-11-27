<div align="center">

# Chest X-ray classifier

Multi-label chest X-ray classification with PyTorch, served through a Streamlit app with Grad-CAM heatmaps.

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-ResNet18-EE4C2C?logo=pytorch&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-app-FF4B4B?logo=streamlit&logoColor=white)
![Dataset](https://img.shields.io/badge/Data-NIH%20ChestX--ray14-1f6feb)
![License](https://img.shields.io/badge/License-MIT-green)

</div>

<!--
Add a screenshot or a short GIF of the app here once it runs:
![App screenshot](docs/screenshot.png)
And a live demo link after deploying:
[Live demo](https://your-app-name.streamlit.app)
-->

> **Research and learning project.** This is not a medical device. Do not use it to diagnose, treat or rule out any condition.

A 15-page write-up of the data, method, results, limitations and roadmap is in [`docs/Chest_Xray_Classifier_Project_Report.pdf`](docs/Chest_Xray_Classifier_Project_Report.pdf).

## Contents

- [Overview](#overview)
- [How it works](#how-it-works)
- [Data](#data)
- [Model](#model)
- [Training setup](#training-setup)
- [Results](#results)
- [Grad-CAM](#grad-cam)
- [Quick start](#quick-start)
- [Using the model from Python](#using-the-model-from-python)
- [Deploy on Streamlit Community Cloud](#deploy-on-streamlit-community-cloud)
- [Retraining](#retraining)
- [Project structure](#project-structure)
- [Limitations](#limitations)
- [Roadmap](#roadmap)
- [Data source and credit](#data-source-and-credit)
- [License](#license)

## Overview

Chest X-rays often show more than one finding at once, so this is a multi-label problem: each image gets an independent probability for every finding instead of a single class. The model covers the 14 thoracic findings of NIH ChestX-ray14, plus a "No Finding" output.

The repo contains the training notebook, the trained weights, and a Streamlit app that does three things:

| Feature | What you get |
|---|---|
| Prediction | A probability for each of the 14 findings and for "No Finding" |
| Operating thresholds | One threshold per finding, picked on the validation set, with a flag when the probability crosses it |
| Grad-CAM | A heatmap showing which image regions pushed a chosen finding's score up |

The app also has a tab with the full test-set metrics and an About tab that spells out the limits of the model.

## How it works

```mermaid
flowchart LR
    A[Upload PNG/JPG] --> B[Convert to RGB<br/>Resize 224x224<br/>ImageNet normalize]
    B --> C[ResNet18 backbone]
    C --> D[MLP head<br/>512 → 256 → 128 → 15]
    D --> E[Sigmoid per output]
    E --> F[Probabilities +<br/>per-finding thresholds]
    C --> G[layer4 activations<br/>and gradients]
    G --> H[Grad-CAM overlay]
```

One detail worth knowing: the Hugging Face dataset stores labels as integers, so the notebook saved the classes as the strings `"0"` to `"14"`, sorted as text (`0, 1, 10, 11, ...`). The output order of the model follows that text order. The app reads the order from `models/config.json` and maps each id to a name through `chestxray/labels.py`, so the two never drift apart.

| Id | Finding | Id | Finding |
|---|---|---|---|
| 0 | No Finding | 8 | Pneumothorax |
| 1 | Atelectasis | 9 | Consolidation |
| 2 | Cardiomegaly | 10 | Edema |
| 3 | Effusion | 11 | Emphysema |
| 4 | Infiltration | 12 | Fibrosis |
| 5 | Mass | 13 | Pleural Thickening |
| 6 | Nodule | 14 | Hernia |
| 7 | Pneumonia | | |

"No Finding" was meant to be excluded in the notebook, but the integer labels slipped past that filter. It stayed in as a regular 15th output, and it behaves well: its test prevalence (54.0%) matches the full dataset.

## Data

| Item | Value |
|---|---|
| Source | NIH ChestX-ray14, 112,120 frontal chest X-rays from 30,805 patients |
| Copy used | Hugging Face dataset [`chehablab/NIHChestXR`](https://huggingface.co/datasets/chehablab/NIHChestXR) |
| Subset | 30,000 images, shuffled with seed 42 |
| Image size | 224 x 224 |
| Labels | Up to 9 per image, mined from radiology reports with NLP |
| Split | 70 / 15 / 15 → 21,000 train, 4,500 validation, 4,500 test (random, seed 42) |

The data is not stored in this repo.

## Model

ResNet18 pretrained on ImageNet, with the final layer replaced by a small head:

```
Linear(512, 256) → ReLU → Linear(256, 128) → ReLU → Dropout(0.2) → Linear(128, 15)
```

That is about 11.3 million parameters, of which the new head accounts for roughly 166 thousand. All layers were fine-tuned. The outputs are raw logits during training and pass through a sigmoid at inference.

## Training setup

| Setting | Value |
|---|---|
| Loss | `BCEWithLogitsLoss` (no class weights) |
| Optimizer | Adam, learning rate 3e-3, no scheduler |
| Batch size | 64 |
| Epochs | 15 |
| Augmentation | Random horizontal flip |
| Preprocessing | Resize to 224x224, ImageNet mean and std |
| Model selection | Checkpoint with the best validation macro AUC |
| Seed | 42 |
| Hardware | One CUDA GPU on Google Colab |

Validation AUC rose from 0.636 after epoch 1 to 0.718 after epoch 15, and training AUC ended at 0.729, so the model was still improving when training stopped.

Per-finding thresholds are chosen on the validation set by maximizing Youden's J (sensitivity + specificity − 1). They are never tuned on the test set.

## Results

All numbers below come from the held-out test split of 4,500 images.

| Metric | Value |
|---|---|
| Test loss | 0.1941 |
| Macro AUC (15 outputs) | 0.7251 |
| Macro average precision | 0.1711 |
| Macro recall at threshold | 0.6997 |
| Macro specificity at threshold | 0.6335 |
| Macro balanced accuracy | 0.6666 |
| Micro AUC | 0.8805 |
| Micro average precision | 0.5234 |

Micro AUC pools every (image, finding) pair together. Common findings and the large "No Finding" class dominate it, so it reads higher than the macro figure. Macro AUC is the fairer summary here.

<details>
<summary>Per-finding results (sorted by AUC)</summary>

| Finding | Test positives | AUC | AP | Threshold | Recall | Specificity | Precision | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Effusion | 523 | 0.869 | 0.486 | 0.102 | 0.899 | 0.669 | 0.263 | 0.407 |
| Pneumothorax | 218 | 0.800 | 0.148 | 0.063 | 0.748 | 0.710 | 0.116 | 0.201 |
| Edema | 98 | 0.796 | 0.073 | 0.021 | 0.694 | 0.740 | 0.056 | 0.104 |
| Emphysema | 125 | 0.766 | 0.085 | 0.028 | 0.776 | 0.646 | 0.059 | 0.110 |
| Cardiomegaly | 114 | 0.755 | 0.069 | 0.025 | 0.798 | 0.584 | 0.048 | 0.090 |
| Consolidation | 181 | 0.753 | 0.097 | 0.056 | 0.674 | 0.720 | 0.092 | 0.161 |
| No Finding | 2,428 | 0.752 | 0.764 | 0.463 | 0.734 | 0.660 | 0.717 | 0.725 |
| Atelectasis | 461 | 0.728 | 0.220 | 0.126 | 0.740 | 0.602 | 0.175 | 0.283 |
| Mass | 209 | 0.725 | 0.108 | 0.074 | 0.632 | 0.707 | 0.095 | 0.165 |
| Pleural Thickening | 140 | 0.715 | 0.076 | 0.033 | 0.657 | 0.629 | 0.054 | 0.099 |
| Fibrosis | 59 | 0.679 | 0.024 | 0.014 | 0.780 | 0.497 | 0.020 | 0.039 |
| Infiltration | 781 | 0.664 | 0.287 | 0.187 | 0.544 | 0.696 | 0.273 | 0.364 |
| Pneumonia | 61 | 0.660 | 0.027 | 0.020 | 0.410 | 0.765 | 0.023 | 0.044 |
| Nodule | 278 | 0.623 | 0.102 | 0.048 | 0.745 | 0.410 | 0.077 | 0.139 |
| Hernia | 9 | 0.591 | 0.003 | 0.001 | 0.667 | 0.467 | 0.003 | 0.005 |

The same data is in [`models/metrics.json`](models/metrics.json), which the app reads.

</details>

How to read this:

- Effusion is the clear strength (AUC 0.87, recall 0.90). Pneumothorax and Edema follow at about 0.80.
- Precision is low almost everywhere. Most findings affect 1 to 5% of images, and a threshold that keeps recall near 0.7 produces many false positives. That is why the app calls the threshold flags a weak signal.
- Hernia has 9 positives in the test set, so its numbers can swing a lot from one run to another. Fibrosis and Pneumonia (59 and 61 positives) are in a similar spot.
- Infiltration and Nodule are known to be hard on this dataset, partly because the labels are vague.

## Grad-CAM

The app computes Grad-CAM on `layer4`, the last convolutional stage of ResNet18:

1. Run a forward pass and keep the `layer4` activations.
2. Backpropagate the logit of the selected finding.
3. Average the gradients over each channel to get one weight per channel.
4. Take the weighted sum of the activations, apply ReLU, upsample to 224x224 and scale to [0, 1].
5. Blend the result with the input image using the `jet` colormap.

A heatmap shows where the model was sensitive, not where a disease is. It is useful for catching shortcuts, such as a model that looks at text markers or chest tubes instead of lung tissue.

## Quick start

Requires Python 3.10 or newer.

```bash
git clone https://github.com/<your-username>/chest-xray-classifier.git
cd chest-xray-classifier

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

pip install -r requirements.txt
streamlit run app.py
```

Then open http://localhost:8501 and upload a frontal chest X-ray.

`requirements.txt` points pip at the CPU build of PyTorch, which keeps the install small. Inference on a single image runs fine on a laptop CPU, no GPU needed.

## Using the model from Python

```python
from PIL import Image

from chestxray.labels import class_name
from chestxray.model import load_model, predict_probs, preprocess

model, cfg = load_model("cpu")

x = preprocess(Image.open("xray.png"), cfg["IMG_SIZE"])
probs = predict_probs(model, x)

for class_id, p in sorted(zip(cfg["classes"], probs), key=lambda t: -t[1]):
    print(f"{class_name(class_id):<20} {p:.3f}")
```

For a heatmap:

```python
from chestxray.gradcam import grad_cam, overlay

image = Image.open("xray.png")
class_pos = cfg["classes"].index("3")        # "3" is Effusion
cam = grad_cam(model, x, class_pos)
overlay(image, cam).save("effusion_cam.png")
```

`class_pos` is the position in the model output, which is the index of the id in `cfg["classes"]`. It is not the id itself.

## Deploy on Streamlit Community Cloud

1. Push the repo to GitHub.
2. Go to [share.streamlit.io](https://share.streamlit.io) and choose **Create app**.
3. Select the repo, branch `main` and main file `app.py`, then deploy.

The weights file is about 45 MB, which is under GitHub's 100 MB file limit, so Git LFS is not needed. The CPU PyTorch wheel fits within the free tier's memory.

## Retraining

The full pipeline is in [`notebooks/nih_chest_xray_pytorch.ipynb`](notebooks/nih_chest_xray_pytorch.ipynb). It was written for Google Colab and saves to Google Drive.

1. Open the notebook in Colab and switch the runtime to a GPU.
2. Run all cells. The dataset download is about 2.5 GB.
3. Copy `resnet18_chest_xray.pt` and `config.json` from the output folder into `models/`.
4. If you change the head or the image size, update `chestxray/model.py` and `models/config.json` to match.
5. Update `models/metrics.json` with the new test numbers and thresholds.

## Project structure

```
.
├── app.py                        Streamlit app
├── chestxray/
│   ├── labels.py                 label id → finding name
│   ├── model.py                  architecture, loading, preprocessing, inference
│   └── gradcam.py                Grad-CAM and heatmap overlay
├── models/
│   ├── resnet18_chest_xray.pt    trained weights (state dict)
│   ├── config.json               image size and output order
│   └── metrics.json              test metrics and thresholds
├── notebooks/
│   └── nih_chest_xray_pytorch.ipynb
├── docs/
│   ├── Chest_Xray_Classifier_Project_Report.pdf
│   └── social_preview.png        GitHub social preview (1280 x 640)
├── .streamlit/config.toml
├── requirements.txt
├── LICENSE
└── README.md
```

## Limitations

| Issue | Why it matters |
|---|---|
| Split by image, not by patient | The dataset has several images per patient. The same person can appear in train and test, so the reported metrics are probably optimistic. |
| Noisy labels | Labels were extracted from radiology reports by NLP, not read from the images by clinicians. |
| Modest accuracy | Macro AUC is about 0.73, and precision is low for rare findings. |
| Low resolution | Images are downsized to 224x224, which can hide small nodules and subtle lines. |
| No class weighting | Training used plain BCE, so rare findings get little gradient signal. |
| Thresholds rounded | `metrics.json` holds the 3-decimal values printed in the notebook. The Hernia threshold (0.001) is too coarse to be meaningful. |
| One dataset | The model has not been tested on images from other hospitals or scanners. |
| No calibration | The probabilities are model scores. A value of 0.30 does not mean a 30% chance of disease. |

## Roadmap

- [ ] Re-split by `patient_id` and retrain
- [ ] Save exact validation thresholds from the notebook
- [ ] Try `pos_weight` or focal loss for the rare findings
- [ ] Compare with a larger backbone and higher input resolution
- [ ] Add probability calibration (temperature scaling)
- [ ] Add a Dockerfile and a small test suite with CI

## Data source and credit

The images come from the NIH Clinical Center ChestX-ray14 dataset.

> Wang X., Peng Y., Lu L., Lu Z., Bagheri M., Summers R. M. *ChestX-ray8: Hospital-scale Chest X-ray Database and Benchmarks on Weakly-Supervised Classification and Localization of Common Thorax Diseases.* IEEE CVPR, 2017.

The Hugging Face copy used for training is [`chehablab/NIHChestXR`](https://huggingface.co/datasets/chehablab/NIHChestXR). Grad-CAM follows Selvaraju et al., *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization*, ICCV 2017.

## License

Code is released under the [MIT License](LICENSE). The dataset has its own terms, so check the NIH page before reusing the images.

## Disclaimer

This project is for education and research. It has not been validated for clinical use and must not replace the judgment of a qualified radiologist or physician.
