# Chest X-ray classifier

A multi-label chest X-ray classifier built with PyTorch, plus a Streamlit app to try it. Upload a frontal chest X-ray and the app returns a probability for each of the 14 NIH ChestX-ray14 findings and for "No Finding". It can also draw a Grad-CAM heatmap for any finding.

> Research and learning project. It is not a medical device and should not be used to diagnose anything.

## How it was built

- **Data:** 30,000 random images from NIH ChestX-ray14, loaded from the Hugging Face dataset `chehablab/NIHChestXR`. Split 70/15/15 into train, validation and test.
- **Model:** ImageNet-pretrained ResNet18 with a small head (512 → 256 → 128 → 15) and one sigmoid per output.
- **Training:** `BCEWithLogitsLoss`, Adam, lr 3e-3, batch size 64, 15 epochs, 224x224 inputs, random horizontal flip. The checkpoint with the best validation AUC was kept.
- **Thresholds:** one per finding, chosen on the validation set with Youden's J.

The full training code is in [`notebooks/nih_chest_xray_pytorch.ipynb`](notebooks/nih_chest_xray_pytorch.ipynb) (written for Google Colab).

## Results

Test split, 4,500 images.

| Metric | Value |
|---|---|
| Macro AUC | 0.725 |
| Macro AP | 0.171 |
| Micro AUC | 0.881 |

Strongest findings by AUC: Effusion 0.869, Pneumothorax 0.800, Edema 0.796. Weakest: Hernia 0.591 (9 test positives), Nodule 0.623. The per-finding table is in the app's "Model performance" tab and in `models/metrics.json`.

## Run it locally

```bash
git clone https://github.com/mahanliaghatmand/chest-xray-classifier.git
cd chest-xray-classifier
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

The requirements file points pip at the CPU build of PyTorch, which keeps the install small. No GPU is needed.

## Deploy on Streamlit Community Cloud

1. Push the repo to GitHub.
2. On [share.streamlit.io](https://share.streamlit.io), create a new app from the repo, branch `main`, main file `app.py`.
3. Deploy. The model file is about 45 MB, so it lives in the repo directly and Git LFS is not needed.

## Project layout

```
app.py                  Streamlit app
chestxray/
  labels.py             label id -> finding name
  model.py              model definition, loading, preprocessing, inference
  gradcam.py            Grad-CAM and heatmap overlay
models/
  resnet18_chest_xray.pt   trained weights (state dict)
  config.json              image size and output order
  metrics.json             test metrics and thresholds from the notebook
notebooks/
  nih_chest_xray_pytorch.ipynb
```

## Limitations

- The split is random by image, not by patient. The dataset has several images per patient, so the test numbers are likely optimistic.
- Labels come from NLP on radiology reports and are noisy.
- Macro AUC around 0.73 is modest, and rare findings have very few examples.
- Images are downsized to 224x224, which makes small findings hard to see.
- Thresholds in `metrics.json` are the 3-decimal values printed in the notebook.

## Data and credit

Images come from the NIH Clinical Center ChestX-ray14 dataset: Wang et al., *ChestX-ray8: Hospital-scale Chest X-ray Database and Benchmarks on Weakly-Supervised Classification and Localization of Common Thorax Diseases*, CVPR 2017. The data is not included in this repo.

## License

MIT, see [LICENSE](LICENSE).
