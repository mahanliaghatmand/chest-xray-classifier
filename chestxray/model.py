import json
from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "models"
WEIGHTS_PATH = MODEL_DIR / "resnet18_chest_xray.pt"
CONFIG_PATH = MODEL_DIR / "config.json"
METRICS_PATH = MODEL_DIR / "metrics.json"

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def load_json(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def build_model(num_classes: int) -> nn.Module:
    # Same head as in the training notebook, so the state dict keys line up (fc.0, fc.2, fc.5).
    model = models.resnet18(weights=None)
    model.fc = nn.Sequential(
        nn.Linear(model.fc.in_features, 256),
        nn.ReLU(),
        nn.Linear(256, 128),
        nn.ReLU(),
        nn.Dropout(0.2),
        nn.Linear(128, num_classes),
    )
    return model


def load_model(device: str = "cpu"):
    config = load_json(CONFIG_PATH)
    model = build_model(len(config["classes"]))
    state = torch.load(WEIGHTS_PATH, map_location=device)
    model.load_state_dict(state)
    model.to(device).eval()
    return model, config


def preprocess(image: Image.Image, img_size: int) -> torch.Tensor:
    tf = transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
    return tf(image.convert("RGB")).unsqueeze(0)


@torch.inference_mode()
def predict_probs(model: nn.Module, x: torch.Tensor):
    """Sigmoid probabilities, one per output, in the same order as config["classes"]."""
    return torch.sigmoid(model(x))[0].cpu().numpy()
