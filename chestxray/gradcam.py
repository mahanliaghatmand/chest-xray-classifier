import numpy as np
import torch
import torch.nn.functional as F
from matplotlib import colormaps
from PIL import Image


def grad_cam(model, x: torch.Tensor, class_pos: int) -> np.ndarray:
    """Grad-CAM on the last ResNet stage (layer4).

    x has shape (1, 3, H, W); class_pos is the output position, not the label id.
    Returns an (H, W) float array scaled to [0, 1].
    """
    store = {}

    def forward_hook(_module, _inputs, output):
        store["acts"] = output
        output.register_hook(lambda grad: store.__setitem__("grads", grad))

    handle = model.layer4.register_forward_hook(forward_hook)
    try:
        model.eval()
        model.zero_grad(set_to_none=True)
        with torch.enable_grad():
            logits = model(x)
            logits[0, class_pos].backward()
    finally:
        handle.remove()
        model.zero_grad(set_to_none=True)

    acts = store["acts"].detach()[0]
    grads = store["grads"].detach()[0]
    weights = grads.mean(dim=(1, 2), keepdim=True)
    cam = F.relu((weights * acts).sum(dim=0))
    cam = F.interpolate(
        cam[None, None], size=tuple(x.shape[-2:]), mode="bilinear", align_corners=False
    )[0, 0]
    cam = cam - cam.min()
    if cam.max() > 0:
        cam = cam / cam.max()
    return cam.cpu().numpy()


def overlay(image: Image.Image, cam: np.ndarray, alpha: float = 0.45) -> Image.Image:
    height, width = cam.shape
    base = np.asarray(image.convert("RGB").resize((width, height)), dtype=np.float32)
    heat = colormaps["jet"](cam)[..., :3] * 255
    blended = (1 - alpha) * base + alpha * heat
    return Image.fromarray(blended.clip(0, 255).astype(np.uint8))
