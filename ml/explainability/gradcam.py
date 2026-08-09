import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import cv2
from pathlib import Path
import sys

# Add parent directory to path
sys.path.append(str(Path(__file__).resolve().parent.parent.parent))
from ml.ordinal.model import ordinal_logits_to_class_preds

class GradCAM:
    """
    Grad-CAM (Gradient-weighted Class Activation Mapping) for DenseNet121 Ordinal Model.
    Target feature layer: `model.backbone.features` (final 1024-channel dense features).
    """
    def __init__(self, model):
        self.model = model
        self.model.eval()

    def generate_cam(self, input_tensor, target_class=None):
        """
        Generate Grad-CAM heatmap for a single input tensor of shape (1, 3, H, W).
        Returns:
            cam_map: 2D numpy array of shape (H, W) in range [0, 1]
            pred_class: int (predicted KL grade 0-4)
            logits: 1D numpy array of the 4 ordinal binary logits
        """
        torch.set_grad_enabled(True)
        self.model.zero_grad()

        if not input_tensor.requires_grad:
            input_tensor = input_tensor.clone().detach().requires_grad_(True)

        # Forward pass through backbone features
        features = self.model.backbone.features(input_tensor) # shape: (1, 1024, 7, 7)
        features.retain_grad()

        # Forward pass through classifier
        out = F.relu(features, inplace=False)
        out = F.adaptive_avg_pool2d(out, (1, 1))
        out = torch.flatten(out, 1)
        logits = self.model.backbone.classifier(out) # shape: (1, 4)

        pred_class_tensor = ordinal_logits_to_class_preds(logits)
        pred_class = int(pred_class_tensor.item())

        if target_class is None:
            target_class = pred_class

        # Determine target logit score S for backpropagation
        if target_class == 0:
            score = -logits[0, 0]
        else:
            thresh_idx = min(target_class - 1, 3)
            score = logits[0, thresh_idx]

        # Backward pass
        score.backward()

        # Retrieve gradients and activations
        gradients = features.grad[0]     # (1024, 7, 7)
        activations = features.detach()[0] # (1024, 7, 7)

        # Global average pooling of gradients per channel (alpha_c)
        weights = torch.mean(gradients, dim=(1, 2), keepdim=True) # (1024, 1, 1)

        # Weighted combination of forward activation maps
        cam = torch.sum(weights * activations, dim=0) # (7, 7)
        cam = F.relu(cam)

        # Normalize to [0, 1]
        cam_np = cam.cpu().numpy()
        if cam_np.max() > cam_np.min():
            cam_np = (cam_np - cam_np.min()) / (cam_np.max() - cam_np.min() + 1e-8)
        else:
            cam_np = np.zeros_like(cam_np)

        # Resize heatmap to match input image dimensions (H, W)
        _, _, H, W = input_tensor.shape
        cam_resized = cv2.resize(cam_np, (W, H))

        return cam_resized, pred_class, logits.detach().cpu().numpy()[0]


def overlay_heatmap_on_image(original_pil_img, cam_map, alpha=0.45, colormap=cv2.COLORMAP_JET):
    """
    Overlay Grad-CAM heatmap onto the original PIL image.
    """
    original_rgb = np.array(original_pil_img.convert('RGB'))
    H, W, _ = original_rgb.shape

    cam_resized = cv2.resize(cam_map, (W, H))
    heatmap_uint8 = np.uint8(255 * cam_resized)
    
    heatmap_bgr = cv2.applyColorMap(heatmap_uint8, colormap)
    heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)

    overlay_rgb = cv2.addWeighted(original_rgb, 1.0 - alpha, heatmap_rgb, alpha, 0)

    return original_rgb, heatmap_rgb, overlay_rgb
