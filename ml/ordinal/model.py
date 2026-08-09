import torch
import torch.nn as nn
import torchvision.models as models
from torchvision.models import DenseNet121_Weights
from pathlib import Path
import sys

# Add parent directory to path to allow importing config
sys.path.append(str(Path(__file__).resolve().parent.parent.parent))
from ml.config import INPUT_CHANNELS

class DenseNet121Ordinal(nn.Module):
    """
    DenseNet121 Ordinal Classification Model for 5-Class Knee Osteoarthritis Grading (KL 0-4).
    Uses Cumulative Binary Link formulation: outputs 4 binary logits for [P(grade >= 1), P(grade >= 2), P(grade >= 3), P(grade >= 4)].
    """
    def __init__(self, num_thresholds=4, pretrained=True):
        super().__init__()
        weights = DenseNet121_Weights.DEFAULT if pretrained else None
        self.backbone = models.densenet121(weights=weights)
        
        in_features = self.backbone.classifier.in_features # 1024
        # Output head produces 4 logits corresponding to binary cuts: >=1, >=2, >=3, >=4
        self.backbone.classifier = nn.Linear(in_features, num_thresholds)

    def forward(self, x):
        """
        Forward pass.
        Input x: Tensor of shape (B, 3, H, W)
        Output: Binary task logits of shape (B, 4)
        """
        return self.backbone(x)


def label_to_ordinal_target(labels, num_thresholds=4):
    """
    Convert scalar integer labels (0..4) to cumulative binary targets (B, 4).
    Label 0 -> [0, 0, 0, 0]
    Label 1 -> [1, 0, 0, 0]
    Label 2 -> [1, 1, 0, 0]
    Label 3 -> [1, 1, 1, 0]
    Label 4 -> [1, 1, 1, 1]
    """
    # labels: Tensor of shape (B,) with integer values 0, 1, 2, 3, 4
    batch_size = labels.size(0)
    targets = torch.zeros((batch_size, num_thresholds), dtype=torch.float32, device=labels.device)
    for k in range(num_thresholds):
        # threshold k corresponds to label >= k+1
        targets[:, k] = (labels >= (k + 1)).float()
    return targets


def ordinal_logits_to_class_preds(logits, threshold=0.5):
    """
    Convert 4 binary logits (B, 4) to integer class predictions (B,) in 0..4.
    Sum of probabilities > threshold: class_pred = sum(sigmoid(logits) > 0.5)
    """
    probs = torch.sigmoid(logits)
    binary_preds = (probs > threshold).int()
    class_preds = torch.sum(binary_preds, dim=1)
    return class_preds


def get_ordinal_model(num_thresholds=4, pretrained=True):
    """Factory function to build the DenseNet121 Ordinal model."""
    model = DenseNet121Ordinal(num_thresholds=num_thresholds, pretrained=pretrained)
    return model


if __name__ == '__main__':
    model = get_ordinal_model()
    x = torch.randn(2, 3, 224, 224)
    out = model(x)
    print(f"DenseNet121 Ordinal Output Logits Shape: {out.shape}")
    
    sample_labels = torch.tensor([0, 1, 2, 3, 4])
    binary_targets = label_to_ordinal_target(sample_labels)
    print(f"Sample Integer Labels: {sample_labels}")
    print(f"Cumulative Binary Targets:\n{binary_targets}")
    
    sample_logits = torch.tensor([
        [-2.0, -3.0, -4.0, -5.0],  # All low -> 0
        [ 2.0, -3.0, -4.0, -5.0],  # >=1 high -> 1
        [ 2.0,  2.0, -4.0, -5.0],  # >=1, >=2 high -> 2
        [ 2.0,  2.0,  2.0, -5.0],  # >=1, >=2, >=3 high -> 3
        [ 2.0,  2.0,  2.0,  2.0]   # All high -> 4
    ])
    decoded = ordinal_logits_to_class_preds(sample_logits)
    print(f"Decoded Predictions from Logits: {decoded}")
