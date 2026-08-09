import torch
import torch.nn as nn
import torchvision.models as models
from torchvision.models import DenseNet121_Weights
from pathlib import Path
import sys

# Add parent directory to path to allow importing config
sys.path.append(str(Path(__file__).resolve().parent.parent.parent))
from ml.config import NUM_CLASSES, INPUT_CHANNELS

class DenseNet121Baseline(nn.Module):
    """
    ImageNet Pretrained DenseNet121 Model for 5-Class Knee Osteoarthritis Grading (KL 0-4).
    """
    def __init__(self, num_classes=NUM_CLASSES, pretrained=True):
        super().__init__()
        weights = DenseNet121_Weights.DEFAULT if pretrained else None
        self.backbone = models.densenet121(weights=weights)
        
        # In DenseNet121, the classifier is a Linear layer in self.backbone.classifier
        in_features = self.backbone.classifier.in_features # 1024
        self.backbone.classifier = nn.Linear(in_features, num_classes)

    def forward(self, x):
        """
        Forward pass.
        Input x: Tensor of shape (B, 3, H, W)
        Output: Logits of shape (B, 5)
        """
        return self.backbone(x)


def get_model(num_classes=NUM_CLASSES, pretrained=True):
    """Factory function to build the baseline DenseNet121 model."""
    model = DenseNet121Baseline(num_classes=num_classes, pretrained=pretrained)
    return model


if __name__ == '__main__':
    model = get_model()
    x = torch.randn(2, 3, 224, 224)
    out = model(x)
    print(f"DenseNet121 Output Logits Shape: {out.shape}")
    print(f"Total Parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"Trainable Parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
