import torchvision.transforms as T
from pathlib import Path
import sys

# Add parent directory to path to allow importing config
sys.path.append(str(Path(__file__).resolve().parent.parent.parent))
from ml.config import IMAGE_SIZE, IMAGENET_MEAN, IMAGENET_STD

def get_train_transforms(image_size=IMAGE_SIZE, mean=IMAGENET_MEAN, std=IMAGENET_STD):
    """
    Build training augmentation pipeline.
    Augmentation is strictly enabled ONLY for the training split.
    
    1. Grayscale to 3-Channel RGB conversion for pretrained backbone compatibility.
    2. Subtle geometric & photometric augmentations (rotation, translation, jitter, horizontal flip).
    3. Tensor conversion & normalization.
    """
    return T.Compose([
        T.Grayscale(num_output_channels=3),
        T.RandomRotation(degrees=10),
        T.RandomAffine(degrees=0, translate=(0.05, 0.05)),
        T.ColorJitter(brightness=0.1, contrast=0.1),
        T.RandomHorizontalFlip(p=0.5),
        T.ToTensor(),
        T.Normalize(mean=mean, std=std)
    ])

def get_eval_transforms(image_size=IMAGE_SIZE, mean=IMAGENET_MEAN, std=IMAGENET_STD):
    """
    Build evaluation (Validation and Testing) preprocessing pipeline.
    Strictly deterministic pipeline -- NO random augmentations, NO cropping jitter.
    
    1. Grayscale to 3-Channel RGB conversion.
    2. Tensor conversion & normalization.
    """
    return T.Compose([
        T.Grayscale(num_output_channels=3),
        T.ToTensor(),
        T.Normalize(mean=mean, std=std)
    ])
