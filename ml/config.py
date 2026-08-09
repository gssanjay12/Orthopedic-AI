import os
import random
from pathlib import Path
import numpy as np
import torch

# Directory Paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "dataset"
TRAIN_DIR = DATA_DIR / "train"
VAL_DIR = DATA_DIR / "val"
TEST_DIR = DATA_DIR / "test"
AUTO_TEST_DIR = DATA_DIR / "auto_test" # Excluded from training/validation/testing

# Splits to include in ML pipeline
SPLITS = ["train", "val", "test"]

# Class Information
CLASSES = ["0", "1", "2", "3", "4"]
CLASS_MAP = {
    0: "Normal",
    1: "Doubtful",
    2: "Mild",
    3: "Moderate",
    4: "Severe"
}
NUM_CLASSES = len(CLASSES)

# Image Configuration
IMAGE_SIZE = (224, 224)
INPUT_CHANNELS = 3 # 1-channel grayscale converted to 3-channel RGB for pretrained CNN compatibility

# Pixel Normalization Statistics
# ImageNet pre-trained normalization constants
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# Custom computed statistics for this knee dataset
DATASET_MEAN = [0.6026, 0.6026, 0.6026]
DATASET_STD = [0.1592, 0.1592, 0.1592]

# DataLoader Configuration
BATCH_SIZE = 32
NUM_WORKERS = 2
PIN_MEMORY = torch.cuda.is_available()

# Reproducibility Seed
SEED = 42

def seed_everything(seed=SEED):
    """Set random seeds across all libraries for deterministic execution."""
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
