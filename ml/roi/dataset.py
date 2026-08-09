import os
from pathlib import Path
import sys
from PIL import Image

import torch
from torch.utils.data import Dataset, DataLoader

# Add parent directory to path to allow importing config, transforms, roi_extraction
sys.path.append(str(Path(__file__).resolve().parent.parent.parent))
from ml.config import (
    DATA_DIR, SPLITS, CLASSES, CLASS_MAP, BATCH_SIZE,
    NUM_WORKERS, PIN_MEMORY, SEED, seed_everything
)
from ml.data.transforms import get_train_transforms, get_eval_transforms
from ml.roi.roi_extraction import extract_knee_roi

class KneeXrayROIDataset(Dataset):
    """
    PyTorch Dataset for Knee Osteoarthritis Radiographs with Automated ROI Preprocessing.
    Applies automated knee joint ROI extraction prior to data transforms.
    """
    def __init__(self, root_dir=DATA_DIR, split='train', transform=None, crop_size=180):
        self.root_dir = Path(root_dir)
        self.split = split
        self.transform = transform
        self.crop_size = crop_size
        
        if split not in ['train', 'val', 'test']:
            raise ValueError(f"Invalid split '{split}'. Must be one of ['train', 'val', 'test'].")
            
        self.split_dir = self.root_dir / split
        if not self.split_dir.exists():
            raise FileNotFoundError(f"Split directory not found: {self.split_dir}")

        self.samples = []
        self._load_samples()

    def _load_samples(self):
        """Scan directory and store file paths, integer labels, and metadata."""
        for c in CLASSES:
            class_folder = self.split_dir / c
            if not class_folder.exists():
                continue
                
            label = int(c)
            for img_path in class_folder.glob("*.png"):
                filename = img_path.name
                basename = img_path.stem
                pid = basename[:-1] if len(basename) > 1 and basename[-1] in ['L', 'R'] else basename
                side = basename[-1] if len(basename) > 1 and basename[-1] in ['L', 'R'] else 'unknown'
                
                self.samples.append({
                    'path': str(img_path),
                    'label': label,
                    'patient_id': pid,
                    'side': side,
                    'filename': filename,
                    'class_name': CLASS_MAP[label]
                })

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        image_path = sample['path']
        
        # 1. Load original image
        raw_image = Image.open(image_path)
        
        # 2. Extract Knee Joint Region of Interest (ROI)
        roi_image = extract_knee_roi(raw_image, crop_size=self.crop_size, target_size=(224, 224))
        
        # 3. Apply PyTorch transform
        if self.transform is not None:
            image_tensor = self.transform(roi_image)
        else:
            import torchvision.transforms as T
            image_tensor = T.ToTensor()(roi_image)
            
        label = sample['label']
        metadata = {
            'patient_id': sample['patient_id'],
            'side': sample['side'],
            'filename': sample['filename'],
            'class_name': sample['class_name'],
            'split': self.split
        }
        
        return image_tensor, label, metadata


def seed_worker(worker_id):
    """Seed PyTorch DataLoader worker for deterministic augmentation/data loading."""
    worker_seed = torch.initial_seed() % 2**32
    import numpy as np
    import random
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def create_roi_dataloaders(
    data_dir=DATA_DIR,
    batch_size=BATCH_SIZE,
    num_workers=NUM_WORKERS,
    pin_memory=PIN_MEMORY,
    seed=SEED,
    crop_size=180
):
    """
    Factory function to create PyTorch DataLoaders with Knee Joint ROI preprocessing.
    """
    seed_everything(seed)
    
    train_transform = get_train_transforms()
    eval_transform = get_eval_transforms()

    train_dataset = KneeXrayROIDataset(root_dir=data_dir, split='train', transform=train_transform, crop_size=crop_size)
    val_dataset = KneeXrayROIDataset(root_dir=data_dir, split='val', transform=eval_transform, crop_size=crop_size)
    test_dataset = KneeXrayROIDataset(root_dir=data_dir, split='test', transform=eval_transform, crop_size=crop_size)

    g = torch.Generator()
    g.manual_seed(seed)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        worker_init_fn=seed_worker,
        generator=g
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        worker_init_fn=seed_worker
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        worker_init_fn=seed_worker
    )

    return train_loader, val_loader, test_loader


if __name__ == '__main__':
    train_l, val_l, test_l = create_roi_dataloaders(batch_size=4)
    print(f"ROI Train batches: {len(train_l)} | Val batches: {len(val_l)} | Test batches: {len(test_l)}")
    images, labels, meta = next(iter(train_l))
    print(f"ROI Batch Image Tensor Shape: {images.shape}")
