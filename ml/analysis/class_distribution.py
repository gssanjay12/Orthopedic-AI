import os
import glob
from collections import defaultdict
from pathlib import Path
import sys

# Add parent directory to path to allow importing config
sys.path.append(str(Path(__file__).resolve().parent.parent.parent))
from ml.config import DATA_DIR, SPLITS, CLASSES, CLASS_MAP

def analyze_class_distribution(data_dir=DATA_DIR):
    """
    Generate comprehensive class distribution metrics per split.
    Calculates raw image counts, patient counts, class percentages, and imbalance ratios.
    """
    distribution = defaultdict(lambda: defaultdict(int))
    total_split_counts = defaultdict(int)

    for split in SPLITS:
        split_path = Path(data_dir) / split
        for c in CLASSES:
            class_path = split_path / c
            count = len(list(class_path.glob("*.png")))
            distribution[split][c] = count
            total_split_counts[split] += count

    print("\n" + "=" * 75)
    print("CLASS DISTRIBUTION & IMBALANCE REPORT")
    print("=" * 75)

    header = f"{'Class':<6} | {'Grade Meaning':<16} | {'Train Count (%)':<18} | {'Val Count (%)':<18} | {'Test Count (%)':<18}"
    print(header)
    print("-" * len(header))

    total_images_all = sum(total_split_counts.values())
    class_totals = defaultdict(int)

    for c in CLASSES:
        meaning = CLASS_MAP[int(c)]
        train_c = distribution['train'][c]
        train_pct = (train_c / total_split_counts['train']) * 100 if total_split_counts['train'] else 0
        
        val_c = distribution['val'][c]
        val_pct = (val_c / total_split_counts['val']) * 100 if total_split_counts['val'] else 0
        
        test_c = distribution['test'][c]
        test_pct = (test_c / total_split_counts['test']) * 100 if total_split_counts['test'] else 0

        class_totals[c] = train_c + val_c + test_c

        print(f"Class {c:<1} | {meaning:<16} | {train_c:5d} ({train_pct:5.2f}%)   | {val_c:5d} ({val_pct:5.2f}%)   | {test_c:5d} ({test_pct:5.2f}%)")

    print("-" * len(header))
    print(f"{'Total':<6} | {'All Classes':<16} | {total_split_counts['train']:5d} (100.00%)  | {total_split_counts['val']:5d} (100.00%)  | {total_split_counts['test']:5d} (100.00%)")
    print("=" * 75)

    print("\n--- Imbalance Analysis (Train Set) ---")
    train_counts = [distribution['train'][c] for c in CLASSES]
    max_c_idx = train_counts.index(max(train_counts))
    min_c_idx = train_counts.index(min(train_counts))
    imbalance_ratio = max(train_counts) / min(train_counts) if min(train_counts) > 0 else 0

    print(f"Majority Class in Train: Class {CLASSES[max_c_idx]} ({CLASS_MAP[int(CLASSES[max_c_idx])]}) with {max(train_counts)} images ({max(train_counts)/total_split_counts['train']*100:.2f}%).")
    print(f"Minority Class in Train: Class {CLASSES[min_c_idx]} ({CLASS_MAP[int(CLASSES[min_c_idx])]}) with {min(train_counts)} images ({min(train_counts)/total_split_counts['train']*100:.2f}%).")
    print(f"Train Set Imbalance Ratio (Majority / Minority): {imbalance_ratio:.2f} : 1")
    print("=" * 75 + "\n")

    return {
        'distribution': {s: dict(d) for s, d in distribution.items()},
        'totals': dict(total_split_counts),
        'class_totals': dict(class_totals),
        'imbalance_ratio': imbalance_ratio
    }

if __name__ == '__main__':
    analyze_class_distribution()
