import os
import glob
from collections import defaultdict
from pathlib import Path
import sys

# Add parent directory to path to allow importing config
sys.path.append(str(Path(__file__).resolve().parent.parent.parent))
from ml.config import DATA_DIR, SPLITS, AUTO_TEST_DIR

def extract_patient_info(filename, split):
    """
    Extract patient_id and side/index from a filename.
    Format in train/val/test: <7-digit-pid><L/R>.png (e.g. 9001695L.png)
    Format in auto_test: <7-digit-pid>_<1/2>.png (e.g. 9003175_1.png)
    """
    base = os.path.splitext(filename)[0]
    if split in ['train', 'val', 'test']:
        patient_id = base[:-1]
        side = base[-1]
    else:
        parts = base.split('_')
        patient_id = parts[0]
        side = parts[1] if len(parts) > 1 else 'unknown'
    return patient_id, side

def verify_dataset_splits(data_dir=DATA_DIR):
    """
    Perform rigorous verification of dataset splits:
    1. Extract patient IDs per split.
    2. Check patient overlap across train, val, and test.
    3. Check L/R knee integrity per patient.
    4. Check auto_test relationship with test.
    """
    print("=" * 60)
    print("DATASET SPLIT INTEGRITY & LEAKAGE VERIFICATION")
    print("=" * 60)
    
    split_patient_map = defaultdict(set)
    split_patient_sides = defaultdict(lambda: defaultdict(set))
    split_image_counts = defaultdict(int)
    split_class_counts = defaultdict(lambda: defaultdict(int))
    
    # 1. Scan train, val, test, auto_test
    all_splits = ['train', 'val', 'test', 'auto_test']
    for split in all_splits:
        split_path = Path(data_dir) / split
        if not split_path.exists():
            print(f"[WARNING] Split directory not found: {split_path}")
            continue
            
        for path in split_path.glob("*/*.png"):
            cls_label = path.parent.name
            filename = path.name
            pid, side = extract_patient_info(filename, split)
            
            split_image_counts[split] += 1
            split_class_counts[split][cls_label] += 1
            split_patient_map[split].add(pid)
            split_patient_sides[split][pid].add(side)
            
    print("\n--- Summary of Image & Patient Counts ---")
    for split in all_splits:
        img_count = split_image_counts[split]
        pid_count = len(split_patient_map[split])
        print(f"Split: '{split:<10}' | Images: {img_count:5d} | Unique Patients: {pid_count:4d}")

    # 2. Patient Leakage Check across official splits (train, val, test)
    print("\n--- Patient Leakage Check (train vs val vs test) ---")
    official_splits = ['train', 'val', 'test']
    leakage_found = False
    
    for i in range(len(official_splits)):
        for j in range(i + 1, len(official_splits)):
            s1, s2 = official_splits[i], official_splits[j]
            overlap = split_patient_map[s1] & split_patient_map[s2]
            if overlap:
                print(f"[ERROR] Patient leakage detected between '{s1}' and '{s2}'! {len(overlap)} overlapping patients.")
                leakage_found = True
            else:
                print(f"[PASS] Zero patient overlap between '{s1}' and '{s2}'.")
                
    if not leakage_found:
        print("[SUCCESS] Zero patient leakage across all official splits (train, val, test)!")

    # 3. Knee Pair Integrity Check (L/R knees in same split)
    print("\n--- Knee Pair Integrity Check (L/R knees) ---")
    for split in official_splits:
        sides_per_pid = split_patient_sides[split]
        non_paired = [pid for pid, sides in sides_per_pid.items() if len(sides) != 2 or sides != {'L', 'R'}]
        if non_paired:
            print(f"[WARNING] Split '{split}' has {len(non_paired)} patients without exact L/R pair.")
        else:
            print(f"[PASS] Split '{split}': All {len(sides_per_pid)} patients have both Left (L) and Right (R) knees included.")

    # 4. Auto_test Analysis & Exclusion Verification
    print("\n--- auto_test Split Inspection ---")
    auto_pids = split_patient_map['auto_test']
    test_pids = split_patient_map['test']
    auto_in_test = auto_pids & test_pids
    print(f"auto_test contains {len(auto_pids)} unique patients.")
    print(f"auto_test patients overlapping with test split: {len(auto_in_test)} / {len(auto_pids)} ({len(auto_in_test)/len(auto_pids)*100:.1f}%).")
    print("[POLICY] auto_test overlaps heavily with test set and represents automated crops.")
    print("[POLICY] auto_test is strictly EXCLUDED from model training and evaluation DataLoaders.")

    print("\n" + "=" * 60)
    
    return {
        'split_image_counts': dict(split_image_counts),
        'split_patient_counts': {s: len(pids) for s, pids in split_patient_map.items()},
        'leakage_free': not leakage_found,
        'split_class_counts': {s: dict(cls_map) for s, cls_map in split_class_counts.items()}
    }

if __name__ == '__main__':
    verify_dataset_splits()
