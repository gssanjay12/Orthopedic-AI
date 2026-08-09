import os
import glob
import hashlib
from collections import defaultdict
from PIL import Image

def analyze_dataset(root_dir):
    results = {
        "total_images": 0,
        "splits": defaultdict(int),
        "classes": defaultdict(int),
        "formats": defaultdict(int),
        "dimensions": defaultdict(int),
        "channels": defaultdict(int),
        "corrupted": [],
        "duplicates": [],
        "non_image_files": [],
        "patient_images": defaultdict(list), # patient_id -> list of (split, image_path)
    }
    
    file_hashes = {}
    
    for dirpath, dirnames, filenames in os.walk(root_dir):
        for filename in filenames:
            file_path = os.path.join(dirpath, filename)
            rel_path = os.path.relpath(file_path, root_dir)
            parts = rel_path.split(os.sep)
            
            # Check for non-image files
            ext = os.path.splitext(filename)[1].lower()
            if ext not in ['.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.dcm']:
                results["non_image_files"].append(rel_path)
                continue
                
            results["total_images"] += 1
            results["formats"][ext] += 1
            
            if len(parts) >= 2:
                split = parts[0]
                results["splits"][split] += 1
                if len(parts) >= 3:
                    class_label = parts[1]
                    results["classes"][class_label] += 1
            
            # Attempt to parse patient ID and L/R from filename
            basename = os.path.splitext(filename)[0]
            
            # Very basic heuristic: split by '_' or '-'
            tokens = basename.replace('-', '_').split('_')
            patient_id = tokens[0] if tokens else "unknown"
            results["patient_images"][patient_id].append((parts[0] if len(parts) > 0 else "unknown", rel_path))
            
            # Check corruption, dimensions, channels
            try:
                with Image.open(file_path) as img:
                    img.verify() # verify integrity
                with Image.open(file_path) as img:
                    results["dimensions"][img.size] += 1
                    results["channels"][img.mode] += 1
            except Exception as e:
                results["corrupted"].append(rel_path)
                continue
                
            # Check duplicates
            try:
                with open(file_path, 'rb') as f:
                    file_hash = hashlib.md5(f.read()).hexdigest()
                    if file_hash in file_hashes:
                        results["duplicates"].append((rel_path, file_hashes[file_hash]))
                    else:
                        file_hashes[file_hash] = rel_path
            except:
                pass

    # Basic data leakage check (patient in multiple splits)
    leakage = []
    for patient, records in results["patient_images"].items():
        splits = set(r[0] for r in records)
        if len(splits) > 1:
            leakage.append((patient, list(splits)))
            
    # Sample files
    samples = {}
    for cls in results["classes"]:
        for dirpath, _, filenames in os.walk(os.path.join(root_dir, 'train', cls)):
            for f in filenames[:2]:
                if cls not in samples:
                    samples[cls] = []
                samples[cls].append(f)
            break # only need a couple from the first folder of the class

    import json
    # Convert tuple keys to string for JSON serialization
    results["dimensions"] = {f"{k[0]}x{k[1]}": v for k, v in results["dimensions"].items()}
    results["leakage"] = leakage
    results["samples"] = samples
    
    with open("dataset_analysis_results.json", "w") as f:
        json.dump(results, f, indent=4)
        
    print(f"Total images: {results['total_images']}")
    print(f"Classes: {dict(results['classes'])}")
    print(f"Splits: {dict(results['splits'])}")
    print(f"Formats: {dict(results['formats'])}")
    print(f"Corrupted: {len(results['corrupted'])}")
    print(f"Duplicates: {len(results['duplicates'])}")
    print(f"Potential leakage (patients in multiple splits): {len(leakage)}")
    print(f"Non-image files: {results['non_image_files']}")
    print(f"Channels: {dict(results['channels'])}")
    print(f"Samples: {samples}")

if __name__ == '__main__':
    analyze_dataset('d:/Orthopedic-AI/dataset')
