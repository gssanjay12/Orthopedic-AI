import os
import glob
from pathlib import Path
import sys
import shutil
from PIL import Image
import matplotlib.pyplot as plt

# Add parent directory to path to allow importing config
sys.path.append(str(Path(__file__).resolve().parent.parent.parent))
from ml.config import DATA_DIR, CLASSES, CLASS_MAP

def visualize_class_samples(data_dir=DATA_DIR, output_path=None, samples_per_class=2):
    """
    Generate and save a visual grid showing representative Knee X-rays for all 5 KL grades.
    """
    if output_path is None:
        output_path = Path(__file__).resolve().parent / "sample_xrays.png"
    else:
        output_path = Path(output_path)

    fig, axes = plt.subplots(len(CLASSES), samples_per_class, figsize=(3.5 * samples_per_class, 3.5 * len(CLASSES)))
    fig.suptitle("Representative Knee X-Rays Across Kellgren-Lawrence (KL) Grades 0–4", fontsize=14, fontweight='bold', y=0.99)

    for i, c in enumerate(CLASSES):
        class_folder = Path(data_dir) / "train" / c
        image_files = list(class_folder.glob("*.png"))[:samples_per_class]

        for j, img_path in enumerate(image_files):
            ax = axes[i, j] if len(CLASSES) > 1 and samples_per_class > 1 else (axes[j] if len(CLASSES) == 1 else axes[i])
            img = Image.open(img_path)
            ax.imshow(img, cmap='gray')
            
            basename = img_path.stem
            pid = basename[:-1] if len(basename) > 1 and basename[-1] in ['L', 'R'] else basename
            side = basename[-1] if len(basename) > 1 and basename[-1] in ['L', 'R'] else ''
            
            title_text = f"Grade {c}: {CLASS_MAP[int(c)]}\nPID: {pid} ({side})"
            ax.set_title(title_text, fontsize=10, pad=4)
            ax.axis('off')

    plt.tight_layout()
    plt.savefig(output_path, dpi=200, bbox_inches='tight')
    plt.close()

    print(f"[SUCCESS] Sample visualization saved to: {output_path}")

    # Copy to artifact directory if available for markdown embedding
    artifact_dir = Path("C:/Users/SANJAY/.gemini/antigravity-ide/brain/869eb833-9314-485e-ac74-a3cc4d1700ca")
    if artifact_dir.exists():
        target_artifact = artifact_dir / "sample_xrays.png"
        shutil.copy(output_path, target_artifact)
        print(f"[SUCCESS] Sample visualization copied to artifact folder: {target_artifact}")

    return output_path

if __name__ == '__main__':
    visualize_class_samples()
