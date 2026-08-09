import sys
from pathlib import Path
from PIL import Image
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT_DIR))

from backend.app.inference import ModelInferenceService

def test_inference():
    print("[TEST] Initializing ModelInferenceService...")
    service = ModelInferenceService()
    
    # Load sample image from dataset
    sample_img_path = ROOT_DIR / "dataset" / "test" / "4" / "9012867R.png"
    if not sample_img_path.exists():
        # Fallback to synthetic image
        sample_img = Image.fromarray(np.random.randint(0, 255, (224, 224), dtype=np.uint8))
    else:
        sample_img = Image.open(sample_img_path)
        
    print(f"[TEST] Executing predict_image on: {sample_img_path}")
    res = service.predict_image(sample_img)
    
    print("\n--- INFERENCE RESULT ---")
    print(f"Predicted Grade: {res['predicted_grade']} ({res['predicted_class_name']})")
    print(f"Severity: {res['severity']}")
    print(f"Confidence Score: {res['confidence_score']}")
    print(f"Base64 Original Len: {len(res['original_image_b64'])}")
    print(f"Base64 Heatmap Len: {len(res['heatmap_image_b64'])}")
    print(f"Base64 Overlay Len: {len(res['overlay_image_b64'])}")
    print("[TEST SUCCESS] All inference & Grad-CAM outputs generated cleanly!")

if __name__ == '__main__':
    test_inference()
