import os
import io
import base64
import sys
from pathlib import Path
from PIL import Image
import numpy as np
import cv2
import torch

# Add root directory to path to import ml components
ROOT_DIR = Path(__file__).resolve().parent.parent.parent
sys.path.append(str(ROOT_DIR))

from ml.config import DATA_DIR, SEED, seed_everything
from ml.data.transforms import get_eval_transforms
from ml.ordinal.model import get_ordinal_model, ordinal_logits_to_class_preds
from ml.explainability.gradcam import GradCAM, overlay_heatmap_on_image
from backend.app.config import MODEL_CHECKPOINT_PATH, KL_GRADE_INFO, CLINICAL_DISCLAIMER

class ModelInferenceService:
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(ModelInferenceService, cls).__new__(cls)
            cls._instance._init_service()
        return cls._instance

    def _init_service(self):
        seed_everything(SEED)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"[INFERENCE SERVICE] Loading Ordinal DenseNet121 model on device: {self.device}")

        if not MODEL_CHECKPOINT_PATH.exists():
            raise FileNotFoundError(f"Model checkpoint not found at: {MODEL_CHECKPOINT_PATH}")

        self.model = get_ordinal_model(pretrained=False).to(self.device)
        checkpoint = torch.load(MODEL_CHECKPOINT_PATH, map_location=self.device, weights_only=False)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()

        self.eval_transform = get_eval_transforms()
        self.gradcam = GradCAM(self.model)
        print("[INFERENCE SERVICE] Ordinal DenseNet121 model successfully initialized and ready for requests.")

    def _pil_to_base64(self, pil_img):
        buffered = io.BytesIO()
        pil_img.save(buffered, format="PNG")
        img_str = base64.b64encode(buffered.getvalue()).decode("utf-8")
        return f"data:image/png;base64,{img_str}"

    def _numpy_rgb_to_base64(self, rgb_array):
        pil_img = Image.fromarray(np.uint8(rgb_array))
        return self._pil_to_base64(pil_img)

    def predict_image(self, pil_img):
        """
        Execute full inference & Grad-CAM pipeline on input PIL image.
        """
        # Ensure image is in RGB/L mode and resized if necessary
        pil_img_rgb = pil_img.convert('RGB')
        
        # Preprocessing: convert to tensor (1, 3, 224, 224)
        tensor_img = self.eval_transform(pil_img_rgb).unsqueeze(0).to(self.device)

        # Grad-CAM and logit computation
        cam_map, pred_class, logits = self.gradcam.generate_cam(tensor_img)

        # Calculate sigmoid threshold probabilities p_k = P(grade >= k)
        probs = torch.sigmoid(torch.tensor(logits)).numpy()
        p1, p2, p3, p4 = probs[0], probs[1], probs[2], probs[3]

        # Convert cumulative binary probabilities into discrete class probabilities
        p_c0 = max(0.0, 1.0 - p1)
        p_c1 = max(0.0, p1 - p2)
        p_c2 = max(0.0, p2 - p3)
        p_c3 = max(0.0, p3 - p4)
        p_c4 = max(0.0, p4)

        raw_class_probs = [p_c0, p_c1, p_c2, p_c3, p_c4]
        prob_sum = sum(raw_class_probs)
        if prob_sum > 0:
            norm_class_probs = [p / prob_sum for p in raw_class_probs]
        else:
            norm_class_probs = [0.2] * 5

        confidence_score = float(norm_class_probs[pred_class])

        # Generate base64 visual maps
        original_rgb, heatmap_rgb, overlay_rgb = overlay_heatmap_on_image(pil_img_rgb, cam_map, alpha=0.45)

        original_b64 = self._numpy_rgb_to_base64(original_rgb)
        heatmap_b64 = self._numpy_rgb_to_base64(heatmap_rgb)
        overlay_b64 = self._numpy_rgb_to_base64(overlay_rgb)

        grade_meta = KL_GRADE_INFO.get(pred_class, KL_GRADE_INFO[0])

        class_probabilities = []
        for g in range(5):
            prob_val = float(norm_class_probs[g])
            class_probabilities.append({
                "grade": g,
                "name": KL_GRADE_INFO[g]["name"],
                "probability": round(prob_val, 4),
                "pct_formatted": f"{prob_val * 100:.1f}%"
            })

        return {
            "predicted_grade": pred_class,
            "predicted_class_name": grade_meta["name"],
            "severity": grade_meta["severity"],
            "description": grade_meta["description"],
            "confidence_score": round(confidence_score, 4),
            "class_probabilities": class_probabilities,
            "original_image_b64": original_b64,
            "heatmap_image_b64": heatmap_b64,
            "overlay_image_b64": overlay_b64,
            "disclaimer": CLINICAL_DISCLAIMER
        }
