import numpy as np
import cv2
from PIL import Image

def extract_knee_roi(pil_img, crop_size=180, target_size=(224, 224)):
    """
    Automated Reproducible Knee Joint Region-of-Interest (ROI) Extraction.
    
    Algorithm:
    1. Computes vertical gradient magnitude |dI/dy| using Sobel filtering to detect the femorotibial joint line.
    2. Identifies y_joint as the row index with maximum gradient intensity within the search window [50, 170].
    3. Crops a tight square bounding box centered around (x_center=112, y_joint).
    4. Resizes the cropped joint ROI back to target_size (224, 224).
    
    Args:
        pil_img: Input PIL Image (grayscale or RGB, 224x224)
        crop_size: Int, size of the tight ROI bounding box (default 180)
        target_size: Tuple (W, H), final output dimension (default (224, 224))
        
    Returns:
        roi_pil_img: Processed PIL Image of the cropped knee joint ROI
    """
    # Convert PIL Image to 8-bit grayscale numpy array
    gray = np.array(pil_img.convert('L'), dtype=np.uint8)
    H, W = gray.shape

    # Apply Sobel filter along Y axis to detect horizontal joint line edges
    sobel_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    abs_sobel_y = np.abs(sobel_y)

    # Search window for joint line: vertical rows 50 to 170
    min_row, max_row = 50, 170
    row_gradients = np.sum(abs_sobel_y[min_row:max_row, :], axis=1)
    
    if len(row_gradients) > 0 and np.max(row_gradients) > 0:
        y_joint = min_row + int(np.argmax(row_gradients))
    else:
        y_joint = H // 2 # Fallback to vertical center

    # Horizontal center: default to 112 (W//2) or refined column centroid
    col_intensities = np.sum(gray, axis=0)
    x_center = W // 2

    # Compute bounding box coordinates
    half_crop = crop_size // 2
    
    ymin = max(0, min(y_joint - half_crop, H - crop_size))
    ymax = ymin + crop_size
    
    xmin = max(0, min(x_center - half_crop, W - crop_size))
    xmax = xmin + crop_size

    # Crop ROI
    roi_gray = gray[ymin:ymax, xmin:xmax]

    # Resize back to target_size (224, 224)
    roi_resized = cv2.resize(roi_gray, target_size, interpolation=cv2.INTER_CUBIC)

    # Convert back to PIL Image (preserving mode of original input)
    if pil_img.mode == 'RGB':
        roi_pil_img = Image.fromarray(roi_resized).convert('RGB')
    else:
        roi_pil_img = Image.fromarray(roi_resized).convert('L')

    return roi_pil_img


if __name__ == '__main__':
    # Test on a dummy synthetic image
    test_img = Image.fromarray(np.random.randint(0, 255, (224, 224), dtype=np.uint8))
    roi_img = extract_knee_roi(test_img)
    print(f"Original image size: {test_img.size}")
    print(f"ROI extracted image size: {roi_img.size}")
