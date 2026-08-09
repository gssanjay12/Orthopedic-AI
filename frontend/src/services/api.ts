export interface ClassProbability {
  grade: number;
  name: string;
  probability: number;
  pct_formatted: string;
}

export interface PredictionResponse {
  predicted_grade: number;
  predicted_class_name: string;
  severity: string;
  description: string;
  confidence_score: number;
  class_probabilities: ClassProbability[];
  original_image_b64: string;
  heatmap_image_b64: string;
  overlay_image_b64: string;
  disclaimer: string;
}

export interface ModelInfoResponse {
  model_name: string;
  status: string;
  test_qwk: number;
  test_accuracy: number;
  test_mae: number;
  device: string;
  num_classes: number;
}

const API_BASE_URL = 'http://localhost:8000/api';

export async function fetchModelInfo(): Promise<ModelInfoResponse> {
  const response = await fetch(`${API_BASE_URL}/info`);
  if (!response.ok) {
    throw new Error('Failed to fetch backend model information');
  }
  return response.json();
}

export async function predictXray(imageFile: File): Promise<PredictionResponse> {
  const formData = new FormData();
  formData.append('file', imageFile);

  const response = await fetch(`${API_BASE_URL}/predict`, {
    method: 'POST',
    body: formData,
  });

  if (!response.ok) {
    const errorData = await response.json().catch(() => ({ detail: 'Network response error' }));
    throw new Error(errorData.detail || 'Prediction failed. Please try again.');
  }

  return response.json();
}
