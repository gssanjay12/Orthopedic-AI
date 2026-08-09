import os
import sys
import io
from pathlib import Path
from PIL import Image

from fastapi import FastAPI, File, UploadFile, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

# Add root directory to path
ROOT_DIR = Path(__file__).resolve().parent.parent.parent
sys.path.append(str(ROOT_DIR))

from backend.app.config import KL_GRADE_INFO, MODEL_CHECKPOINT_PATH, HOSPITAL_DISCLAIMER
from backend.app.schemas import (
    ModelInfoResponse, PredictionResponse,
    GlobalHospitalResponse, NearbyHospitalRequest, NearbyHospitalResponse,
    ResearchHospitalRequest, ResearchHospitalResponse
)
from backend.app.inference import ModelInferenceService
from backend.app.hospital_service import GLOBAL_ORTHOPEDIC_REFERENCE, search_nearby_hospitals
from backend.app.hospital_research import research_orthopedic_hospitals

app = FastAPI(
    title="Orthopedic-AI Web Application API",
    description="Knee Osteoarthritis KL Grade Diagnostic Intelligence & Web-Research Hospital Discovery API",
    version="2.0.0"
)

# CORS Configuration allowing frontend React connections
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize Inference Service on Startup
@app.on_event("startup")
def startup_event():
    print("[FASTAPI SERVER] Starting up and loading model service...")
    ModelInferenceService()

@app.get("/")
def read_root():
    return {
        "service": "Orthopedic-AI V2 API",
        "status": "online",
        "documentation": "/docs"
    }

@app.get("/api/info", response_model=ModelInfoResponse)
def get_model_info():
    """Return model status, test benchmarks, device, and class metadata."""
    service = ModelInferenceService()
    return ModelInfoResponse(
        model_name="Full-Image Ordinal DenseNet121",
        status="loaded" if service.model else "error",
        test_qwk=0.8515,
        test_accuracy=0.6793,
        test_mae=0.3635,
        device=str(service.device),
        num_classes=5,
        kl_grade_info=KL_GRADE_INFO
    )

@app.post("/api/predict", response_model=PredictionResponse)
async def predict_xray(file: UploadFile = File(...)):
    """
    Accept an uploaded Knee X-ray image file.
    Executes Ordinal DenseNet121 inference & Grad-CAM visual heatmap generation.
    """
    if not file.content_type.startswith("image/"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid file type. Uploaded file must be an image (PNG, JPG, JPEG, BMP)."
        )

    try:
        contents = await file.read()
        pil_img = Image.open(io.BytesIO(contents))
        
        # Verify image integrity
        pil_img.verify()
        # Re-open PIL image after verify()
        pil_img = Image.open(io.BytesIO(contents))
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Corrupted or invalid image file. Details: {str(e)}"
        )

    try:
        service = ModelInferenceService()
        result = service.predict_image(pil_img)
        return PredictionResponse(**result)
    except Exception as e:
        print(f"[API ERROR] Inference failed: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Model inference error: {str(e)}"
        )

# Hospital Recommendation Endpoints
@app.get("/api/hospitals/global", response_model=GlobalHospitalResponse)
def get_global_hospital_reference():
    """
    Stage 1: Return global orthopedic reference hospital record (HSS New York, Newsweek 2025 #1).
    """
    return GlobalHospitalResponse(**GLOBAL_ORTHOPEDIC_REFERENCE)

@app.post("/api/hospitals/nearby", response_model=NearbyHospitalResponse)
def get_nearby_hospitals(req: NearbyHospitalRequest):
    """
    Spatial candidate search endpoint.
    """
    results = search_nearby_hospitals(
        lat=req.latitude,
        lng=req.longitude,
        location_query=req.location_query,
        radius_km=req.radius_km or 35.0
    )
    results['disclaimer'] = HOSPITAL_DISCLAIMER
    return NearbyHospitalResponse(**results)

@app.post("/api/hospitals/research", response_model=ResearchHospitalResponse)
def research_hospitals(req: ResearchHospitalRequest):
    """
    NEW STAGE 1-9: Web-Research-First Orthopedic Hospital Discovery Endpoint.
    Researches, verifies, ranks, and geocodes top orthopedic hospitals for any location.
    """
    if not req.location or len(req.location.strip()) == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Location parameter is required."
        )

    try:
        results = research_orthopedic_hospitals(
            location_input=req.location,
            limit=req.limit or 10
        )
        return ResearchHospitalResponse(**results)
    except Exception as e:
        print(f"[RESEARCH API ERROR] Hospital research failed: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Hospital research execution failed: {str(e)}"
        )

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("backend.app.main:app", host="0.0.0.0", port=8000, reload=True)
