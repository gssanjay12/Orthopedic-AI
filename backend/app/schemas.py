from pydantic import BaseModel, Field
from typing import List, Dict, Any, Optional

class ModelInfoResponse(BaseModel):
    model_name: str = "Full-Image Ordinal DenseNet121"
    status: str = "loaded"
    test_qwk: float = 0.8515
    test_accuracy: float = 0.6793
    test_mae: float = 0.3635
    device: str
    num_classes: int = 5
    kl_grade_info: Dict[int, Any]

class ClassProbability(BaseModel):
    grade: int
    name: str
    probability: float
    pct_formatted: str

class PredictionResponse(BaseModel):
    predicted_grade: int
    predicted_class_name: str
    severity: str
    description: str
    confidence_score: float
    class_probabilities: List[ClassProbability]
    original_image_b64: str
    heatmap_image_b64: str
    overlay_image_b64: str
    disclaimer: str

# Stage 1 Global Reference Schema
class GlobalHospitalResponse(BaseModel):
    title: str
    hospital_name: str
    city: str
    country: str
    specialty: str
    ranking_organization: str
    ranking_year: str
    ranking_position: str
    citation: str
    source_url: str
    last_verified_date: str
    notes: str

# Spatial Nearby Hospital Schemas
class NearbyHospitalRequest(BaseModel):
    latitude: Optional[float] = None
    longitude: Optional[float] = None
    location_query: Optional[str] = None
    radius_km: Optional[float] = 35.0

class HospitalItem(BaseModel):
    hospital_name: str
    distance_km: float
    distance_formatted: str
    orthopedic_relevance_score: int
    relevance_label: str
    evidence_source: str
    rating: float
    review_count: int
    orthopedic_services: List[str]
    address: str
    status: str
    map_directions_url: str
    final_ranking_score: float
    ranking_rationale: str
    latitude: Optional[float] = None
    longitude: Optional[float] = None

class NearbyHospitalResponse(BaseModel):
    search_location: str
    total_found: int
    ranking_methodology: str
    hospitals: List[HospitalItem]
    disclaimer: str

# Web-Research-First Hospital Schemas (POST /api/hospitals/research)
class ResearchHospitalRequest(BaseModel):
    location: str = Field(..., example="Coimbatore")
    limit: Optional[int] = 10

class EvidenceItem(BaseModel):
    source_name: str
    url: str
    snippet: str

class ResearchedHospitalItem(BaseModel):
    name: str
    address: str
    latitude: float
    longitude: float
    rank: int
    reason: str
    orthopedic_services: List[str]
    evidence: List[EvidenceItem]
    sources: List[str]
    rating: float
    review_count: int
    distance_km: float
    distance_formatted: str
    specialty_rank: int
    specialty_label: str
    map_url: str
    directions_url: str
    final_score: float

class ResearchHospitalResponse(BaseModel):
    resolved_location: str
    total_discovered: int
    total_selected: int
    hospitals: List[ResearchedHospitalItem]
    methodology_explanation: str
    disclaimer: str
