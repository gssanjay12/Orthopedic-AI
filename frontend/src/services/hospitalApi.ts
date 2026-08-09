export interface GlobalHospitalResponse {
  title: string;
  hospital_name: string;
  city: string;
  country: string;
  specialty: string;
  ranking_organization: string;
  ranking_year: string;
  ranking_position: string;
  citation: string;
  source_url: string;
  last_verified_date: string;
  notes: string;
}

export interface EvidenceItem {
  source_name: string;
  url: string;
  snippet: string;
}

export interface ResearchedHospitalItem {
  name: string;
  address: string;
  latitude: number;
  longitude: number;
  rank: number;
  reason: string;
  orthopedic_services: string[];
  evidence: EvidenceItem[];
  sources: string[];
  rating: number;
  review_count: number;
  distance_km: number;
  distance_formatted: string;
  specialty_rank: number;
  specialty_label: string;
  map_url: string;
  directions_url: string;
  final_score: number;
}

export interface ResearchHospitalResponse {
  resolved_location: string;
  total_discovered: number;
  total_selected: number;
  hospitals: ResearchedHospitalItem[];
  methodology_explanation: string;
  disclaimer: string;
}

const API_BASE_URL = 'http://localhost:8000/api/hospitals';

export async function fetchGlobalHospitalReference(): Promise<GlobalHospitalResponse> {
  const response = await fetch(`${API_BASE_URL}/global`);
  if (!response.ok) {
    throw new Error('Failed to fetch global hospital reference record');
  }
  return response.json();
}

export async function researchBestHospitals(location: string, limit: number = 10): Promise<ResearchHospitalResponse> {
  const response = await fetch(`${API_BASE_URL}/research`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
    },
    body: JSON.stringify({ location, limit }),
  });

  if (!response.ok) {
    throw new Error('Failed to research orthopedic hospitals');
  }

  return response.json();
}
