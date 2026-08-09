import React from 'react';
import { MapPin, Navigation, Star, CheckCircle2, Stethoscope, ShieldCheck, Info, ExternalLink } from 'lucide-react';
import { ResearchedHospitalItem } from '../services/hospitalApi';

interface HospitalCardProps {
  hospital: ResearchedHospitalItem;
}

export const HospitalCard: React.FC<HospitalCardProps> = ({ hospital }) => {
  const getRelevanceBadgeClass = (score: number) => {
    switch (score) {
      case 4: return 'rel-badge-4';
      case 3: return 'rel-badge-3';
      case 2: return 'rel-badge-2';
      default: return 'rel-badge-1';
    }
  };

  return (
    <div className="nearby-hospital-card">
      <div className="hospital-header-row">
        <div className="hospital-main-info">
          <div className="rank-and-badge-row">
            <span className="rank-number-pill">#{hospital.rank} Ranked</span>
            <div className={`relevance-score-badge ${getRelevanceBadgeClass(hospital.specialty_rank)}`}>
              <ShieldCheck size={12} />
              <span>{hospital.specialty_label}</span>
            </div>
          </div>
          <h4 className="nearby-hospital-name">{hospital.name}</h4>
          <div className="hospital-address">
            <MapPin size={14} className="icon-teal" />
            <span>{hospital.address} (Lat: {hospital.latitude.toFixed(4)}, Lon: {hospital.longitude.toFixed(4)})</span>
          </div>
        </div>
        <div className="distance-pill">
          <Navigation size={12} />
          <span>{hospital.distance_formatted}</span>
        </div>
      </div>

      <div className="selection-reason-box">
        <Info size={14} className="text-cyan flex-shrink-0" />
        <div>
          <strong>Why it was selected:</strong> {hospital.reason}
        </div>
      </div>

      <div className="hospital-metrics-row">
        <div className="rating-tag">
          <Star size={13} fill="#f59e0b" color="#f59e0b" />
          <strong>{hospital.rating.toFixed(1)}</strong>
          <span className="reviews">({hospital.review_count} reviews)</span>
        </div>
        <div className="status-tag">
          <CheckCircle2 size={13} color="#10b981" />
          <span>Verified Healthcare Center</span>
        </div>
      </div>

      <div className="services-section">
        <span className="section-label">Orthopedic Specialties:</span>
        <div className="services-tags-row">
          {hospital.orthopedic_services.map((svc, idx) => (
            <span key={idx} className="service-chip">
              <Stethoscope size={11} />
              {svc}
            </span>
          ))}
        </div>
      </div>

      {hospital.evidence && hospital.evidence.length > 0 && (
        <div className="evidence-sources-box">
          <span className="section-label">Research & Evidence Sources:</span>
          {hospital.evidence.map((ev, idx) => (
            <div key={idx} className="evidence-item">
              <a href={ev.url} target="_blank" rel="noopener noreferrer" className="evidence-link">
                <ExternalLink size={12} />
                <span>{ev.source_name}</span>
              </a>
              <p className="evidence-snippet">"{ev.snippet}"</p>
            </div>
          ))}
        </div>
      )}

      <div className="hospital-card-footer-buttons">
        <a
          href={hospital.map_url}
          target="_blank"
          rel="noopener noreferrer"
          className="map-view-btn"
        >
          <MapPin size={14} />
          <span>View Map</span>
        </a>
        <a
          href={hospital.directions_url}
          target="_blank"
          rel="noopener noreferrer"
          className="directions-btn"
        >
          <Navigation size={14} />
          <span>Get Directions</span>
        </a>
      </div>
    </div>
  );
};
