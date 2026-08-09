import React from 'react';
import { Globe, ExternalLink, Award, Calendar, CheckCircle } from 'lucide-react';
import { GlobalHospitalResponse } from '../services/hospitalApi';

interface GlobalReferenceCardProps {
  data: GlobalHospitalResponse;
}

export const GlobalReferenceCard: React.FC<GlobalReferenceCardProps> = ({ data }) => {
  return (
    <div className="global-reference-card">
      <div className="global-card-header">
        <div className="global-title-tag">
          <Globe size={16} />
          <span>{data.title}</span>
        </div>
        <div className="ranking-badge">
          <Award size={14} />
          <span>{data.ranking_organization} {data.ranking_year} ({data.ranking_position})</span>
        </div>
      </div>

      <div className="global-card-body">
        <h3 className="global-hospital-name">{data.hospital_name}</h3>
        <div className="global-hospital-location">{data.city}, {data.country}</div>
        
        <div className="global-citation-box">
          <p>"{data.citation}"</p>
        </div>

        <div className="global-meta-footer">
          <div className="meta-item">
            <Calendar size={13} />
            <span>Last Verified: <strong>{data.last_verified_date}</strong></span>
          </div>
          <a
            href={data.source_url}
            target="_blank"
            rel="noopener noreferrer"
            className="source-link"
          >
            <span>View Newsweek Ranking Source</span>
            <ExternalLink size={13} />
          </a>
        </div>
      </div>
    </div>
  );
};
