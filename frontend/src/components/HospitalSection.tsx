import React, { useState, useEffect } from 'react';
import { Search, MapPin, Building2, AlertTriangle, ShieldCheck, Info, Sparkles, BookOpen } from 'lucide-react';
import {
  fetchGlobalHospitalReference,
  researchBestHospitals,
  GlobalHospitalResponse,
  ResearchHospitalResponse
} from '../services/hospitalApi';
import { GlobalReferenceCard } from './GlobalReferenceCard';
import { HospitalCard } from './HospitalCard';
import { HospitalDisclaimer } from './HospitalDisclaimer';

export const HospitalSection: React.FC = () => {
  const [globalRef, setGlobalRef] = useState<GlobalHospitalResponse | null>(null);
  const [locationInput, setLocationInput] = useState<string>('Coimbatore');
  const [researchResults, setResearchResults] = useState<ResearchHospitalResponse | null>(null);
  const [loading, setLoading] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);
  const [showMethodology, setShowMethodology] = useState<boolean>(false);

  useEffect(() => {
    // Load Stage 1 Global Reference on initial mount
    fetchGlobalHospitalReference()
      .then((data) => setGlobalRef(data))
      .catch((err) => console.error('Failed to load global reference hospital:', err));

    // Execute initial Web Research for Coimbatore
    handleResearchSearch('Coimbatore');
  }, []);

  const handleResearchSearch = async (locQuery: string) => {
    if (!locQuery || locQuery.trim().length === 0) return;
    setLoading(true);
    setError(null);

    try {
      const res = await researchBestHospitals(locQuery);
      setResearchResults(res);
    } catch (err: any) {
      console.error('Research search error:', err);
      setError(err.message || 'Failed to research hospitals for this location. Please try again.');
    } finally {
      setLoading(false);
    }
  };

  const onSubmitSearch = (e: React.FormEvent) => {
    e.preventDefault();
    handleResearchSearch(locationInput);
  };

  return (
    <div className="glass-panel hospital-section-container">
      <div className="section-header">
        <h3 className="section-title">
          <Building2 size={22} className="icon-teal" />
          <span>Find the Best Orthopedic Hospitals</span>
        </h3>
      </div>

      {/* Stage 1: Configurable Global Reference */}
      {globalRef && <GlobalReferenceCard data={globalRef} />}

      {/* Web-Research Location Search Box */}
      <div className="stage2-location-container">
        <div className="location-prompt-box">
          <div className="prompt-heading">
            <Sparkles size={18} className="text-cyan" />
            <span>Search & Research Top Orthopedic Hospitals Worldwide</span>
          </div>
          <p className="prompt-sub">
            Enter a city, state, pincode, or country to dynamically research premier orthopedic specialty centers backed by web evidence, hospital rankings, and geolocation.
          </p>

          <form onSubmit={onSubmitSearch} className="search-form">
            <div className="search-input-wrapper">
              <MapPin size={16} className="search-icon" />
              <input
                type="text"
                placeholder="Enter city (e.g. Coimbatore, Chennai, Bengaluru, New York)"
                value={locationInput}
                onChange={(e) => setLocationInput(e.target.value)}
                className="location-input"
              />
            </div>
            <button type="submit" disabled={loading} className="search-btn flex items-center gap-2">
              {loading ? <div className="spinner-sm" /> : <Search size={16} />}
              <span>{loading ? 'Researching...' : 'Search'}</span>
            </button>
          </form>

          {error && (
            <div className="location-error-msg">
              <AlertTriangle size={14} />
              <span>{error}</span>
            </div>
          )}
        </div>

        {/* Researched Results List */}
        {researchResults && (
          <div className="nearby-results-wrapper">
            <div className="results-header-row">
              <div>
                <h4 className="nearby-results-title">
                  Top Orthopedic Hospitals in {researchResults.resolved_location}
                </h4>
                <p className="methodology-note">
                  Geocoded coordinates & multi-source web research verified
                </p>
              </div>
              <span className="results-count-badge">
                {researchResults.total_selected} premier centers selected
              </span>
            </div>

            <div className="hospital-cards-grid">
              {researchResults.hospitals.map((h, idx) => (
                <HospitalCard key={idx} hospital={h} />
              ))}
            </div>

            {/* How these recommendations are determined */}
            <div className="methodology-accordion">
              <button
                type="button"
                onClick={() => setShowMethodology(!showMethodology)}
                className="methodology-toggle-btn"
              >
                <BookOpen size={16} className="text-cyan" />
                <span>How these recommendations are determined</span>
                <span className="toggle-indicator">{showMethodology ? '▲ Hide' : '▼ View Methodology'}</span>
              </button>

              {showMethodology && (
                <div className="methodology-content-box">
                  <p>{researchResults.methodology_explanation}</p>
                  <ul>
                    <li><strong>Location Resolution:</strong> City input is resolved to normalized state and country boundaries before searching.</li>
                    <li><strong>Web Research Engine:</strong> Executes multi-query web research across reputable rankings, medical publications, official hospital portals, and healthcare indexes.</li>
                    <li><strong>Evidence Collection:</strong> Extracts verified department specialization (Trauma, Spine, Arthroplasty, Joint Replacement) and source citations.</li>
                    <li><strong>Multi-Factor Ranking:</strong> Scores candidates based on specialization depth, independent source citations, reputation signals, and geographical proximity.</li>
                    <li><strong>Map Geocoding:</strong> Every selected hospital is geocoded to provide precise latitude/longitude map coordinates and navigation links.</li>
                  </ul>
                </div>
              )}
            </div>

            {/* Stage 7 Mandatory Disclaimer */}
            <HospitalDisclaimer text={researchResults.disclaimer} />
          </div>
        )}
      </div>
    </div>
  );
};
