import React from 'react';
import { PredictionResponse } from '../services/api';
import { GradCamViewer } from './GradCamViewer';
import { CheckCircle2, BarChart2, FileText } from 'lucide-react';

interface AnalysisResultsProps {
  result: PredictionResponse;
}

export const AnalysisResults: React.FC<AnalysisResultsProps> = ({ result }) => {
  const gradeClass = `grade-${result.predicted_grade}`;

  const getBarColor = (g: number) => {
    switch (g) {
      case 0: return 'var(--grade-0)';
      case 1: return 'var(--grade-1)';
      case 2: return 'var(--grade-2)';
      case 3: return 'var(--grade-3)';
      case 4: return 'var(--grade-4)';
      default: return 'var(--accent-teal)';
    }
  };

  return (
    <div className="glass-panel results-card">
      <div className={`severity-banner ${gradeClass}`}>
        <div>
          <div className="severity-title">
            KL Grade {result.predicted_grade}: {result.predicted_class_name}
          </div>
          <div className="severity-sub">{result.severity}</div>
        </div>
        <div className="grade-pill">{result.predicted_grade}</div>
      </div>

      <div className="description-box">
        <div style={{ fontWeight: 600, color: 'var(--text-primary)', marginBottom: '0.4rem', display: 'flex', alignItems: 'center', gap: '0.4rem' }}>
          <FileText size={16} color="var(--accent-cyan)" />
          Radiographic Assessment Summary
        </div>
        <p>{result.description}</p>
      </div>

      <div className="confidence-section">
        <div style={{ fontWeight: 600, fontSize: '0.9rem', color: 'var(--text-primary)', display: 'flex', alignItems: 'center', gap: '0.4rem' }}>
          <BarChart2 size={18} color="var(--accent-cyan)" />
          Model Confidence Distribution
        </div>

        <div style={{ display: 'flex', flexDirection: 'column', gap: '0.6rem', marginTop: '0.4rem' }}>
          {result.class_probabilities.map((prob) => (
            <div key={prob.grade} className="prob-row">
              <div className="prob-header">
                <span>Grade {prob.grade} ({prob.name})</span>
                <strong>{prob.pct_formatted}</strong>
              </div>
              <div className="bar-track">
                <div
                  className="bar-fill"
                  style={{
                    width: `${prob.probability * 100}%`,
                    backgroundColor: getBarColor(prob.grade)
                  }}
                />
              </div>
            </div>
          ))}
        </div>
      </div>

      <GradCamViewer
        originalB64={result.original_image_b64}
        heatmapB64={result.heatmap_image_b64}
        overlayB64={result.overlay_image_b64}
      />
    </div>
  );
};
