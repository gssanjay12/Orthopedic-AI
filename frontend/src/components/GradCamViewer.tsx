import React, { useState } from 'react';
import { Eye, Layers, Flame } from 'lucide-react';

interface GradCamViewerProps {
  originalB64: string;
  heatmapB64: string;
  overlayB64: string;
}

type ViewMode = 'overlay' | 'heatmap' | 'original';

export const GradCamViewer: React.FC<GradCamViewerProps> = ({
  originalB64,
  heatmapB64,
  overlayB64
}) => {
  const [mode, setMode] = useState<ViewMode>('overlay');

  const getCurrentImage = () => {
    switch (mode) {
      case 'original':
        return originalB64;
      case 'heatmap':
        return heatmapB64;
      case 'overlay':
      default:
        return overlayB64;
    }
  };

  return (
    <div className="gradcam-viewer">
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
        <span style={{ fontSize: '0.9rem', fontWeight: 600, color: 'var(--text-primary)', display: 'flex', alignItems: 'center', gap: '0.4rem' }}>
          <Flame size={18} color="var(--accent-teal)" />
          Grad-CAM Model Attention Map
        </span>
      </div>

      <div className="view-tabs">
        <button
          className={`tab-btn ${mode === 'overlay' ? 'active' : ''}`}
          onClick={() => setMode('overlay')}
        >
          <Layers size={14} style={{ display: 'inline', marginRight: '4px' }} />
          Blended Overlay
        </button>
        <button
          className={`tab-btn ${mode === 'heatmap' ? 'active' : ''}`}
          onClick={() => setMode('heatmap')}
        >
          <Flame size={14} style={{ display: 'inline', marginRight: '4px' }} />
          Activation Heatmap
        </button>
        <button
          className={`tab-btn ${mode === 'original' ? 'active' : ''}`}
          onClick={() => setMode('original')}
        >
          <Eye size={14} style={{ display: 'inline', marginRight: '4px' }} />
          Original X-Ray
        </button>
      </div>

      <div className="gradcam-display">
        <img src={getCurrentImage()} alt="Grad-CAM Visualization" />
      </div>
    </div>
  );
};
