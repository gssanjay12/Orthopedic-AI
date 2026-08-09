import React from 'react';
import { AlertTriangle } from 'lucide-react';

interface DisclaimerProps {
  disclaimerText: string;
}

export const DisclaimerModal: React.FC<DisclaimerProps> = ({ disclaimerText }) => {
  return (
    <div className="disclaimer-card">
      <AlertTriangle className="disclaimer-icon" size={20} />
      <div>
        <strong style={{ color: '#fca5a5', display: 'block', marginBottom: '0.2rem', textTransform: 'uppercase', fontSize: '0.75rem', letterSpacing: '0.05em' }}>
          Research & Non-Clinical Disclaimer
        </strong>
        <p>{disclaimerText}</p>
      </div>
    </div>
  );
};
