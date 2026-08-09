import React from 'react';
import { Info } from 'lucide-react';

interface HospitalDisclaimerProps {
  disclaimerText?: string;
}

export const HospitalDisclaimer: React.FC<HospitalDisclaimerProps> = ({ disclaimerText }) => {
  const defaultText =
    "Hospital information and rankings are provided for informational purposes and are not medical endorsements. " +
    "Rankings and services can change. Confirm services, availability, and suitability directly with the healthcare provider.";

  return (
    <div className="hospital-disclaimer-banner">
      <Info size={16} className="disclaimer-icon-info" />
      <span>{disclaimerText || defaultText}</span>
    </div>
  );
};
