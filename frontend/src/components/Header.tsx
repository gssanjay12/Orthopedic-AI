import React from 'react';
import { Activity, ShieldCheck, Cpu } from 'lucide-react';
import { ModelInfoResponse } from '../services/api';

interface HeaderProps {
  modelInfo: ModelInfoResponse | null;
}

export const Header: React.FC<HeaderProps> = ({ modelInfo }) => {
  return (
    <header className="glass-panel app-header">
      <div className="brand-wrapper">
        <div className="brand-logo">🦴</div>
        <div>
          <h1 className="brand-title">Orthopedic-AI</h1>
          <div className="brand-subtitle">Knee Osteoarthritis Diagnostic Intelligence V1</div>
        </div>
      </div>

      <div className="header-badges">
        <div className="meta-badge">
          <Cpu size={14} />
          <span>Model: <strong>DenseNet121 Ordinal</strong></span>
        </div>
        <div className="meta-badge">
          <Activity size={14} />
          <span>Test QWK: <strong>0.8515</strong></span>
        </div>
        {modelInfo && (
          <div className="meta-badge">
            <ShieldCheck size={14} />
            <span>Device: <strong>{modelInfo.device}</strong></span>
          </div>
        )}
      </div>
    </header>
  );
};
