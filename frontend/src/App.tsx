import React, { useState, useEffect } from 'react';
import { Header } from './components/Header';
import { UploadZone } from './components/UploadZone';
import { AnalysisResults } from './components/AnalysisResults';
import { HospitalSection } from './components/HospitalSection';
import { DisclaimerModal } from './components/DisclaimerModal';
import { fetchModelInfo, predictXray, ModelInfoResponse, PredictionResponse } from './services/api';
import { FileImage } from 'lucide-react';

export const App: React.FC = () => {
  const [modelInfo, setModelInfo] = useState<ModelInfoResponse | null>(null);
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<PredictionResponse | null>(null);

  useEffect(() => {
    fetchModelInfo()
      .then((info) => setModelInfo(info))
      .catch((err) => console.warn('Could not fetch model info at startup:', err));
  }, []);

  const handleFileSelect = (file: File) => {
    setSelectedFile(file);
    setError(null);
    const url = URL.createObjectURL(file);
    setPreviewUrl(url);
  };

  const handleAnalyze = async () => {
    if (!selectedFile) return;

    setLoading(true);
    setError(null);

    try {
      const res = await predictXray(selectedFile);
      setResult(res);
    } catch (err: any) {
      console.error('Prediction error:', err);
      setError(err.message || 'Model analysis failed. Make sure backend API is running on localhost:8000.');
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="app-container">
      <Header modelInfo={modelInfo} />

      <main className="dashboard-grid">
        <UploadZone
          onFileSelect={handleFileSelect}
          onAnalyze={handleAnalyze}
          selectedFile={selectedFile}
          previewUrl={previewUrl}
          loading={loading}
          error={error}
        />

        {result ? (
          <AnalysisResults result={result} />
        ) : (
          <div className="glass-panel" style={{ padding: '3rem 2rem', textAlign: 'center', display: 'flex', flexDirection: 'column', alignItems: 'center', justifyContent: 'center', gap: '1rem', color: 'var(--text-secondary)' }}>
            <div style={{ width: '64px', height: '64px', borderRadius: '50%', background: 'rgba(0, 180, 216, 0.08)', display: 'flex', alignItems: 'center', justifyContent: 'center', color: 'var(--accent-teal)' }}>
              <FileImage size={32} />
            </div>
            <div>
              <h3 style={{ color: 'var(--text-primary)', fontSize: '1.2rem', marginBottom: '0.4rem' }}>
                Awaiting X-Ray Analysis
              </h3>
              <p style={{ fontSize: '0.88rem', maxWidth: '340px', margin: '0 auto', lineHeight: '1.5' }}>
                Upload a Knee X-ray radiograph on the left panel and click <strong>Analyze</strong> to run DenseNet121 inference & Grad-CAM explainability.
              </p>
            </div>
          </div>
        )}
      </main>

      {/* Two-Stage Hospital Recommendation Section */}
      <HospitalSection />

      <DisclaimerModal
        disclaimerText="DISCLAIMER: This software is an artificial intelligence research demonstration tool. It is NOT a certified medical device and has NOT been validated for clinical diagnosis. Outputs must NEVER be used for patient diagnosis or treatment planning. Always consult a licensed radiologist or orthopedic specialist."
      />
    </div>
  );
};

export default App;
