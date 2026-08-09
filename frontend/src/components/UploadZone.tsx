import React, { useRef, useState } from 'react';
import { UploadCloud, Image as ImageIcon, Sparkles, AlertCircle } from 'lucide-react';

interface UploadZoneProps {
  onFileSelect: (file: File) => void;
  onAnalyze: () => void;
  selectedFile: File | null;
  previewUrl: string | null;
  loading: boolean;
  error: string | null;
}

export const UploadZone: React.FC<UploadZoneProps> = ({
  onFileSelect,
  onAnalyze,
  selectedFile,
  previewUrl,
  loading,
  error
}) => {
  const fileInputRef = useRef<HTMLInputElement>(null);
  const [isDragOver, setIsDragOver] = useState(false);

  const handleDragOver = (e: React.DragEvent) => {
    e.preventDefault();
    setIsDragOver(true);
  };

  const handleDragLeave = () => {
    setIsDragOver(false);
  };

  const handleDrop = (e: React.DragEvent) => {
    e.preventDefault();
    setIsDragOver(false);
    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
      const file = e.dataTransfer.files[0];
      if (file.type.startsWith('image/')) {
        onFileSelect(file);
      }
    }
  };

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    if (e.target.files && e.target.files[0]) {
      onFileSelect(e.target.files[0]);
    }
  };

  return (
    <div className="glass-panel upload-card">
      <h2 className="card-title">
        <UploadCloud className="text-teal" size={22} />
        Knee Radiograph Input
      </h2>

      <input
        type="file"
        ref={fileInputRef}
        onChange={handleFileChange}
        accept="image/png, image/jpeg, image/jpg"
        style={{ display: 'none' }}
      />

      <div
        className={`dropzone ${isDragOver ? 'active' : ''}`}
        onDragOver={handleDragOver}
        onDragLeave={handleDragLeave}
        onDrop={handleDrop}
        onClick={() => fileInputRef.current?.click()}
      >
        {previewUrl ? (
          <div className="preview-container">
            <img src={previewUrl} alt="X-Ray Preview" className="preview-image" />
          </div>
        ) : (
          <>
            <div className="upload-icon">
              <ImageIcon size={28} />
            </div>
            <div>
              <p style={{ fontWeight: 600, color: 'var(--text-primary)', fontSize: '1.05rem' }}>
                Drag & drop Knee X-Ray image here
              </p>
              <p style={{ fontSize: '0.85rem', color: 'var(--text-secondary)', marginTop: '0.2rem' }}>
                Supports PNG, JPEG, JPG (224x224 or full radiograph)
              </p>
            </div>
          </>
        )}
      </div>

      {error && (
        <div style={{ color: '#ef4444', fontSize: '0.85rem', display: 'flex', alignItems: 'center', gap: '0.4rem' }}>
          <AlertCircle size={16} />
          <span>{error}</span>
        </div>
      )}

      <button
        className="analyze-btn"
        onClick={onAnalyze}
        disabled={!selectedFile || loading}
      >
        {loading ? (
          <>
            <div className="spinner"></div>
            <span>Evaluating Diagnostic Features...</span>
          </>
        ) : (
          <>
            <Sparkles size={20} />
            <span>Analyze KL Osteoarthritis Grade</span>
          </>
        )}
      </button>
    </div>
  );
};
