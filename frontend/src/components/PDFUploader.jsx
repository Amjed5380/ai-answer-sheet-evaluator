import React, { useRef, useState } from 'react';
import { UploadCloud, File, AlertTriangle } from 'lucide-react';

export default function PDFUploader({ onFileSelected, maxPdfSizeMb = 50 }) {
  const [isDragOver, setIsDragOver] = useState(false);
  const [error, setError] = useState(null);
  const inputRef = useRef(null);

  const validateAndSelect = (file) => {
    setError(null);
    if (!file) return;

    if (!file.name.toLowerCase().endsWith('.pdf') && file.type !== 'application/pdf') {
      setError('Invalid file type. Please upload a PDF document (.pdf).');
      return;
    }

    const maxBytes = maxPdfSizeMb * 1024 * 1024;
    if (file.size > maxBytes) {
      setError(`File size (${(file.size / (1024 * 1024)).toFixed(1)} MB) exceeds the ${maxPdfSizeMb} MB limit.`);
      return;
    }

    onFileSelected(file);
  };

  const handleDragOver = (e) => {
    e.preventDefault();
    setIsDragOver(true);
  };

  const handleDragLeave = () => {
    setIsDragOver(false);
  };

  const handleDrop = (e) => {
    e.preventDefault();
    setIsDragOver(false);
    if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
      validateAndSelect(e.dataTransfer.files[0]);
    }
  };

  const handleChange = (e) => {
    if (e.target.files && e.target.files.length > 0) {
      validateAndSelect(e.target.files[0]);
    }
  };

  return (
    <div>
      <div
        className={`dropzone ${isDragOver ? 'active' : ''}`}
        onDragOver={handleDragOver}
        onDragLeave={handleDragLeave}
        onDrop={handleDrop}
        onClick={() => inputRef.current?.click()}
      >
        <input
          type="file"
          ref={inputRef}
          onChange={handleChange}
          accept="application/pdf,.pdf"
          style={{ display: 'none' }}
        />
        <UploadCloud size={44} className="dropzone-icon" />
        <div className="dropzone-text">
          Drag & Drop Scanned Student Answer Sheet PDF here
        </div>
        <div className="dropzone-hint">
          or click to browse from your device (Max {maxPdfSizeMb} MB)
        </div>
      </div>

      {error && (
        <div className="error-banner" style={{ marginTop: '0.85rem' }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
            <AlertTriangle size={16} />
            <span>{error}</span>
          </div>
        </div>
      )}
    </div>
  );
}
