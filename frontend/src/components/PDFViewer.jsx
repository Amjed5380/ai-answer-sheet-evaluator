import React, { useState, useEffect } from 'react';
import { ZoomIn, ZoomOut, RotateCcw, ExternalLink, FileText } from 'lucide-react';

export default function PDFViewer({ file, fileUrl }) {
  const [zoom, setZoom] = useState(100);
  const [currentUrl, setCurrentUrl] = useState(null);

  useEffect(() => {
    if (fileUrl) {
      setCurrentUrl(fileUrl);
    } else if (file) {
      const url = URL.createObjectURL(file);
      setCurrentUrl(url);
      return () => URL.revokeObjectURL(url);
    }
  }, [file, fileUrl]);

  const handleZoomIn = () => setZoom((prev) => Math.min(prev + 15, 200));
  const handleZoomOut = () => setZoom((prev) => Math.max(prev - 15, 60));
  const handleResetZoom = () => setZoom(100);

  if (!currentUrl) {
    return (
      <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'center', height: '100%', color: 'var(--text-muted)' }}>
        <FileText size={28} />
        <span style={{ marginLeft: '0.5rem' }}>No PDF Loaded</span>
      </div>
    );
  }

  return (
    <div style={{ display: 'flex', flexDirection: 'column', height: '100%' }}>
      {/* Viewer toolbar */}
      <div style={{
        display: 'flex',
        alignItems: 'center',
        justifyContent: 'space-between',
        padding: '0.4rem 0.85rem',
        backgroundColor: 'var(--bg-primary)',
        borderBottom: '1px solid var(--border-color)',
        fontSize: '0.8rem'
      }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: '0.4rem' }}>
          <span style={{ fontWeight: 600, color: 'var(--text-secondary)' }}>Zoom: {zoom}%</span>
          <button
            type="button"
            className="btn btn-outline btn-sm"
            onClick={handleZoomOut}
            title="Zoom Out"
            style={{ padding: '0.2rem 0.4rem' }}
          >
            <ZoomOut size={13} />
          </button>
          <button
            type="button"
            className="btn btn-outline btn-sm"
            onClick={handleZoomIn}
            title="Zoom In"
            style={{ padding: '0.2rem 0.4rem' }}
          >
            <ZoomIn size={13} />
          </button>
          <button
            type="button"
            className="btn btn-outline btn-sm"
            onClick={handleResetZoom}
            title="Reset Zoom"
            style={{ padding: '0.2rem 0.4rem' }}
          >
            <RotateCcw size={13} />
          </button>
        </div>

        <a
          href={currentUrl}
          target="_blank"
          rel="noopener noreferrer"
          className="btn btn-outline btn-sm"
          style={{ padding: '0.2rem 0.5rem', textDecoration: 'none' }}
          title="Open in new window"
        >
          <ExternalLink size={13} />
          <span>Open Fullscreen</span>
        </a>
      </div>

      {/* PDF View Container */}
      <div style={{ flex: 1, position: 'relative', overflow: 'hidden', backgroundColor: '#525659' }}>
        <iframe
          src={`${currentUrl}#zoom=${zoom}`}
          title="Original PDF Student Answer Sheet"
          className="pdf-iframe"
          style={{
            width: '100%',
            height: '100%',
            border: 'none',
            display: 'block'
          }}
        />
      </div>
    </div>
  );
}
