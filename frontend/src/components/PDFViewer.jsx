import React, { useState, useEffect } from 'react';
import {
  ZoomIn,
  ZoomOut,
  RotateCcw,
  ExternalLink,
  FileText,
  Download,
  ChevronLeft,
  ChevronRight,
} from 'lucide-react';
import { getPdfFallbackMessage, isLegacyLocalPdfUrl } from '../services/supabaseStorage';

export default function PDFViewer({
  file,
  fileUrl,
  onDownload,
  downloadLabel = 'Download PDF',
  fallbackMessage = '',
}) {
  const [zoom, setZoom] = useState(100);
  const [page, setPage] = useState(1);
  const [currentUrl, setCurrentUrl] = useState(null);

  const isLegacyLocal = Boolean(fileUrl && !fileUrl.startsWith('blob:') && isLegacyLocalPdfUrl(fileUrl));

  useEffect(() => {
    setPage(1);
    if (fileUrl && !isLegacyLocal) {
      setCurrentUrl(fileUrl);
    } else if (file) {
      const url = URL.createObjectURL(file);
      setCurrentUrl(url);
      return () => URL.revokeObjectURL(url);
    } else {
      setCurrentUrl(null);
    }
  }, [file, fileUrl, isLegacyLocal]);

  const handleZoomIn = () => setZoom((prev) => Math.min(prev + 15, 200));
  const handleZoomOut = () => setZoom((prev) => Math.max(prev - 15, 60));
  const handleResetZoom = () => setZoom(100);
  const handlePrevPage = () => setPage((p) => Math.max(1, p - 1));
  const handleNextPage = () => setPage((p) => p + 1);

  if (!currentUrl) {
    const notice = fallbackMessage || (fileUrl ? getPdfFallbackMessage(fileUrl) : 'No PDF Loaded');
    return (
      <div style={{ display: 'flex', flexDirection: 'column', alignItems: 'center', justifyContent: 'center', height: '100%', padding: '1.5rem', textAlign: 'center', color: 'var(--text-muted)' }}>
        <FileText size={28} />
        <span style={{ marginTop: '0.5rem', fontSize: '0.85rem', maxWidth: '340px' }}>{notice}</span>
      </div>
    );
  }

  return (
    <div style={{ display: 'flex', flexDirection: 'column', height: '100%' }}>
      {/* Viewer toolbar */}
      <div style={{
        display: 'flex',
        flexWrap: 'wrap',
        alignItems: 'center',
        justifyContent: 'space-between',
        gap: '0.5rem',
        padding: '0.45rem 0.85rem',
        backgroundColor: 'var(--bg-primary)',
        borderBottom: '1px solid var(--border-color)',
        fontSize: '0.8rem'
      }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: '0.4rem', flexWrap: 'wrap' }}>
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

          <span style={{ marginLeft: '0.4rem', color: 'var(--border-color)' }}>|</span>

          <button
            type="button"
            className="btn btn-outline btn-sm"
            onClick={handlePrevPage}
            disabled={page <= 1}
            title="Previous Page"
            style={{ padding: '0.2rem 0.4rem' }}
          >
            <ChevronLeft size={13} />
          </button>
          <span style={{ fontWeight: 600, color: 'var(--text-secondary)', minWidth: '52px', textAlign: 'center' }}>
            Page {page}
          </span>
          <button
            type="button"
            className="btn btn-outline btn-sm"
            onClick={handleNextPage}
            title="Next Page"
            style={{ padding: '0.2rem 0.4rem' }}
          >
            <ChevronRight size={13} />
          </button>
        </div>

        <div style={{ display: 'flex', alignItems: 'center', gap: '0.4rem' }}>
          {onDownload && (
            <button
              type="button"
              onClick={onDownload}
              className="btn btn-outline btn-sm"
              style={{ padding: '0.2rem 0.55rem' }}
              title="Download Answer Sheet PDF"
            >
              <Download size={13} />
              <span>{downloadLabel}</span>
            </button>
          )}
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
      </div>

      {/* PDF View Container */}
      <div style={{ flex: 1, position: 'relative', overflow: 'hidden', backgroundColor: '#525659' }}>
        <iframe
          key={`${currentUrl}-${page}-${zoom}`}
          src={`${currentUrl}#page=${page}&zoom=${zoom}`}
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
