import React, { Suspense, lazy, useState, useEffect } from 'react';
import {
  FileText,
  Sparkles,
  RefreshCw,
  Trash2,
  AlertTriangle,
  Layers,
} from 'lucide-react';
import PDFUploader from '../components/PDFUploader';
import ExtractionResults from '../components/ExtractionResults';
import ProcessingStatus from '../components/ProcessingStatus';
import TokenUsage from '../components/TokenUsage';

const PDFViewer = lazy(() => import('../components/PDFViewer'));
import { checkHealth, extractPDF } from '../services/extractionApi';
import { downloadAnswerSheetPdf, getStoredUser } from '../services/api';
import { PDF_CATEGORIES, isValidRemotePdfUrl, uploadPdfToSupabase } from '../services/supabaseStorage';

export default function Home() {
  const [health, setHealth] = useState({
    status: 'checking',
    gemini_configured: false,
    model: 'gemini-3.5-flash-lite',
    max_pdf_size_mb: 50,
  });

  const [selectedFile, setSelectedFile] = useState(null);
  const [remotePdfUrl, setRemotePdfUrl] = useState(null);
  const [isProcessing, setIsProcessing] = useState(false);
  const [processingStep, setProcessingStep] = useState('');
  const [extractionResponse, setExtractionResponse] = useState(null);
  const [error, setError] = useState(null);

  // Mobile navigation tabs ('pdf' | 'results')
  const [mobileTab, setMobileTab] = useState('results');

  useEffect(() => {
    fetchHealthStatus();
  }, []);

  const fetchHealthStatus = async () => {
    try {
      const data = await checkHealth();
      setHealth(data);
    } catch (err) {
      console.error('Failed to load health status:', err);
    }
  };

  const currentUserId = getStoredUser()?.id || 'guest';

  const handleFileSelected = async (file) => {
    setSelectedFile(file);
    setRemotePdfUrl(null);
    setExtractionResponse(null);
    setError(null);
    if (file) {
      const up = await uploadPdfToSupabase(file, PDF_CATEGORIES.QUICK_EXTRACTOR, {
        userId: currentUserId,
      }).catch(() => null);
      if (up?.publicUrl && isValidRemotePdfUrl(up.publicUrl)) {
        setRemotePdfUrl(up.publicUrl);
      }
    }
  };

  const handleRemoveFile = () => {
    setSelectedFile(null);
    setRemotePdfUrl(null);
    setExtractionResponse(null);
    setError(null);
  };

  const handleExtract = async () => {
    if (!selectedFile || isProcessing) return;

    setIsProcessing(true);
    setError(null);
    setProcessingStep('Sending complete PDF document in a single request to Gemini...');

    try {
      const response = await extractPDF(selectedFile, {
        pdfUrl: remotePdfUrl,
        userId: currentUserId,
      });
      if (response?.pdf_url && isValidRemotePdfUrl(response.pdf_url)) {
        setRemotePdfUrl(response.pdf_url);
      }
      setExtractionResponse(response);
      setMobileTab('results');
    } catch (err) {
      console.error('Extraction error:', err);
      setError(err.message || 'An error occurred during answer sheet extraction.');
    } finally {
      setIsProcessing(false);
      setProcessingStep('');
    }
  };

  return (
    <div style={{ display: 'flex', flexDirection: 'column', minHeight: '100vh' }}>
      {/* App Header */}
      <header className="app-header">
        <div className="brand-wrapper">
          <div className="brand-icon">
            <FileText size={20} />
          </div>
          <div>
            <div className="brand-title">AI Answer Sheet Evaluator</div>
            <div className="brand-subtitle">
              Phase 1 &bull; Verbatim answer-sheet digitization and visual extraction
            </div>
          </div>
        </div>

        <div className="header-status-area">
          <span className="model-badge" title="Gemini model configured in backend">
            {health.model}
          </span>
          {!health.gemini_configured && (
            <span
              className="model-badge"
              style={{ backgroundColor: '#fff1f2', color: '#be123c', borderColor: '#fecdd3' }}
              title="GEMINI_API_KEY is missing in backend .env"
            >
              API Key Not Set
            </span>
          )}
        </div>
      </header>

      {/* Main Content Area */}
      <main className="main-container">
        {/* Error notification banner */}
        {error && (
          <div className="error-banner">
            <div style={{ display: 'flex', alignItems: 'center', gap: '0.6rem' }}>
              <AlertTriangle size={18} />
              <span><strong>Extraction Error:</strong> {error}</span>
            </div>
            <button
              type="button"
              className="btn btn-sm btn-danger-outline"
              onClick={() => setError(null)}
            >
              Dismiss
            </button>
          </div>
        )}

        {/* Upload Hero (when no file selected) */}
        {!selectedFile && (
          <div className="upload-hero">
            <h2>Digitize Scanned Answer Sheet</h2>
            <p>
              Upload a complete scanned PDF answer sheet. Gemini will visually inspect the entire document
              in a single pass, transcribing student handwriting word-for-word and capturing figures objectively.
            </p>

            <PDFUploader
              onFileSelected={handleFileSelected}
              maxPdfSizeMb={health.max_pdf_size_mb || 50}
            />

            <div style={{
              display: 'grid',
              gridTemplateColumns: 'repeat(auto-fit, minmax(200px, 1fr))',
              gap: '1rem',
              marginTop: '2.5rem',
              textAlign: 'left'
            }}>
              <div style={{ padding: '0.85rem', background: '#f8fafc', borderRadius: '6px', border: '1px solid #e2e8f0' }}>
                <div style={{ fontWeight: 600, fontSize: '0.85rem', color: 'var(--burgundy-dark)', marginBottom: '0.25rem' }}>
                  Single-Pass Processing
                </div>
                <div style={{ fontSize: '0.78rem', color: 'var(--text-secondary)' }}>
                  No page splitting, no local OCR. The full multi-page PDF is analyzed as one coherent context.
                </div>
              </div>

              <div style={{ padding: '0.85rem', background: '#f8fafc', borderRadius: '6px', border: '1px solid #e2e8f0' }}>
                <div style={{ fontWeight: 600, fontSize: '0.85rem', color: 'var(--burgundy-dark)', marginBottom: '0.25rem' }}>
                  Forensic Verbatim
                </div>
                <div style={{ fontSize: '0.78rem', color: 'var(--text-secondary)' }}>
                  Character-for-character transcription. Preserves spelling, grammar, LaTeX equations, and strikes.
                </div>
              </div>

              <div style={{ padding: '0.85rem', background: '#f8fafc', borderRadius: '6px', border: '1px solid #e2e8f0' }}>
                <div style={{ fontWeight: 600, fontSize: '0.85rem', color: 'var(--burgundy-dark)', marginBottom: '0.25rem' }}>
                  Objective Visuals
                </div>
                <div style={{ fontSize: '0.78rem', color: 'var(--text-secondary)' }}>
                  Detailed objective descriptions of diagrams, circuits, flowcharts, tables, axes, and exact labels.
                </div>
              </div>
            </div>
          </div>
        )}

        {/* Selected File & Action Bar */}
        {selectedFile && (
          <div>
            <div className="file-bar">
              <div className="file-info">
                <FileText size={22} className="text-muted" />
                <div className="file-details">
                  <h4>{selectedFile.name}</h4>
                  <span>
                    {(selectedFile.size / (1024 * 1024)).toFixed(2)} MB &bull; Ready for single-pass Gemini digitization
                  </span>
                </div>
              </div>

              <div className="file-actions">
                <button
                  type="button"
                  className="btn btn-outline btn-sm"
                  onClick={handleRemoveFile}
                  disabled={isProcessing}
                >
                  <Trash2 size={13} />
                  <span>Remove</span>
                </button>

                <button
                  type="button"
                  className="btn btn-primary btn-sm"
                  onClick={handleExtract}
                  disabled={isProcessing}
                >
                  {isProcessing ? (
                    <>
                      <RefreshCw size={13} className="animate-spin" />
                      <span>Processing...</span>
                    </>
                  ) : (
                    <>
                      <Sparkles size={13} />
                      <span>{extractionResponse ? 'Re-Extract Answers' : 'Extract Answers'}</span>
                    </>
                  )}
                </button>
              </div>
            </div>

            {/* Token Usage & Metrics Strip (when results are available) */}
            {extractionResponse && (
              <TokenUsage
                usage={extractionResponse.usage}
                duration={extractionResponse.processing_time_seconds}
                model={extractionResponse.model}
                studentMetadata={extractionResponse.extraction.student_metadata}
              />
            )}

            {/* Side-by-Side Review Workspace */}
            <div className="workspace-grid">
              {/* Left Panel: Original Answer Sheet PDF */}
              <div className="workspace-panel">
                <div className="panel-header">
                  <div className="panel-title">
                    <FileText size={16} />
                    <span>Original Answer Sheet</span>
                  </div>
                  <span style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>
                    Scanned PDF Document
                  </span>
                </div>
                <div style={{ flex: 1, minHeight: 0 }}>
                  <Suspense fallback={<div style={{ padding: '2rem', textAlign: 'center', fontSize: '0.85rem', color: 'var(--text-muted)' }}>Loading PDF viewer...</div>}>
                    <PDFViewer
                      fileUrl={isValidRemotePdfUrl(remotePdfUrl) ? remotePdfUrl : null}
                      file={isValidRemotePdfUrl(remotePdfUrl) ? null : selectedFile}
                      onDownload={
                        isValidRemotePdfUrl(remotePdfUrl)
                          ? () =>
                              downloadAnswerSheetPdf({
                                pdfUrl: remotePdfUrl,
                                filename: selectedFile?.name || 'answer_sheet.pdf',
                              })
                          : undefined
                      }
                      downloadLabel="Download PDF"
                    />
                  </Suspense>
                </div>
              </div>

              {/* Right Panel: Extracted Answers / Processing State */}
              <div className="workspace-panel">
                <div className="panel-header">
                  <div className="panel-title">
                    <Layers size={16} />
                    <span>Extracted Answers & Visuals</span>
                  </div>
                  <span style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>
                    Verbatim Digitization
                  </span>
                </div>

                <div style={{ flex: 1, minHeight: 0, overflow: 'hidden' }}>
                  {isProcessing ? (
                    <ProcessingStatus model={health.model} step={processingStep} />
                  ) : extractionResponse ? (
                    <ExtractionResults
                      extractionResult={extractionResponse.extraction}
                      filename={selectedFile.name.replace(/\.pdf$/i, '.json')}
                    />
                  ) : (
                    <div style={{
                      display: 'flex',
                      flexDirection: 'column',
                      alignItems: 'center',
                      justifyContent: 'center',
                      height: '100%',
                      padding: '2rem',
                      textAlign: 'center',
                      color: 'var(--text-muted)'
                    }}>
                      <Sparkles size={36} style={{ color: 'var(--burgundy-primary)', marginBottom: '1rem', opacity: 0.8 }} />
                      <h3 style={{ fontSize: '1.05rem', color: 'var(--burgundy-dark)', marginBottom: '0.5rem' }}>
                        Ready to Extract
                      </h3>
                      <p style={{ fontSize: '0.85rem', maxWidth: '360px', marginBottom: '1.5rem' }}>
                        Click <strong>"Extract Answers"</strong> above to send the entire PDF to Gemini in a single request.
                      </p>
                      <button
                        type="button"
                        className="btn btn-primary"
                        onClick={handleExtract}
                      >
                        <Sparkles size={14} />
                        <span>Extract Answers</span>
                      </button>
                    </div>
                  )}
                </div>
              </div>
            </div>
          </div>
        )}
      </main>
    </div>
  );
}
