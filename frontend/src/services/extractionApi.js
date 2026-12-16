/**
 * API service to communicate with FastAPI backend.
 */

import { PDF_CATEGORIES, uploadPdfToSupabase } from './supabaseStorage';

const API_BASE_URL = ''; // Proxied via Vite to http://127.0.0.1:8000

export async function checkHealth() {
  try {
    const res = await fetch(`${API_BASE_URL}/api/health`);
    if (!res.ok) {
      throw new Error(`Health check failed with status: ${res.status}`);
    }
    return await res.json();
  } catch (err) {
    console.error('API health check error:', err);
    return {
      status: 'error',
      gemini_configured: false,
      model: 'unavailable',
      max_pdf_size_mb: 50,
      error: err.message
    };
  }
}

export async function extractPDF(file, { pdfUrl = null, userId = null } = {}) {
  let finalPdfUrl = pdfUrl;
  if (!finalPdfUrl && file) {
    try {
      const up = await uploadPdfToSupabase(file, PDF_CATEGORIES.QUICK_EXTRACTOR, {
        userId: userId || 'guest',
      });
      finalPdfUrl = up?.publicUrl || null;
    } catch (err) {
      console.warn('Quick Extractor Supabase upload skipped:', err?.message || err);
    }
  }

  const formData = new FormData();
  formData.append('file', file);
  if (finalPdfUrl) formData.append('pdf_url', finalPdfUrl);
  if (userId) formData.append('user_id', String(userId));

  const res = await fetch(`${API_BASE_URL}/api/extract`, {
    method: 'POST',
    body: formData,
  });

  const data = await res.json();
  if (!res.ok) {
    const errMsg = data.detail || 'Extraction failed on server.';
    throw new Error(errMsg);
  }

  return data;
}
