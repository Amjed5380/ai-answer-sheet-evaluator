/**
 * API service to communicate with FastAPI backend.
 */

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

export async function extractPDF(file) {
  const formData = new FormData();
  formData.append('file', file);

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

export async function listSavedResults() {
  const res = await fetch(`${API_BASE_URL}/api/results`);
  if (!res.ok) {
    throw new Error('Failed to fetch saved results');
  }
  return await res.json();
}
