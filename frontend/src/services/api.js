/**
 * Centralized authenticated API client for AI Answer Sheet Evaluator.
 * Automatically attaches JWT Bearer tokens from localStorage.
 */

import { PDF_CATEGORIES, uploadPdfToSupabase } from './supabaseStorage';

const TOKEN_KEY = 'ai_evaluator_token';
const USER_KEY = 'ai_evaluator_user';
const REMEMBER_EMAIL_KEY = 'ai_evaluator_remember_email';

const DEFAULT_CACHE_TTL_MS = 120_000;
const MAX_RESPONSE_CACHE = 120;
const MAX_PDF_BLOB_CACHE = 12;
const responseCache = new Map();
const inflightRequests = new Map();
const pdfBlobCache = new Map();

function clearApiCaches() {
  responseCache.clear();
  inflightRequests.clear();
  pdfBlobCache.clear();
}

export function getCachedApiData(path) {
  const entry = responseCache.get(path);
  return entry ? entry.data : null;
}

function setCachedApiData(path, data) {
  if (responseCache.has(path)) {
    responseCache.delete(path);
  } else if (responseCache.size >= MAX_RESPONSE_CACHE) {
    const oldestKey = responseCache.keys().next().value;
    if (oldestKey) responseCache.delete(oldestKey);
  }
  responseCache.set(path, { data, ts: Date.now() });
}

function invalidateCachePrefix(prefixes) {
  const list = Array.isArray(prefixes) ? prefixes : [prefixes];
  for (const key of responseCache.keys()) {
    if (list.some((p) => key.startsWith(p))) {
      responseCache.delete(key);
    }
  }
}

function getCachedPdfBlob(cacheKey) {
  const blob = pdfBlobCache.get(cacheKey);
  if (!blob) return null;
  pdfBlobCache.delete(cacheKey);
  pdfBlobCache.set(cacheKey, blob);
  return blob;
}

function setCachedPdfBlob(cacheKey, blob) {
  if (pdfBlobCache.has(cacheKey)) {
    pdfBlobCache.delete(cacheKey);
  } else if (pdfBlobCache.size >= MAX_PDF_BLOB_CACHE) {
    const oldestKey = pdfBlobCache.keys().next().value;
    if (oldestKey) pdfBlobCache.delete(oldestKey);
  }
  pdfBlobCache.set(cacheKey, blob);
}

export function getStoredToken() {
  return sessionStorage.getItem(TOKEN_KEY) || localStorage.getItem(TOKEN_KEY);
}

export function getStoredUser() {
  try {
    const raw = sessionStorage.getItem(USER_KEY) || localStorage.getItem(USER_KEY);
    return raw ? JSON.parse(raw) : null;
  } catch {
    return null;
  }
}

export function getRememberedEmail() {
  return localStorage.getItem(REMEMBER_EMAIL_KEY) || '';
}

function saveAuthSession(token, user, rememberMe = true) {
  clearApiCaches();
  sessionStorage.removeItem(TOKEN_KEY);
  sessionStorage.removeItem(USER_KEY);
  localStorage.removeItem(TOKEN_KEY);
  localStorage.removeItem(USER_KEY);

  const storage = rememberMe ? localStorage : sessionStorage;
  storage.setItem(TOKEN_KEY, token);
  storage.setItem(USER_KEY, JSON.stringify(user));

  if (rememberMe && user?.email) {
    localStorage.setItem(REMEMBER_EMAIL_KEY, user.email);
  } else if (!rememberMe) {
    localStorage.removeItem(REMEMBER_EMAIL_KEY);
  }
}

export function clearAuthSession() {
  clearApiCaches();
  sessionStorage.removeItem(TOKEN_KEY);
  sessionStorage.removeItem(USER_KEY);
  localStorage.removeItem(TOKEN_KEY);
  localStorage.removeItem(USER_KEY);
}

async function apiRequest(path, options = {}) {
  const token = getStoredToken();
  const headers = { ...(options.headers || {}) };

  if (token) {
    headers['Authorization'] = `Bearer ${token}`;
  }

  // Only set JSON content-type when body is not FormData
  if (options.body && !(options.body instanceof FormData) && !headers['Content-Type']) {
    headers['Content-Type'] = 'application/json';
  }

  const res = await fetch(path, {
    ...options,
    headers,
  });

  if (options.rawResponse) {
    if (!res.ok) {
      let msg = `Request failed (${res.status})`;
      try {
        const errJson = await res.json();
        msg = errJson.detail || msg;
      } catch {
        // ignore JSON parse failure on binary error
      }
      throw new Error(msg);
    }
    return res;
  }

  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    if (res.status === 401) {
      clearAuthSession();
    }
    throw new Error(data.detail || `Request failed with status ${res.status}`);
  }
  return data;
}

async function cachedGet(path, { ttlMs = DEFAULT_CACHE_TTL_MS, force = false } = {}) {
  const existing = responseCache.get(path);
  if (!force && existing && Date.now() - existing.ts < ttlMs) {
    return existing.data;
  }
  if (!force && inflightRequests.has(path)) {
    return inflightRequests.get(path);
  }
  const promise = apiRequest(path)
    .then((data) => {
      setCachedApiData(path, data);
      return data;
    })
    .finally(() => {
      inflightRequests.delete(path);
    });
  inflightRequests.set(path, promise);
  return promise;
}

// -----------------------------------------------------------------------------
// Auth API
// -----------------------------------------------------------------------------

export async function registerUser({ name, email, password, role, teacherUniqueId = '' }) {
  const payload = { name, email, password, role };
  if (role === 'teacher' && teacherUniqueId?.trim()) {
    payload.teacher_unique_id = teacherUniqueId.trim();
  }
  const data = await apiRequest('/api/auth/register', {
    method: 'POST',
    body: JSON.stringify(payload),
  });
  saveAuthSession(data.access_token, data.user);
  return data;
}

export async function loginUser({ email, password, rememberMe = true }) {
  const data = await apiRequest('/api/auth/login', {
    method: 'POST',
    body: JSON.stringify({ email, password, remember_me: rememberMe }),
  });
  saveAuthSession(data.access_token, data.user, rememberMe);
  return data;
}

export async function fetchCurrentUser() {
  return apiRequest('/api/auth/me');
}

export async function verifyTeacherId(teacherUniqueId) {
  return apiRequest('/api/auth/verify-teacher-id', {
    method: 'POST',
    body: JSON.stringify({ teacher_unique_id: teacherUniqueId }),
  });
}

export async function exchangeSupabaseSession({
  accessToken,
  role = null,
  name = null,
  teacherUniqueId = null,
  rememberMe = true,
}) {
  const payload = {
    access_token: accessToken,
    remember_me: rememberMe,
  };
  if (role) payload.role = role;
  if (name) payload.name = name;
  if (role === 'teacher' && teacherUniqueId) {
    payload.teacher_unique_id = teacherUniqueId;
  }

  const data = await apiRequest('/api/auth/supabase', {
    method: 'POST',
    body: JSON.stringify(payload),
  });
  if (!data.needs_onboarding && data.access_token && data.user) {
    saveAuthSession(data.access_token, data.user, rememberMe);
  }
  return data;
}

export async function listRegisteredStudents({ force = false } = {}) {
  return cachedGet('/api/auth/students', { ttlMs: 120_000, force });
}

// -----------------------------------------------------------------------------
// Teacher Exam Baskets & Reference Materials API
// -----------------------------------------------------------------------------

export async function listBaskets({ force = false } = {}) {
  return cachedGet('/api/baskets', { ttlMs: 120_000, force });
}

export async function createBasket({ name, subject, class_name }) {
  const data = await apiRequest('/api/baskets', {
    method: 'POST',
    body: JSON.stringify({ name, subject, class_name: class_name || null }),
  });
  invalidateCachePrefix(['/api/baskets']);
  return data;
}

export async function getBasket(basketId, { force = false } = {}) {
  return cachedGet(`/api/baskets/${basketId}`, { ttlMs: 120_000, force });
}

export async function deleteBasket(basketId) {
  const data = await apiRequest(`/api/baskets/${basketId}`, { method: 'DELETE' });
  invalidateCachePrefix(['/api/baskets']);
  return data;
}

export async function listReferences(basketId, { force = false } = {}) {
  return cachedGet(`/api/baskets/${basketId}/references`, { ttlMs: 120_000, force });
}

export async function uploadReference(basketId, docType, file) {
  const category =
    docType === 'question_paper'
      ? PDF_CATEGORIES.QUESTION_PAPERS
      : PDF_CATEGORIES.RUBRICS;

  let fileUrl = null;
  if (file) {
    try {
      const res = await uploadPdfToSupabase(file, category, { examId: basketId });
      fileUrl = res?.publicUrl || null;
    } catch (err) {
      console.warn('Supabase reference upload skipped:', err?.message || err);
    }
  }

  const formData = new FormData();
  formData.append('doc_type', docType);
  formData.append('file', file);
  if (fileUrl) formData.append('file_url', fileUrl);

  const data = await apiRequest(`/api/baskets/${basketId}/references`, {
    method: 'POST',
    body: formData,
  });
  invalidateCachePrefix([`/api/baskets/${basketId}`, '/api/baskets']);
  return data;
}

export async function fetchReferencePdfBlob(basketId, docId) {
  const res = await apiRequest(`/api/baskets/${basketId}/references/${docId}/pdf`, {
    rawResponse: true,
  });
  return res.blob();
}

export async function deleteReference(basketId, docId) {
  const data = await apiRequest(`/api/baskets/${basketId}/references/${docId}`, {
    method: 'DELETE',
  });
  invalidateCachePrefix([`/api/baskets/${basketId}`, '/api/baskets']);
  return data;
}

// -----------------------------------------------------------------------------
// Teacher Answer Sheets & AI Evaluation API
// -----------------------------------------------------------------------------

export async function listBasketSheets(basketId, { force = false } = {}) {
  return cachedGet(`/api/baskets/${basketId}/sheets`, { ttlMs: 120_000, force });
}

export function prefetchBasketWorkspace(basketId) {
  if (!basketId) return;
  Promise.all([
    getBasket(basketId).catch(() => null),
    listReferences(basketId).catch(() => null),
    listBasketSheets(basketId).catch(() => null),
  ]);
}

export async function uploadAnswerSheet(
  basketId,
  { file, studentId = null, studentEmail, studentName, rollNumber }
) {
  let pdfUrl = null;
  if (file) {
    try {
      const res = await uploadPdfToSupabase(file, PDF_CATEGORIES.ANSWER_SHEETS, {
        examId: basketId,
        studentId: studentId || 'unassigned',
      });
      pdfUrl = res?.publicUrl || null;
    } catch (storageErr) {
      console.warn('Supabase answer sheet upload skipped:', storageErr?.message || storageErr);
    }
  }

  const formData = new FormData();
  formData.append('file', file);
  if (studentId) formData.append('student_id', String(studentId));
  if (studentEmail) formData.append('student_email', studentEmail);
  if (studentName) formData.append('student_name', studentName);
  if (rollNumber) formData.append('roll_number', rollNumber);
  if (pdfUrl) formData.append('pdf_url', pdfUrl);

  const data = await apiRequest(`/api/baskets/${basketId}/sheets`, {
    method: 'POST',
    body: formData,
  });
  invalidateCachePrefix([`/api/baskets/${basketId}`, '/api/baskets']);
  return data;
}

export async function downloadAnswerSheetPdf({ pdfUrl, filename, fetchFallbackBlob }) {
  const triggerBlobDownload = (blob) => {
    const objectUrl = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = objectUrl;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(objectUrl);
  };

  if (pdfUrl) {
    try {
      const res = await fetch(pdfUrl);
      if (res.ok) {
        const blob = await res.blob();
        triggerBlobDownload(blob);
        return;
      }
    } catch {
      // Fallback to direct Supabase attachment download URL
    }
    const sep = pdfUrl.includes('?') ? '&' : '?';
    const a = document.createElement('a');
    a.href = `${pdfUrl}${sep}download=${encodeURIComponent(filename)}`;
    a.target = '_blank';
    a.rel = 'noopener noreferrer';
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    return;
  }

  if (fetchFallbackBlob) {
    const blob = await fetchFallbackBlob();
    triggerBlobDownload(blob);
  }
}

export async function getSheetDetail(sheetId, { force = false } = {}) {
  return cachedGet(`/api/sheets/${sheetId}`, { ttlMs: 120_000, force });
}

export function prefetchSheetDetail(sheetId) {
  if (!sheetId) return Promise.resolve(null);
  return getSheetDetail(sheetId).catch(() => null);
}

export async function fetchSheetPdfBlob(sheetId) {
  const cacheKey = `teacher_pdf_${sheetId}`;
  const cachedBlob = getCachedPdfBlob(cacheKey);
  if (cachedBlob) {
    return cachedBlob;
  }
  const inflightKey = `/api/sheets/${sheetId}/pdf`;
  let promise = inflightRequests.get(inflightKey);
  if (!promise) {
    promise = apiRequest(inflightKey, { rawResponse: true })
      .then((res) => res.blob())
      .then((blob) => {
        setCachedPdfBlob(cacheKey, blob);
        return blob;
      })
      .finally(() => {
        inflightRequests.delete(inflightKey);
      });
    inflightRequests.set(inflightKey, promise);
  }
  return promise;
}

export async function fetchSheetPdfBlobUrl(sheetId) {
  const blob = await fetchSheetPdfBlob(sheetId);
  return URL.createObjectURL(blob);
}

export async function digitizeSheetStream(sheetId, { onEvent, signal } = {}) {
  const res = await apiRequest(`/api/sheets/${sheetId}/digitize/stream`, {
    method: 'POST',
    rawResponse: true,
    signal,
  });

  let completedSheet = null;
  await readSseStream(res, (evt) => {
    if (onEvent) onEvent(evt);
    if (evt.event === 'digitization_failed' || evt.event === 'error') {
      throw new Error(evt.message || evt.error || 'Streaming digitization failed.');
    }
    if ((evt.event === 'done' || evt.event === 'digitization_completed') && evt.sheet) {
      completedSheet = evt.sheet;
    }
  });

  if (!completedSheet) {
    throw new Error('Digitization stream ended before returning final sheet.');
  }
  setCachedApiData(`/api/sheets/${sheetId}`, completedSheet);
  invalidateCachePrefix(['/api/baskets']);
  return completedSheet;
}

async function readSseStream(res, onEvent) {
  if (!res.body) {
    throw new Error('Streaming is not supported by this browser.');
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder('utf-8');
  let buffer = '';

  const processFrame = (frame) => {
    const lines = frame.split('\n');
    for (const line of lines) {
      if (!line.startsWith('data:')) continue;
      const jsonStr = line.slice(5).trim();
      if (!jsonStr) continue;
      const evt = JSON.parse(jsonStr);
      if (onEvent) onEvent(evt);
    }
  };

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true }).replace(/\r\n/g, '\n');

    let boundary = buffer.indexOf('\n\n');
    while (boundary !== -1) {
      const frame = buffer.slice(0, boundary);
      buffer = buffer.slice(boundary + 2);
      if (frame.trim()) processFrame(frame);
      boundary = buffer.indexOf('\n\n');
    }
  }

  buffer += decoder.decode().replace(/\r\n/g, '\n');
  if (buffer.trim()) {
    processFrame(buffer);
  }
}

export async function evaluateSheetStream(
  sheetId,
  { defaultMaxMarks = 10.0, onEvent, signal } = {}
) {
  const res = await apiRequest(
    `/api/sheets/${sheetId}/evaluate/stream?default_max_marks=${defaultMaxMarks}`,
    {
      method: 'POST',
      rawResponse: true,
      signal,
    }
  );

  let completedSheet = null;
  await readSseStream(res, (evt) => {
    if (onEvent) onEvent(evt);
    if (evt.event === 'evaluation_failed' || evt.event === 'error') {
      throw new Error(evt.message || evt.error || 'Streaming evaluation failed.');
    }
    if ((evt.event === 'evaluation_completed' || evt.event === 'completed') && evt.sheet) {
      completedSheet = evt.sheet;
    }
  });

  if (!completedSheet) {
    throw new Error('Evaluation stream ended before returning final results.');
  }
  setCachedApiData(`/api/sheets/${sheetId}`, completedSheet);
  invalidateCachePrefix(['/api/baskets', '/api/student/']);
  return completedSheet;
}

export async function deleteSheet(sheetId) {
  const data = await apiRequest(`/api/sheets/${sheetId}`, { method: 'DELETE' });
  pdfBlobCache.delete(`teacher_pdf_${sheetId}`);
  invalidateCachePrefix([`/api/sheets/${sheetId}`, '/api/baskets', '/api/student/']);
  return data;
}

export async function publishSheet(sheetId) {
  const data = await apiRequest(`/api/sheets/${sheetId}/publish`, { method: 'POST' });
  invalidateCachePrefix([`/api/sheets/${sheetId}`, '/api/baskets', '/api/student/']);
  return data;
}

export async function unpublishSheet(sheetId) {
  const data = await apiRequest(`/api/sheets/${sheetId}/unpublish`, { method: 'POST' });
  invalidateCachePrefix([`/api/sheets/${sheetId}`, '/api/baskets', '/api/student/']);
  return data;
}

export async function assignStudentToSheet(sheetId, { studentId, studentEmail }) {
  const data = await apiRequest(`/api/sheets/${sheetId}/assign-student`, {
    method: 'PATCH',
    body: JSON.stringify({
      student_id: studentId ?? null,
      student_email: studentEmail || null,
    }),
  });
  invalidateCachePrefix([`/api/sheets/${sheetId}`, '/api/baskets', '/api/student/']);
  return data;
}

export async function overrideEvaluation(evaluationId, { overriddenMarks, reason, teacherFeedback }) {
  const data = await apiRequest(`/api/evaluations/${evaluationId}/override`, {
    method: 'POST',
    body: JSON.stringify({
      overridden_marks: overriddenMarks,
      reason: reason || null,
      teacher_feedback: teacherFeedback || null,
    }),
  });
  invalidateCachePrefix(['/api/sheets/', '/api/baskets', '/api/student/']);
  return data;
}

// -----------------------------------------------------------------------------
// Student Portal & Exam-Specific RAG AI Tutor API
// -----------------------------------------------------------------------------

export async function getStudentDashboard({ force = false } = {}) {
  return cachedGet('/api/student/dashboard', { ttlMs: 120_000, force });
}

export async function getStudentExamDetail(sheetId, { force = false } = {}) {
  return cachedGet(`/api/student/exams/${sheetId}`, { ttlMs: 120_000, force });
}

export async function fetchStudentExamPdfBlob(sheetId, { download = false } = {}) {
  if (!download) {
    const cacheKey = `student_pdf_${sheetId}`;
    const cachedBlob = getCachedPdfBlob(cacheKey);
    if (cachedBlob) {
      return cachedBlob;
    }
    const inflightKey = `/api/student/exams/${sheetId}/pdf`;
    let promise = inflightRequests.get(inflightKey);
    if (!promise) {
      promise = apiRequest(inflightKey, { rawResponse: true })
        .then((res) => res.blob())
        .then((blob) => {
          setCachedPdfBlob(cacheKey, blob);
          return blob;
        })
        .finally(() => {
          inflightRequests.delete(inflightKey);
        });
      inflightRequests.set(inflightKey, promise);
    }
    return promise;
  }
  const res = await apiRequest(`/api/student/exams/${sheetId}/pdf?download=true`, { rawResponse: true });
  return res.blob();
}

export async function getTutorChatHistory(sheetId, { force = false } = {}) {
  return cachedGet(`/api/student/exams/${sheetId}/chat`, { ttlMs: 20_000, force });
}

export async function sendTutorChatMessageStream(
  sheetId,
  { message, questionLabel = null, onEvent, signal } = {}
) {
  const res = await apiRequest(`/api/student/exams/${sheetId}/chat/stream`, {
    method: 'POST',
    body: JSON.stringify({
      message,
      question_label: questionLabel || null,
    }),
    rawResponse: true,
    signal,
  });

  let finalReply = null;
  await readSseStream(res, (evt) => {
    if (onEvent) onEvent(evt);
    if (evt.event === 'error') {
      throw new Error(evt.message || evt.error || 'ExamBuddy stream failed.');
    }
    if (evt.event === 'done' && evt.reply) {
      finalReply = evt.reply;
    }
  });

  if (!finalReply) {
    throw new Error('ExamBuddy stream ended before completing the response.');
  }
  invalidateCachePrefix([`/api/student/exams/${sheetId}/chat`]);
  return finalReply;
}

export async function resetTutorChatHistory(sheetId) {
  const data = await apiRequest(`/api/student/exams/${sheetId}/chat`, {
    method: 'DELETE',
  });
  invalidateCachePrefix([`/api/student/exams/${sheetId}/chat`]);
  return data;
}

// -----------------------------------------------------------------------------
// Exam-Level Bulk Release & Answer Sheet Similarity / Comparison API
// -----------------------------------------------------------------------------

export async function bulkReleaseBasket(basketId) {
  const data = await apiRequest(`/api/baskets/${basketId}/release`, { method: 'POST' });
  invalidateCachePrefix([`/api/baskets/${basketId}`, '/api/baskets', '/api/sheets']);
  return data;
}

export async function bulkUnpublishBasket(basketId) {
  const data = await apiRequest(`/api/baskets/${basketId}/unpublish`, { method: 'POST' });
  invalidateCachePrefix([`/api/baskets/${basketId}`, '/api/baskets', '/api/sheets']);
  return data;
}

export async function runBasketSimilarity(basketId, { forceRecompute = false } = {}) {
  const data = await apiRequest(`/api/baskets/${basketId}/similarity/run`, {
    method: 'POST',
    body: JSON.stringify({ force_recompute: forceRecompute }),
  });
  invalidateCachePrefix([`/api/baskets/${basketId}/similarity`]);
  return data;
}

export async function getBasketSimilarity(basketId, { force = false } = {}) {
  return cachedGet(`/api/baskets/${basketId}/similarity`, { ttlMs: 60_000, force });
}

export async function getSimilarityComparison(comparisonId, { force = false } = {}) {
  return cachedGet(`/api/similarity/comparisons/${comparisonId}`, { ttlMs: 120_000, force });
}

export async function getSimilarityPapers(comparisonId, { force = false } = {}) {
  return cachedGet(`/api/similarity/comparisons/${comparisonId}/papers`, { ttlMs: 120_000, force });
}

export async function fetchSheetPageImageUrl(sheetId, pageNumber, dpi = 180) {
  const cacheKey = `sheet_page_${sheetId}_p${pageNumber}_d${dpi}`;
  const cachedBlob = getCachedPdfBlob(cacheKey);
  if (cachedBlob) {
    return URL.createObjectURL(cachedBlob);
  }
  const path = `/api/sheets/${sheetId}/pages/${pageNumber}?dpi=${dpi}`;
  const res = await apiRequest(path, { rawResponse: true });
  const blob = await res.blob();
  setCachedPdfBlob(cacheKey, blob);
  return URL.createObjectURL(blob);
}

export async function updateSimilarityReview(comparisonId, { reviewStatus, reviewNotes = '' }) {
  const data = await apiRequest(`/api/similarity/comparisons/${comparisonId}/review`, {
    method: 'PATCH',
    body: JSON.stringify({
      review_status: reviewStatus,
      review_notes: reviewNotes || null,
    }),
  });
  invalidateCachePrefix([`/api/similarity/comparisons/${comparisonId}`, '/api/baskets']);
  return data;
}

export async function runAISimilarityInvestigation(
  comparisonId,
  { includeVisualVerification = false, forceReanalyze = false } = {}
) {
  const data = await apiRequest(`/api/similarity/comparisons/${comparisonId}/investigate`, {
    method: 'POST',
    body: JSON.stringify({
      include_visual_verification: includeVisualVerification,
      force_reanalyze: forceReanalyze,
    }),
  });
  invalidateCachePrefix([`/api/similarity/comparisons/${comparisonId}`, '/api/baskets']);
  return data;
}
