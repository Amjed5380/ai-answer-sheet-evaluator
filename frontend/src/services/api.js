/**
 * Centralized authenticated API client for AI Answer Sheet Evaluator.
 * Automatically attaches JWT Bearer tokens from localStorage.
 */

const TOKEN_KEY = 'ai_evaluator_token';
const USER_KEY = 'ai_evaluator_user';

export function getStoredToken() {
  return localStorage.getItem(TOKEN_KEY);
}

export function getStoredUser() {
  try {
    const raw = localStorage.getItem(USER_KEY);
    return raw ? JSON.parse(raw) : null;
  } catch {
    return null;
  }
}

export function saveAuthSession(token, user) {
  localStorage.setItem(TOKEN_KEY, token);
  localStorage.setItem(USER_KEY, JSON.stringify(user));
}

export function clearAuthSession() {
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

export async function loginUser({ email, password }) {
  const data = await apiRequest('/api/auth/login', {
    method: 'POST',
    body: JSON.stringify({ email, password }),
  });
  saveAuthSession(data.access_token, data.user);
  return data;
}

export async function fetchCurrentUser() {
  return apiRequest('/api/auth/me');
}

export async function listRegisteredStudents() {
  return apiRequest('/api/auth/students');
}

export async function listTeacherAccessCodes() {
  return apiRequest('/api/auth/teacher-ids');
}

export async function createTeacherAccessCode({ code = '', label = '' } = {}) {
  return apiRequest('/api/auth/teacher-ids', {
    method: 'POST',
    body: JSON.stringify({
      code: code?.trim() || null,
      label: label?.trim() || null,
    }),
  });
}

export async function deleteTeacherAccessCode(codeId) {
  return apiRequest(`/api/auth/teacher-ids/${codeId}`, {
    method: 'DELETE',
  });
}

// -----------------------------------------------------------------------------
// Teacher Exam Baskets & Reference Materials API
// -----------------------------------------------------------------------------

export async function listBaskets() {
  return apiRequest('/api/baskets');
}

export async function createBasket({ name, subject, class_name }) {
  return apiRequest('/api/baskets', {
    method: 'POST',
    body: JSON.stringify({ name, subject, class_name: class_name || null }),
  });
}

export async function getBasket(basketId) {
  return apiRequest(`/api/baskets/${basketId}`);
}

export async function deleteBasket(basketId) {
  return apiRequest(`/api/baskets/${basketId}`, { method: 'DELETE' });
}

export async function listReferences(basketId) {
  return apiRequest(`/api/baskets/${basketId}/references`);
}

export async function uploadReference(basketId, docType, file) {
  const formData = new FormData();
  formData.append('doc_type', docType);
  formData.append('file', file);
  return apiRequest(`/api/baskets/${basketId}/references`, {
    method: 'POST',
    body: formData,
  });
}

export async function deleteReference(basketId, docId) {
  return apiRequest(`/api/baskets/${basketId}/references/${docId}`, {
    method: 'DELETE',
  });
}

// -----------------------------------------------------------------------------
// Teacher Answer Sheets & AI Evaluation API
// -----------------------------------------------------------------------------

export async function listBasketSheets(basketId) {
  return apiRequest(`/api/baskets/${basketId}/sheets`);
}

export async function uploadAnswerSheet(basketId, { file, studentEmail, studentName, rollNumber }) {
  const formData = new FormData();
  formData.append('file', file);
  if (studentEmail) formData.append('student_email', studentEmail);
  if (studentName) formData.append('student_name', studentName);
  if (rollNumber) formData.append('roll_number', rollNumber);

  return apiRequest(`/api/baskets/${basketId}/sheets`, {
    method: 'POST',
    body: formData,
  });
}

export async function getSheetDetail(sheetId) {
  return apiRequest(`/api/sheets/${sheetId}`);
}

export async function fetchSheetPdfBlobUrl(sheetId) {
  const res = await apiRequest(`/api/sheets/${sheetId}/pdf`, { rawResponse: true });
  const blob = await res.blob();
  return URL.createObjectURL(blob);
}

export async function digitizeSheet(sheetId) {
  return apiRequest(`/api/sheets/${sheetId}/digitize`, { method: 'POST' });
}

export async function evaluateSheet(sheetId, defaultMaxMarks = 10.0) {
  return apiRequest(`/api/sheets/${sheetId}/evaluate?default_max_marks=${defaultMaxMarks}`, {
    method: 'POST',
  });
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
  return completedSheet;
}

export async function deleteSheet(sheetId) {
  return apiRequest(`/api/sheets/${sheetId}`, { method: 'DELETE' });
}

export async function publishSheet(sheetId) {
  return apiRequest(`/api/sheets/${sheetId}/publish`, { method: 'POST' });
}

export async function unpublishSheet(sheetId) {
  return apiRequest(`/api/sheets/${sheetId}/unpublish`, { method: 'POST' });
}

export async function assignStudentToSheet(sheetId, { studentId, studentEmail }) {
  return apiRequest(`/api/sheets/${sheetId}/assign-student`, {
    method: 'PATCH',
    body: JSON.stringify({
      student_id: studentId ?? null,
      student_email: studentEmail || null,
    }),
  });
}

export async function overrideEvaluation(evaluationId, { overriddenMarks, reason, teacherFeedback }) {
  return apiRequest(`/api/evaluations/${evaluationId}/override`, {
    method: 'POST',
    body: JSON.stringify({
      overridden_marks: overriddenMarks,
      reason: reason || null,
      teacher_feedback: teacherFeedback || null,
    }),
  });
}

// -----------------------------------------------------------------------------
// Student Portal & Exam-Specific RAG AI Tutor API
// -----------------------------------------------------------------------------

export async function getStudentDashboard() {
  return apiRequest('/api/student/dashboard');
}

export async function listStudentExams() {
  return apiRequest('/api/student/exams');
}

export async function getStudentExamDetail(sheetId) {
  return apiRequest(`/api/student/exams/${sheetId}`);
}

export async function getStudentExamQuestions(sheetId) {
  return apiRequest(`/api/student/exams/${sheetId}/questions`);
}

export async function fetchStudentExamPdfBlob(sheetId, { download = false } = {}) {
  const qs = download ? '?download=true' : '';
  const res = await apiRequest(`/api/student/exams/${sheetId}/pdf${qs}`, { rawResponse: true });
  return res.blob();
}

export async function getTutorChatHistory(sheetId) {
  return apiRequest(`/api/student/exams/${sheetId}/chat`);
}

export async function sendTutorChatMessage(sheetId, { message, questionLabel = null }) {
  return apiRequest(`/api/student/exams/${sheetId}/chat`, {
    method: 'POST',
    body: JSON.stringify({
      message,
      question_label: questionLabel || null,
    }),
  });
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
  return finalReply;
}

export async function resetTutorChatHistory(sheetId) {
  return apiRequest(`/api/student/exams/${sheetId}/chat`, {
    method: 'DELETE',
  });
}
