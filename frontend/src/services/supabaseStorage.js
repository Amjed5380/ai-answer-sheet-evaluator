import { isSupabaseConfigured, supabase } from './supabaseClient';

const SUPABASE_PDF_BUCKET = 'answer-sheets';

export const PDF_CATEGORIES = {
  ANSWER_SHEETS: 'answer-sheets',
  QUESTION_PAPERS: 'question-papers',
  RUBRICS: 'rubrics',
  QUICK_EXTRACTOR: 'quick-extractor',
};

const ALLOWED_CATEGORIES = new Set(Object.values(PDF_CATEGORIES));

function sanitizePdfFileName(fileName) {
  const base = (fileName || 'document.pdf').split(/[\\/]/).pop() || 'document.pdf';
  return base.replace(/[^a-zA-Z0-9._-]/g, '_') || 'document.pdf';
}

export function isLegacyLocalPdfUrl(url) {
  if (!url || typeof url !== 'string') return false;
  const trimmed = url.trim().toLowerCase();
  if (!trimmed) return false;
  return (
    trimmed.startsWith('blob:') ||
    trimmed.includes('localhost') ||
    trimmed.includes('127.0.0.1') ||
    trimmed.startsWith('/') ||
    trimmed.startsWith('baskets/')
  );
}

export function isValidRemotePdfUrl(url) {
  if (!url || typeof url !== 'string') return false;
  const trimmed = url.trim();
  if (!trimmed || isLegacyLocalPdfUrl(trimmed)) return false;
  return trimmed.startsWith('https://') || trimmed.startsWith('http://');
}

export function getPdfFallbackMessage(url) {
  if (isLegacyLocalPdfUrl(url)) {
    return 'Original PDF unavailable: this older record points to a local or localhost path. Re-upload the PDF to store it in cloud storage.';
  }
  return 'Original PDF unavailable: this older record does not have a cloud PDF URL yet.';
}

function buildSupabasePdfPath(category, sanitizedName, { examId = null, studentId = null, userId = null } = {}) {
  const tsName = `${Date.now()}_${sanitizedName}`;
  const examSeg =
    examId !== null && examId !== undefined && String(examId).trim() !== ''
      ? String(examId).trim()
      : 'general';

  if (category === PDF_CATEGORIES.ANSWER_SHEETS) {
    const studentSeg =
      studentId !== null && studentId !== undefined && String(studentId).trim() !== ''
        ? String(studentId).trim()
        : 'unassigned';
    return `answer-sheets/${examSeg}/${studentSeg}/${tsName}`;
  }
  if (category === PDF_CATEGORIES.QUESTION_PAPERS || category === PDF_CATEGORIES.RUBRICS) {
    return `${category}/${examSeg}/${tsName}`;
  }
  const userSeg =
    userId !== null && userId !== undefined && String(userId).trim() !== ''
      ? String(userId).trim()
      : 'guest';
  return `quick-extractor/${userSeg}/${tsName}`;
}

/**
 * Shared Supabase PDF Storage Utility.
 * Reuses the existing `answer-sheets` bucket with folder prefixes:
 *   - answer-sheets/{exam_id}/{student_id}/{ts}_{filename}.pdf
 *   - question-papers/{exam_id}/{ts}_{filename}.pdf
 *   - rubrics/{exam_id}/{ts}_{filename}.pdf
 *   - quick-extractor/{user_id}/{ts}_{filename}.pdf
 * Returns `{ path, publicUrl, error }`.
 */
export async function uploadPdfToSupabase(file, category, context = null) {
  if (!ALLOWED_CATEGORIES.has(category)) {
    throw new Error(
      `Invalid PDF category '${category}'. Expected one of: ${Array.from(ALLOWED_CATEGORIES).join(', ')}.`
    );
  }
  if (!file) {
    throw new Error('A PDF file or buffer is required for upload.');
  }
  if (!isSupabaseConfigured || !supabase) {
    return {
      path: null,
      publicUrl: null,
      error: 'Supabase client is not configured in .env.',
    };
  }

  const opts =
    context && typeof context === 'object' && !(context instanceof String)
      ? context
      : { examId: context };

  const sanitizedName = sanitizePdfFileName(file.name || 'document.pdf');
  const storagePath = buildSupabasePdfPath(category, sanitizedName, opts);
  const isPdf = sanitizedName.toLowerCase().endsWith('.pdf') || file.type === 'application/pdf';

  const { error: uploadError } = await supabase.storage
    .from(SUPABASE_PDF_BUCKET)
    .upload(storagePath, file, {
      contentType: isPdf ? 'application/pdf' : (file.type || 'application/octet-stream'),
      upsert: false,
    });

  if (uploadError) {
    console.warn(`Supabase Storage (${SUPABASE_PDF_BUCKET}) upload failed:`, uploadError.message);
    return {
      path: null,
      publicUrl: null,
      error: uploadError.message,
    };
  }

  const { data: pubData } = supabase.storage
    .from(SUPABASE_PDF_BUCKET)
    .getPublicUrl(storagePath);

  const publicUrl = pubData?.publicUrl || null;
  if (!isValidRemotePdfUrl(publicUrl)) {
    return {
      path: storagePath,
      publicUrl: null,
      error: 'Supabase did not return a valid public HTTPS URL.',
    };
  }

  return { path: storagePath, publicUrl, error: null };
}
