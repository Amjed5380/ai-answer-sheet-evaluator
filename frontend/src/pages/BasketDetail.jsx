import React, { useEffect, useState } from 'react';
import {
  AlertCircle,
  BookOpen,
  CheckCircle2,
  Columns2,
  Eye,
  FileText,
  FileUp,
  Layers,
  Loader2,
  Lock,
  Play,
  Send,
  Sparkles,
  Trash2,
  Upload,
} from 'lucide-react';
import {
  assignStudentToSheet,
  bulkReleaseBasket,
  bulkUnpublishBasket,
  deleteReference,
  deleteSheet,
  downloadAnswerSheetPdf,
  fetchReferencePdfBlob,
  getBasket,
  getCachedApiData,
  listBasketSheets,
  listReferences,
  listRegisteredStudents,
  prefetchSheetDetail,
  publishSheet,
  unpublishSheet,
  uploadAnswerSheet,
  uploadReference,
} from '../services/api';
import { isValidRemotePdfUrl } from '../services/supabaseStorage';
import { useEvaluationStore } from '../services/evaluationStore';

const DOC_TYPE_LABELS = {
  question_paper: 'Question Paper (Mandatory)',
  marking_scheme_answer_key: 'Marking Scheme & Official Answer Key (Mandatory)',
  additional_notes: 'Additional Notes (Optional)',
  // Legacy compatibility labels
  marking_scheme: 'Marking Scheme / Rubric (Legacy)',
  answer_key: 'Official Answer Key (Legacy)',
  lecture_notes: 'Lecture Notes (Legacy)',
};

const RELEASE_BADGE_STYLES = {
  draft: 'bg-slate-100 text-slate-700 border border-slate-200',
  ready_to_release: 'bg-amber-50 text-amber-800 border border-amber-200',
  released: 'bg-emerald-50 text-emerald-800 border border-emerald-200',
};

const RELEASE_BADGE_LABELS = {
  draft: 'Draft',
  ready_to_release: 'Ready to Release',
  released: 'Released',
};

const STATUS_STYLES = {
  uploaded: 'bg-slate-100 text-slate-700',
  extracted: 'bg-amber-50 text-amber-800 border border-amber-200',
  evaluating: 'bg-indigo-50 text-indigo-700 border border-indigo-200',
  evaluated: 'bg-emerald-50 text-emerald-800 border border-emerald-200',
  reviewed: 'bg-blue-50 text-blue-800 border border-blue-200',
};

export default function BasketDetail({ basketId, onBack, onOpenSheet, onOpenSimilarity }) {
  const cachedBasket = getCachedApiData(`/api/baskets/${basketId}`);
  const cachedRefs = getCachedApiData(`/api/baskets/${basketId}/references`);
  const cachedSheets = getCachedApiData(`/api/baskets/${basketId}/sheets`);
  const cachedStudents = getCachedApiData('/api/auth/students');

  const [basket, setBasket] = useState(cachedBasket);
  const [references, setReferences] = useState(cachedRefs || []);
  const [sheets, setSheets] = useState(cachedSheets || []);
  const [students, setStudents] = useState(cachedStudents || []);
  const [activeTab, setActiveTab] = useState('sheets'); // 'sheets' | 'references'

  const [loading, setLoading] = useState(!(cachedBasket && cachedRefs && cachedSheets));
  const [error, setError] = useState('');
  const [banner, setBanner] = useState('');

  // Reference upload form
  const [refType, setRefType] = useState('question_paper');
  const [refFile, setRefFile] = useState(null);
  const [uploadingRef, setUploadingRef] = useState(false);

  // Sheet upload form
  const [sheetFile, setSheetFile] = useState(null);
  const [selectedStudentEmail, setSelectedStudentEmail] = useState('');
  const [studentName, setStudentName] = useState('');
  const [rollNumber, setRollNumber] = useState('');
  const [uploadingSheet, setUploadingSheet] = useState(false);

  // Per-sheet action spinner (digitize) + exam bulk release spinner
  const [busySheetId, setBusySheetId] = useState(null);
  const [busyAction, setBusyAction] = useState('');
  const [releasingExam, setReleasingExam] = useState(false);
  const [retryEvalSheetId, setRetryEvalSheetId] = useState(null);
  const { jobs, startEvaluation, startDigitization } = useEvaluationStore();

  const loadAll = async ({ force = false } = {}) => {
    const hasWarmCache = Boolean(
      getCachedApiData(`/api/baskets/${basketId}`) &&
        getCachedApiData(`/api/baskets/${basketId}/references`) &&
        getCachedApiData(`/api/baskets/${basketId}/sheets`)
    );
    if (!hasWarmCache) setLoading(true);
    setError('');
    try {
      const [bData, rData, sData, studData] = await Promise.all([
        getBasket(basketId, { force }),
        listReferences(basketId, { force }),
        listBasketSheets(basketId, { force }),
        listRegisteredStudents({ force }).catch(() => []),
      ]);
      setBasket(bData);
      setReferences(rData);
      setSheets(sData);
      setStudents(studData);
      if (sData?.length > 0) {
        prefetchSheetDetail(sData[0].id);
      }
    } catch (err) {
      if (!hasWarmCache) setError(err.message || 'Failed to load exam workspace.');
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadAll();
  }, [basketId]);

  // Sync any sheet updated by an ongoing evaluation job
  useEffect(() => {
    setSheets((prev) =>
      prev.map((s) => {
        const job = jobs[s.id];
        if (job?.status === 'completed' && job.updatedSheet) {
          return job.updatedSheet;
        }
        return s;
      })
    );
  }, [jobs]);

  const handleUploadReference = async (e) => {
    e.preventDefault();
    if (!refFile) return;
    setUploadingRef(true);
    setError('');
    setBanner('');
    try {
      const created = await uploadReference(basketId, refType, refFile);
      setReferences((prev) => [created, ...prev]);
      setRefFile(null);
      e.target.reset();
      const freshBasket = await getBasket(basketId, { force: true }).catch(() => null);
      if (freshBasket) setBasket(freshBasket);
      if (refType === 'question_paper' && !freshBasket?.has_marking_scheme_answer_key) {
        setRefType('marking_scheme_answer_key');
      }
      setBanner(
        `Uploaded "${created.file_name}" and indexed ${created.chunks_indexed} chunk(s).`
      );
    } catch (err) {
      setError(err.message || 'Failed to upload reference material.');
    } finally {
      setUploadingRef(false);
    }
  };

  const handleDeleteReference = async (docId) => {
    try {
      await deleteReference(basketId, docId);
      setReferences((prev) => prev.filter((r) => r.id !== docId));
      const freshBasket = await getBasket(basketId, { force: true }).catch(() => null);
      if (freshBasket) setBasket(freshBasket);
    } catch (err) {
      setError(err.message || 'Failed to delete reference.');
    }
  };

  const handleUploadSheet = async (e) => {
    e.preventDefault();
    if (!sheetFile) return;
    setUploadingSheet(true);
    setError('');
    setBanner('');
    try {
      const matchedStudent = students.find((s) => s.email === selectedStudentEmail);
      const created = await uploadAnswerSheet(basketId, {
        file: sheetFile,
        studentId: matchedStudent?.id || null,
        studentEmail: selectedStudentEmail,
        studentName,
        rollNumber,
      });
      setSheets((prev) => [created, ...prev]);
      setSheetFile(null);
      setSelectedStudentEmail('');
      setStudentName('');
      setRollNumber('');
      e.target.reset();
      setBanner(`Uploaded answer sheet #${created.id} (saved to database). Click "Evaluate" to digitize & grade.`);
    } catch (err) {
      setError(err.message || 'Failed to upload answer sheet.');
    } finally {
      setUploadingSheet(false);
    }
  };

  const handleDigitize = async (sheetId) => {
    if (jobs[sheetId]?.isDigitizing || jobs[sheetId]?.isEvaluating) return;
    setBusySheetId(sheetId);
    setBusyAction('digitizing');
    setError('');
    setBanner(`Sheet #${sheetId}: Live digitization started. Open the sheet to watch extracted text stream in real time.`);
    try {
      const updated = await startDigitization(sheetId);
      if (updated) {
        setSheets((prev) => prev.map((s) => (s.id === sheetId ? updated : s)));
        setBanner(`Sheet #${sheetId} digitized successfully with Gemini.`);
      }
    } catch (err) {
      setBanner('');
      setError(err.message || 'Digitization failed.');
    } finally {
      setBusySheetId(null);
      setBusyAction('');
    }
  };

  const handleEvaluate = async (sheetId) => {
    if (jobs[sheetId]?.isEvaluating) return;
    setError('');
    setRetryEvalSheetId(null);
    setBanner(`Sheet #${sheetId}: Evaluation started. You can open the sheet to inspect content while grading runs.`);

    try {
      const updated = await startEvaluation(sheetId);
      if (updated) {
        setSheets((prev) => prev.map((s) => (s.id === sheetId ? updated : s)));
        const freshBasket = await getBasket(basketId, { force: true }).catch(() => null);
        if (freshBasket) setBasket(freshBasket);
        const maxDisplay = updated.official_total_marks || updated.total_max_marks;
        setBanner(
          `Evaluation complete for Sheet #${sheetId}! Score: ${updated.total_awarded_marks} / ${maxDisplay}.`
        );
      }
    } catch (err) {
      setBanner('');
      setRetryEvalSheetId(sheetId);
      setError(err.message || 'Evaluation failed. Please retry.');
    }
  };

  const handleDeleteSheet = async (sheetId) => {
    if (!window.confirm(`Delete answer sheet #${sheetId}?`)) return;
    try {
      await deleteSheet(sheetId);
      setSheets((prev) => prev.filter((s) => s.id !== sheetId));
    } catch (err) {
      setError(err.message || 'Failed to delete answer sheet.');
    }
  };

  const handleTogglePublish = async (sheet) => {
    setBusySheetId(sheet.id);
    setBusyAction('publishing');
    setError('');
    setBanner('');
    try {
      const updated = sheet.is_published
        ? await unpublishSheet(sheet.id)
        : await publishSheet(sheet.id);
      setSheets((prev) => prev.map((s) => (s.id === sheet.id ? updated : s)));
      setBanner(
        updated.is_published
          ? `Results for Sheet #${sheet.id} released to student.`
          : `Results for Sheet #${sheet.id} unpublished.`
      );
    } catch (err) {
      setError(err.message || 'Failed to update result visibility.');
    } finally {
      setBusySheetId(null);
      setBusyAction('');
    }
  };

  const handleAssignStudent = async (sheetId, studentEmail) => {
    if (!studentEmail) return;
    setError('');
    setBanner('');
    try {
      const updated = await assignStudentToSheet(sheetId, { studentEmail });
      setSheets((prev) => prev.map((s) => (s.id === sheetId ? updated : s)));
      const freshBasket = await getBasket(basketId, { force: true }).catch(() => null);
      if (freshBasket) setBasket(freshBasket);
      setBanner(`Linked Sheet #${sheetId} to student account (${studentEmail}).`);
    } catch (err) {
      setError(err.message || 'Failed to assign student.');
    }
  };

  const handleBulkRelease = async () => {
    const readyCount = basket?.ready_to_release_count ?? 0;
    const incompleteCount = basket?.incomplete_sheet_count ?? 0;
    const unlinkedCount = basket?.unlinked_sheet_count ?? 0;
    const confirmMsg =
      `Release evaluated results to ${readyCount} linked student(s) together?\n` +
      (incompleteCount > 0 ? `- ${incompleteCount} incomplete/unevaluated sheet(s) will be skipped.\n` : '') +
      (unlinkedCount > 0 ? `- ${unlinkedCount} evaluated sheet(s) without a linked student account will be skipped.` : '');
    if (!window.confirm(confirmMsg)) return;

    setReleasingExam(true);
    setError('');
    setBanner('');
    try {
      const res = await bulkReleaseBasket(basketId);
      await loadAll({ force: true });
      setBanner(res.message || `Released ${res.released_count} student result(s).`);
    } catch (err) {
      setError(err.message || 'Failed to bulk-release exam results.');
    } finally {
      setReleasingExam(false);
    }
  };

  const handleBulkUnpublish = async () => {
    if (!window.confirm('Withdraw student result visibility across all released papers in this exam?')) return;
    setReleasingExam(true);
    setError('');
    setBanner('');
    try {
      const res = await bulkUnpublishBasket(basketId);
      await loadAll({ force: true });
      setBanner(res.message || 'Exam results withdrawn from student portal.');
    } catch (err) {
      setError(err.message || 'Failed to withdraw exam results.');
    } finally {
      setReleasingExam(false);
    }
  };

  const hasQuestionPaper = Boolean(basket?.has_question_paper);
  const hasMarkingScheme = Boolean(basket?.has_marking_scheme_answer_key);
  const hasAdditionalNotes = Boolean(
    basket?.has_additional_notes ||
      references.some((r) => r.doc_type === 'additional_notes' || r.doc_type === 'lecture_notes')
  );
  const readyForDigitization = hasQuestionPaper && hasMarkingScheme;
  const readyForEvaluation = hasQuestionPaper && hasMarkingScheme;
  const evaluatedSheetCount = sheets.filter((s) => s.status === 'evaluated' || s.status === 'reviewed').length;
  const readyReleaseCount =
    basket?.ready_to_release_count ??
    sheets.filter(
      (s) => (s.status === 'evaluated' || s.status === 'reviewed') && s.student_id && !s.is_published
    ).length;
  const releasedSheetCount = basket?.published_sheet_count ?? sheets.filter((s) => s.is_published).length;
  const releaseStatus =
    basket?.release_status ??
    (releasedSheetCount > 0 ? 'released' : readyReleaseCount > 0 ? 'ready_to_release' : 'draft');

  if (loading) {
    return (
      <div className="w-full px-4 py-16 text-center text-slate-500 sm:px-6 lg:px-8">
        <Loader2 className="mx-auto h-6 w-6 animate-spin text-[#800020]" />
        <p className="mt-2 text-sm">Loading exam details...</p>
      </div>
    );
  }

  return (
    <div className="w-full px-4 py-6 sm:px-6 lg:px-8">
      {basket && (
        <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-xs">
          <div className="flex flex-wrap items-center justify-between gap-4">
            <div>
              <div className="flex items-center gap-2">
                <span className="rounded-full bg-[#fbf0f2] px-2.5 py-0.5 text-xs font-semibold text-[#800020]">
                  {basket.subject}
                </span>
                {basket.class_name && (
                  <span className="rounded-full bg-slate-100 px-2.5 py-0.5 text-xs font-medium text-slate-600">
                    {basket.class_name}
                  </span>
                )}
              </div>
              <h2 className="mt-2 text-2xl font-bold text-slate-900">{basket.name}</h2>
            </div>

            <div className="flex items-center gap-2 rounded-xl bg-slate-100 p-1">
              <button
                type="button"
                onClick={() => setActiveTab('sheets')}
                className={`inline-flex items-center gap-2 rounded-lg px-4 py-2 text-sm font-semibold transition ${
                  activeTab === 'sheets'
                    ? 'bg-white text-[#800020] shadow-xs'
                    : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                <FileText className="h-4 w-4" />
                Answer Sheets ({sheets.length})
              </button>
              <button
                type="button"
                onClick={() => setActiveTab('references')}
                className={`inline-flex items-center gap-2 rounded-lg px-4 py-2 text-sm font-semibold transition ${
                  activeTab === 'references'
                    ? 'bg-white text-[#800020] shadow-xs'
                    : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                <BookOpen className="h-4 w-4" />
                References &amp; Rubrics ({references.length})
              </button>
            </div>
          </div>
        </div>
      )}

      {error && (
        <div className="mt-4 flex flex-wrap items-center justify-between gap-3 rounded-xl border border-rose-200 bg-rose-50 px-4 py-3 text-sm text-rose-700">
          <div className="flex items-center gap-2">
            <AlertCircle className="h-4 w-4 shrink-0" />
            <span>{error}</span>
          </div>
          {retryEvalSheetId && (
            <button
              type="button"
              disabled={Boolean(jobs[retryEvalSheetId]?.isEvaluating)}
              onClick={() => handleEvaluate(retryEvalSheetId)}
              className="inline-flex items-center gap-1.5 rounded-lg bg-[#800020] px-3 py-1.5 text-xs font-semibold text-white hover:bg-[#66001a] disabled:opacity-60"
            >
              Retry Evaluation
            </button>
          )}
        </div>
      )}

      {banner && (
        <div className="mt-4 flex items-center gap-2 rounded-xl border border-emerald-200 bg-emerald-50 px-4 py-3 text-sm text-emerald-800">
          <CheckCircle2 className="h-4 w-4 shrink-0" />
          <span>{banner}</span>
        </div>
      )}

      {/* TAB 1: ANSWER SHEETS */}
      {activeTab === 'sheets' && (
        <div className="mt-6 space-y-6">
          {/* Mandatory Question Paper + Marking Scheme Readiness Lock */}
          {!readyForEvaluation && (
            <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-amber-300 bg-amber-50 px-4 py-3 text-sm text-amber-900">
              <div className="flex items-start gap-2.5">
                <Lock className="mt-0.5 h-4 w-4 shrink-0 text-amber-700" />
                <div>
                  <p className="font-semibold">
                    Mandatory Setup Required Before Digitization &amp; Evaluation
                  </p>
                  <p className="mt-0.5 text-xs text-amber-800">
                    Missing:{' '}
                    {!hasQuestionPaper && <strong>Question Paper</strong>}
                    {!hasQuestionPaper && !hasMarkingScheme && ' and '}
                    {!hasMarkingScheme && <strong>Marking Scheme &amp; Official Answer Key</strong>}.
                    Upload both under References &amp; Rubrics first so Gemini maps questions strictly to the official paper.
                  </p>
                </div>
              </div>
              <button
                type="button"
                onClick={() => setActiveTab('references')}
                className="shrink-0 rounded-lg bg-amber-200/80 px-3.5 py-1.5 text-xs font-semibold text-amber-950 hover:bg-amber-300"
              >
                Upload Mandatory Docs
              </button>
            </div>
          )}

          {/* Upload Answer Sheet Card */}
          <form
            onSubmit={handleUploadSheet}
            className="rounded-2xl border border-slate-200 bg-white p-6 shadow-xs"
          >
            <h3 className="flex items-center gap-2 text-base font-semibold text-slate-900">
              <FileUp className="h-5 w-5 text-[#800020]" />
              Upload Handwritten Student Answer Sheet (PDF)
            </h3>
            <div className="mt-4 grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
              <div>
                <label className="mb-1.5 block text-xs font-semibold uppercase tracking-wide text-slate-600">
                  Answer Sheet PDF *
                </label>
                <input
                  type="file"
                  accept=".pdf,application/pdf"
                  required
                  onChange={(e) => setSheetFile(e.target.files?.[0] || null)}
                  className="block w-full rounded-xl border border-slate-300 bg-slate-50 px-3 py-1.5 text-xs text-slate-700 file:mr-3 file:rounded-lg file:border-0 file:bg-[#800020] file:px-3 file:py-1.5 file:text-xs file:font-semibold file:text-white hover:file:bg-[#66001a]"
                />
              </div>

              <div>
                <label className="mb-1.5 block text-xs font-semibold uppercase tracking-wide text-slate-600">
                  Link Registered Student
                </label>
                <select
                  value={selectedStudentEmail}
                  onChange={(e) => {
                    const email = e.target.value;
                    setSelectedStudentEmail(email);
                    const matched = students.find((s) => s.email === email);
                    if (matched && !studentName) setStudentName(matched.name);
                  }}
                  className="w-full rounded-xl border border-slate-300 bg-white px-3 py-2 text-sm focus:border-[#800020] focus:outline-none"
                >
                  <option value="">-- Optional: Select student --</option>
                  {students.map((st) => (
                    <option key={st.id} value={st.email}>
                      {st.name} ({st.email})
                    </option>
                  ))}
                </select>
              </div>

              <div>
                <label className="mb-1.5 block text-xs font-semibold uppercase tracking-wide text-slate-600">
                  Student Name
                </label>
                <input
                  type="text"
                  value={studentName}
                  onChange={(e) => setStudentName(e.target.value)}
                  placeholder="Auto-detected if blank"
                  className="w-full rounded-xl border border-slate-300 px-3 py-2 text-sm focus:border-[#800020] focus:outline-none"
                />
              </div>

              <div>
                <label className="mb-1.5 block text-xs font-semibold uppercase tracking-wide text-slate-600">
                  Roll Number
                </label>
                <input
                  type="text"
                  value={rollNumber}
                  onChange={(e) => setRollNumber(e.target.value)}
                  placeholder="e.g., CS23B101"
                  className="w-full rounded-xl border border-slate-300 px-3 py-2 text-sm focus:border-[#800020] focus:outline-none"
                />
              </div>
            </div>

            <div className="mt-4 flex justify-end">
              <button
                type="submit"
                disabled={uploadingSheet || !sheetFile}
                className="inline-flex items-center gap-2 rounded-xl bg-[#800020] px-5 py-2 text-sm font-semibold text-white hover:bg-[#66001a] disabled:opacity-60"
              >
                {uploadingSheet ? (
                  <Loader2 className="h-4 w-4 animate-spin" />
                ) : (
                  <Upload className="h-4 w-4" />
                )}
                Upload PDF
              </button>
            </div>
          </form>

          {/* Sheets Table */}
          <div className="overflow-hidden rounded-2xl border border-slate-200 bg-white shadow-xs">
            <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-200 px-6 py-4">
              <h3 className="text-base font-semibold text-slate-900">Submitted Answer Sheets</h3>
              {sheets.length > 0 && (
                <div className="flex flex-wrap items-center gap-2.5">
                  {onOpenSimilarity && (
                    <button
                      type="button"
                      disabled={evaluatedSheetCount < 2}
                      onClick={() => onOpenSimilarity(basketId)}
                      title={
                        evaluatedSheetCount < 2
                          ? 'At least 2 evaluated answer sheets are needed to compare similarity'
                          : 'Check algorithmic similarity across evaluated papers'
                      }
                      className="inline-flex items-center gap-2 rounded-xl border border-indigo-200 bg-indigo-50 px-4 py-2 text-xs font-semibold text-indigo-800 hover:bg-indigo-100 disabled:cursor-not-allowed disabled:opacity-50"
                    >
                      <Columns2 className="h-4 w-4" />
                      Check Answer Similarity
                      {evaluatedSheetCount < 2 && <span className="text-[10px]">({evaluatedSheetCount}/2)</span>}
                    </button>
                  )}

                  {releasedSheetCount > 0 && (
                    <button
                      type="button"
                      disabled={releasingExam}
                      onClick={handleBulkUnpublish}
                      className="inline-flex items-center gap-1.5 rounded-xl border border-slate-300 bg-white px-3.5 py-2 text-xs font-semibold text-slate-700 hover:bg-slate-50 disabled:opacity-50"
                    >
                      Withdraw All
                    </button>
                  )}

                  <button
                    type="button"
                    disabled={releasingExam || readyReleaseCount === 0}
                    onClick={handleBulkRelease}
                    title={
                      readyReleaseCount === 0
                        ? 'No evaluated & student-linked sheets pending release'
                        : `Release ${readyReleaseCount} evaluated result(s) to students`
                    }
                    className="inline-flex items-center gap-2 rounded-xl bg-emerald-700 px-4 py-2 text-xs font-semibold text-white hover:bg-emerald-800 disabled:cursor-not-allowed disabled:opacity-50"
                  >
                    {releasingExam ? (
                      <Loader2 className="h-4 w-4 animate-spin" />
                    ) : (
                      <Send className="h-4 w-4" />
                    )}
                    Release to Students{readyReleaseCount > 0 ? ` (${readyReleaseCount})` : ''}
                  </button>
                </div>
              )}
            </div>
            {sheets.length === 0 ? (
              <div className="py-12 text-center text-sm text-slate-500">
                No answer sheets uploaded for this exam yet.
              </div>
            ) : (
              <div className="overflow-x-auto">
                <table className="w-full text-left text-sm">
                  <thead className="bg-slate-50 text-xs font-semibold uppercase tracking-wider text-slate-500">
                    <tr>
                      <th className="px-6 py-3">ID</th>
                      <th className="px-6 py-3">Student</th>
                      <th className="px-6 py-3">Roll No</th>
                      <th className="px-6 py-3">Status</th>
                      <th className="px-6 py-3">Score</th>
                      <th className="px-6 py-3 text-right">Actions</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100">
                    {sheets.map((sheet) => {
                      const job = jobs[sheet.id];
                      const isEvaluating = Boolean(job?.isEvaluating);
                      const isDigitizing = Boolean(job?.isDigitizing) || (busySheetId === sheet.id && busyAction === 'digitizing');
                      const isBusy = isEvaluating || isDigitizing;
                      const displayStatus = isEvaluating ? 'evaluating' : isDigitizing ? 'processing' : sheet.status;

                      return (
                        <tr key={sheet.id} className="hover:bg-slate-50/70">
                          <td className="px-6 py-4 font-mono text-xs text-slate-500">#{sheet.id}</td>
                          <td className="px-6 py-4">
                            <button
                              type="button"
                              onClick={() => onOpenSheet(sheet.id)}
                              className="text-left font-medium text-slate-900 hover:text-[#800020] hover:underline"
                            >
                              {sheet.student_name || <span className="italic text-slate-400">Pending OCR</span>}
                            </button>
                            {isEvaluating && job.stage && (
                              <p className="mt-0.5 text-[11px] text-indigo-700">
                                {job.stage}
                                {job.totalQuestions > 0
                                  ? ` (${job.completedCount || 0}/${job.totalQuestions} done)`
                                  : ''}
                              </p>
                            )}
                            {!isEvaluating && job?.status === 'error' && job.error && (
                              <p className="mt-0.5 text-[11px] text-rose-600">{job.error}</p>
                            )}
                          </td>
                          <td className="px-6 py-4 text-slate-600">{sheet.roll_number || '—'}</td>
                          <td className="px-6 py-4">
                            <div className="flex flex-col gap-1">
                              <span
                                className={`inline-flex w-fit items-center gap-1 rounded-full px-2.5 py-0.5 text-xs font-semibold capitalize ${
                                  STATUS_STYLES[displayStatus] || 'bg-slate-100 text-slate-700'
                                }`}
                              >
                                {isEvaluating && <Loader2 className="h-3 w-3 animate-spin" />}
                                {displayStatus}
                              </span>
                              {sheet.is_published ? (
                                <span className="inline-flex w-fit items-center gap-1 rounded-full bg-emerald-50 px-2 py-0.5 text-[10px] font-semibold text-emerald-700">
                                  Released
                                </span>
                              ) : (
                                <span className="inline-flex w-fit items-center rounded-full bg-slate-100 px-2 py-0.5 text-[10px] font-medium text-slate-500">
                                  Not Released
                                </span>
                              )}
                              {!sheet.student_id && students.length > 0 && (
                                <select
                                  defaultValue=""
                                  onChange={(e) => handleAssignStudent(sheet.id, e.target.value)}
                                  className="mt-0.5 rounded border border-slate-200 bg-white px-1.5 py-0.5 text-[11px] text-slate-600"
                                >
                                  <option value="">Link student...</option>
                                  {students.map((st) => (
                                    <option key={st.id} value={st.email}>
                                      {st.name}
                                    </option>
                                  ))}
                                </select>
                              )}
                            </div>
                          </td>
                          <td className="px-6 py-4 font-semibold text-slate-900">
                            {sheet.evaluated_questions > 0
                              ? `${sheet.total_awarded_marks} / ${sheet.total_max_marks}`
                              : '—'}
                          </td>
                          <td className="px-6 py-4">
                            <div className="flex items-center justify-end gap-2">
                              <button
                                type="button"
                                disabled={isBusy || !readyForDigitization}
                                onClick={() => handleDigitize(sheet.id)}
                                title={
                                  !readyForDigitization
                                    ? 'Upload Question Paper & Marking Scheme first'
                                    : 'Run Gemini VLM digitization'
                                }
                                className="inline-flex items-center gap-1 rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50 disabled:opacity-50"
                              >
                                {isDigitizing ? (
                                  <Loader2 className="h-3.5 w-3.5 animate-spin" />
                                ) : (
                                  <Sparkles className="h-3.5 w-3.5 text-amber-600" />
                                )}
                                Digitize
                              </button>

                              <button
                                type="button"
                                disabled={isBusy || !readyForEvaluation}
                                onClick={() => handleEvaluate(sheet.id)}
                                title={
                                  !readyForEvaluation
                                    ? 'Upload Question Paper & Marking Scheme first'
                                    : 'Evaluate answer sheet against official rubric'
                                }
                                className="inline-flex items-center gap-1 rounded-lg bg-[#800020] px-3 py-1.5 text-xs font-semibold text-white hover:bg-[#66001a] disabled:opacity-50"
                              >
                                {isEvaluating ? (
                                  <Loader2 className="h-3.5 w-3.5 animate-spin" />
                                ) : (
                                  <Play className="h-3.5 w-3.5" />
                                )}
                                {isEvaluating
                                  ? 'Evaluating...'
                                  : sheet.status === 'evaluated'
                                  ? 'Re-evaluate'
                                  : 'Evaluate'}
                              </button>

                              <button
                                type="button"
                                onClick={() => onOpenSheet(sheet.id)}
                                onMouseEnter={() => prefetchSheetDetail(sheet.id)}
                                onFocus={() => prefetchSheetDetail(sheet.id)}
                                className="inline-flex items-center gap-1 rounded-lg border border-[#f3cfd6] bg-[#fbf0f2] px-3 py-1.5 text-xs font-semibold text-[#800020] hover:bg-[#f7e1e5]"
                              >
                                <Eye className="h-3.5 w-3.5" />
                                {sheet.status === 'evaluated' || sheet.status === 'reviewed' ? 'View Results' : 'View Sheet'}
                              </button>

                              {(sheet.status === 'evaluated' || sheet.status === 'reviewed') && (
                                <button
                                  type="button"
                                  disabled={isBusy || (busySheetId === sheet.id && busyAction === 'publishing')}
                                  onClick={() => handleTogglePublish(sheet)}
                                  title={sheet.is_published ? 'Withdraw student access' : 'Release results to student'}
                                  className={`inline-flex items-center gap-1 rounded-lg px-2.5 py-1.5 text-xs font-semibold transition disabled:opacity-50 ${
                                    sheet.is_published
                                      ? 'border border-emerald-200 bg-emerald-50 text-emerald-700 hover:bg-emerald-100'
                                      : 'border border-slate-300 bg-white text-slate-700 hover:bg-slate-50'
                                  }`}
                                >
                                  <Send className="h-3.5 w-3.5" />
                                  {sheet.is_published ? 'Released' : 'Release'}
                                </button>
                              )}

                              <button
                                type="button"
                                disabled={isEvaluating}
                                onClick={() => handleDeleteSheet(sheet.id)}
                                title="Delete answer sheet"
                                className="rounded-lg p-1.5 text-slate-400 hover:bg-rose-50 hover:text-rose-600 disabled:opacity-40"
                              >
                                <Trash2 className="h-4 w-4" />
                              </button>
                            </div>
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        </div>
      )}

      {/* TAB 2: REFERENCE MATERIALS */}
      {activeTab === 'references' && (
        <div className="mt-6 space-y-6">
          {/* 3-Slot Mandatory vs Optional Checklist */}
          <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
            <div
              className={`rounded-2xl border p-4 ${
                hasQuestionPaper ? 'border-emerald-200 bg-emerald-50/60' : 'border-amber-200 bg-amber-50/70'
              }`}
            >
              <div className="flex items-center justify-between">
                <span className="text-xs font-bold uppercase tracking-wide text-slate-700">
                  1. Question Paper
                </span>
                <span
                  className={`rounded-full px-2 py-0.5 text-[10px] font-bold ${
                    hasQuestionPaper ? 'bg-emerald-100 text-emerald-800' : 'bg-amber-200 text-amber-900'
                  }`}
                >
                  {hasQuestionPaper ? 'Uploaded (Mandatory)' : 'Required'}
                </span>
              </div>
              <p className="mt-1.5 text-xs text-slate-600">
                Parsed first to extract official questions, sub-questions, choices &amp; max marks.
              </p>
            </div>

            <div
              className={`rounded-2xl border p-4 ${
                hasMarkingScheme ? 'border-emerald-200 bg-emerald-50/60' : 'border-amber-200 bg-amber-50/70'
              }`}
            >
              <div className="flex items-center justify-between">
                <span className="text-xs font-bold uppercase tracking-wide text-slate-700">
                  2. Marking Scheme &amp; Key
                </span>
                <span
                  className={`rounded-full px-2 py-0.5 text-[10px] font-bold ${
                    hasMarkingScheme ? 'bg-emerald-100 text-emerald-800' : 'bg-amber-200 text-amber-900'
                  }`}
                >
                  {hasMarkingScheme ? 'Uploaded (Mandatory)' : 'Required'}
                </span>
              </div>
              <p className="mt-1.5 text-xs text-slate-600">
                Combined marking scheme and official answer key aligned to the Question Paper.
              </p>
            </div>

            <div
              className={`rounded-2xl border p-4 ${
                hasAdditionalNotes ? 'border-emerald-200 bg-emerald-50/60' : 'border-slate-200 bg-white'
              }`}
            >
              <div className="flex items-center justify-between">
                <span className="text-xs font-bold uppercase tracking-wide text-slate-700">
                  3. Additional Notes
                </span>
                <span className="rounded-full bg-slate-100 px-2 py-0.5 text-[10px] font-bold text-slate-600">
                  {hasAdditionalNotes ? 'Uploaded (Optional)' : 'Optional'}
                </span>
              </div>
              <p className="mt-1.5 text-xs text-slate-600">
                Supporting lecture notes or syllabus reference indexed for semantic RAG fallback.
              </p>
            </div>
          </div>

          <form
            onSubmit={handleUploadReference}
            className="rounded-2xl border border-slate-200 bg-white p-6 shadow-xs"
          >
            <h3 className="flex items-center gap-2 text-base font-semibold text-slate-900">
              <BookOpen className="h-5 w-5 text-[#800020]" />
              Upload Exam Reference Document (.pdf, .txt, .md)
            </h3>
            <p className="mt-1 text-xs text-slate-500">
              Upload the <strong>Question Paper</strong> first, then the combined{' '}
              <strong>Marking Scheme &amp; Official Answer Key</strong>. Additional Notes remain optional.
            </p>

            <div className="mt-4 grid grid-cols-1 gap-4 sm:grid-cols-3">
              <div>
                <label className="mb-1.5 block text-xs font-semibold uppercase tracking-wide text-slate-600">
                  Document Type
                </label>
                <select
                  value={refType}
                  onChange={(e) => setRefType(e.target.value)}
                  className="w-full rounded-xl border border-slate-300 bg-white px-3 py-2 text-sm focus:border-[#800020] focus:outline-none"
                >
                  <option value="question_paper">Question Paper (Mandatory)</option>
                  <option value="marking_scheme_answer_key">
                    Marking Scheme &amp; Official Answer Key (Mandatory)
                  </option>
                  <option value="additional_notes">Additional Notes (Optional)</option>
                </select>
              </div>

              <div className="sm:col-span-2">
                <label className="mb-1.5 block text-xs font-semibold uppercase tracking-wide text-slate-600">
                  Reference File (.pdf, .txt, .md)
                </label>
                <div className="flex flex-col gap-3 sm:flex-row sm:items-center">
                  <input
                    type="file"
                    accept=".pdf,.txt,.md"
                    required
                    onChange={(e) => setRefFile(e.target.files?.[0] || null)}
                    className="block w-full rounded-xl border border-slate-300 bg-slate-50 px-3 py-1.5 text-xs text-slate-700 file:mr-3 file:rounded-lg file:border-0 file:bg-[#800020] file:px-3 file:py-1.5 file:text-xs file:font-semibold file:text-white hover:file:bg-[#66001a]"
                  />
                  <button
                    type="submit"
                    disabled={uploadingRef || !refFile}
                    className="inline-flex shrink-0 items-center justify-center gap-2 rounded-xl bg-[#800020] px-5 py-2 text-sm font-semibold text-white hover:bg-[#66001a] disabled:opacity-60"
                  >
                    {uploadingRef ? (
                      <Loader2 className="h-4 w-4 animate-spin" />
                    ) : (
                      <Upload className="h-4 w-4" />
                    )}
                    Upload &amp; Index
                  </button>
                </div>
              </div>
            </div>
          </form>

          {/* Question Paper Hierarchy Preview */}
          {basket?.question_paper_structure?.questions?.length > 0 && (
            <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-xs">
              <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-100 pb-3">
                <h3 className="flex items-center gap-2 text-sm font-bold text-slate-900">
                  <Layers className="h-4 w-4 text-[#800020]" />
                  Extracted Question Paper ({basket.question_paper_structure.questions.length}{' '}
                  Question(s))
                </h3>
                <span className="rounded-full bg-[#fbf0f2] px-3 py-0.5 text-xs font-bold text-[#800020]">
                  Official Max Marks: {basket.question_paper_structure.total_max_marks}
                </span>
              </div>

              {basket.question_paper_structure.internal_choice_groups?.length > 0 && (
                <div className="mt-3 rounded-xl bg-amber-50/70 px-3 py-2 text-xs text-amber-900">
                  <strong>Internal Choice Rules: </strong>
                  {basket.question_paper_structure.internal_choice_groups
                    .map((g) => `${g.description} (${g.question_labels?.join(' / ')} = ${g.max_group_marks}m)`)
                    .join(' | ')}
                </div>
              )}

              <div className="mt-3 grid grid-cols-1 gap-2 sm:grid-cols-2 lg:grid-cols-3">
                {basket.question_paper_structure.questions.map((q) => (
                  <div key={q.question_number} className="rounded-xl border border-slate-200 bg-slate-50/70 p-3">
                    <div className="flex items-center justify-between">
                      <span className="text-xs font-bold text-slate-900">
                        {q.label || `Q${q.question_number}`}
                      </span>
                      <span className="rounded bg-white px-2 py-0.5 text-[11px] font-semibold text-[#800020]">
                        {q.max_marks} marks
                      </span>
                    </div>
                    {q.sub_questions?.length > 0 && (
                      <div className="mt-1.5 flex flex-wrap gap-1.5">
                        {q.sub_questions.map((sub) => (
                          <span
                            key={sub.label}
                            className="rounded-md bg-white px-2 py-0.5 text-[10px] font-medium text-slate-600 border border-slate-200"
                          >
                            {sub.label}: {sub.max_marks}m
                          </span>
                        ))}
                      </div>
                    )}
                  </div>
                ))}
              </div>
            </div>
          )}

          {/* Uploaded References List */}
          <div className="overflow-hidden rounded-2xl border border-slate-200 bg-white shadow-xs">
            <div className="border-b border-slate-200 px-6 py-4">
              <h3 className="text-base font-semibold text-slate-900">Indexed Reference Documents</h3>
            </div>
            {references.length === 0 ? (
              <div className="py-12 text-center text-sm text-slate-500">
                No reference materials uploaded yet.
              </div>
            ) : (
              <ul className="divide-y divide-slate-100">
                {references.map((doc) => {
                  const hasRemoteUrl = isValidRemotePdfUrl(doc.file_url);
                  const isPdf = (doc.file_name || '').toLowerCase().endsWith('.pdf');
                  return (
                    <li key={doc.id} className="flex items-center justify-between gap-4 px-6 py-4 hover:bg-slate-50">
                      <div>
                        <p className="font-medium text-slate-900">{doc.file_name}</p>
                        <div className="mt-1 flex flex-wrap items-center gap-2 text-xs text-slate-500">
                          <span className="rounded-md bg-slate-100 px-2 py-0.5 font-medium text-slate-700">
                            {DOC_TYPE_LABELS[doc.doc_type] || doc.doc_type}
                          </span>
                          {doc.chunks_indexed != null && (
                            <span className="rounded-md bg-emerald-50 px-2 py-0.5 font-medium text-emerald-700">
                              {doc.chunks_indexed} chunks indexed
                            </span>
                          )}
                          {!hasRemoteUrl && (
                            <span className="rounded-md bg-amber-50 px-2 py-0.5 font-medium text-amber-800">
                              Legacy record (no cloud URL)
                            </span>
                          )}
                        </div>
                      </div>
                      <div className="flex items-center gap-2">
                        {hasRemoteUrl && (
                          <a
                            href={doc.file_url}
                            target="_blank"
                            rel="noopener noreferrer"
                            className="inline-flex items-center gap-1 rounded-lg border border-slate-200 bg-white px-2.5 py-1 text-xs font-medium text-slate-700 hover:bg-slate-50"
                            title="Open in new window"
                          >
                            <Eye className="h-3.5 w-3.5" />
                            Open Fullscreen
                          </a>
                        )}
                        {isPdf && (
                          <button
                            type="button"
                            onClick={() =>
                              downloadAnswerSheetPdf({
                                pdfUrl: hasRemoteUrl ? doc.file_url : null,
                                filename: doc.file_name || `reference_${doc.id}.pdf`,
                                fetchFallbackBlob: () => fetchReferencePdfBlob(basketId, doc.id),
                              }).catch((err) => setError(err.message || 'Failed to download PDF.'))
                            }
                            className="inline-flex items-center gap-1 rounded-lg border border-slate-200 bg-white px-2.5 py-1 text-xs font-medium text-slate-700 hover:bg-slate-50"
                            title="Download PDF"
                          >
                            Download
                          </button>
                        )}
                        <button
                          type="button"
                          onClick={() => handleDeleteReference(doc.id)}
                          title="Delete reference"
                          className="rounded-lg p-1.5 text-slate-400 hover:bg-rose-50 hover:text-rose-600"
                        >
                          <Trash2 className="h-4 w-4" />
                        </button>
                      </div>
                    </li>
                  );
                })}
              </ul>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
