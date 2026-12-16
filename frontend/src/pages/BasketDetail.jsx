import React, { useEffect, useState } from 'react';
import {
  AlertCircle,
  BookOpen,
  CheckCircle2,
  Eye,
  FileText,
  FileUp,
  Loader2,
  Play,
  Send,
  Sparkles,
  Trash2,
  Upload,
} from 'lucide-react';
import {
  assignStudentToSheet,
  deleteReference,
  deleteSheet,
  digitizeSheet,
  getBasket,
  getCachedApiData,
  listBasketSheets,
  listReferences,
  listRegisteredStudents,
  publishSheet,
  unpublishSheet,
  uploadAnswerSheet,
  uploadReference,
} from '../services/api';
import { useEvaluationStore } from '../services/evaluationStore';

const DOC_TYPE_LABELS = {
  marking_scheme: 'Marking Scheme / Rubric',
  answer_key: 'Official Answer Key',
  lecture_notes: 'Lecture Notes / Slides',
};

const STATUS_STYLES = {
  uploaded: 'bg-slate-100 text-slate-700',
  extracted: 'bg-amber-50 text-amber-800 border border-amber-200',
  evaluating: 'bg-indigo-50 text-indigo-700 border border-indigo-200',
  evaluated: 'bg-emerald-50 text-emerald-800 border border-emerald-200',
  reviewed: 'bg-blue-50 text-blue-800 border border-blue-200',
};

export default function BasketDetail({ basketId, onBack, onOpenSheet }) {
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
  const [refType, setRefType] = useState('marking_scheme');
  const [refFile, setRefFile] = useState(null);
  const [uploadingRef, setUploadingRef] = useState(false);

  // Sheet upload form
  const [sheetFile, setSheetFile] = useState(null);
  const [selectedStudentEmail, setSelectedStudentEmail] = useState('');
  const [studentName, setStudentName] = useState('');
  const [rollNumber, setRollNumber] = useState('');
  const [uploadingSheet, setUploadingSheet] = useState(false);

  // Per-sheet action spinner (digitize) + persistent evaluation job store
  const [busySheetId, setBusySheetId] = useState(null);
  const [busyAction, setBusyAction] = useState('');
  const { jobs, startEvaluation } = useEvaluationStore();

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
      setBanner(
        `Uploaded "${created.file_name}" and indexed ${created.chunks_indexed} chunk(s) into ChromaDB.`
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
      const created = await uploadAnswerSheet(basketId, {
        file: sheetFile,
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
      setBanner(`Uploaded answer sheet #${created.id}. Click "Evaluate" to digitize & grade.`);
    } catch (err) {
      setError(err.message || 'Failed to upload answer sheet.');
    } finally {
      setUploadingSheet(false);
    }
  };

  const handleDigitize = async (sheetId) => {
    setBusySheetId(sheetId);
    setBusyAction('digitizing');
    setError('');
    setBanner('');
    try {
      const updated = await digitizeSheet(sheetId);
      setSheets((prev) => prev.map((s) => (s.id === sheetId ? updated : s)));
      setBanner(`Sheet #${sheetId} digitized successfully with Gemini.`);
    } catch (err) {
      setError(err.message || 'Digitization failed.');
    } finally {
      setBusySheetId(null);
      setBusyAction('');
    }
  };

  const handleEvaluate = async (sheetId) => {
    if (jobs[sheetId]?.isEvaluating) return;
    setError('');
    setBanner(`Sheet #${sheetId}: Evaluation started. You can open the sheet to inspect content while grading runs.`);

    try {
      const updated = await startEvaluation(sheetId);
      if (updated) {
        setSheets((prev) => prev.map((s) => (s.id === sheetId ? updated : s)));
        const maxDisplay = updated.official_total_marks || updated.total_max_marks;
        setBanner(
          `Evaluation complete for Sheet #${sheetId}! Score: ${updated.total_awarded_marks} / ${maxDisplay}.`
        );
      }
    } catch (err) {
      setError(err.message || 'Evaluation failed.');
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
      setBanner(`Linked Sheet #${sheetId} to student account (${studentEmail}).`);
    } catch (err) {
      setError(err.message || 'Failed to assign student.');
    }
  };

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
        <div className="mt-4 flex items-center gap-2 rounded-xl border border-rose-200 bg-rose-50 px-4 py-3 text-sm text-rose-700">
          <AlertCircle className="h-4 w-4 shrink-0" />
          <span>{error}</span>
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
          {/* Warning if no references yet */}
          {references.length === 0 && (
            <div className="flex items-center justify-between rounded-xl border border-amber-200 bg-amber-50 px-4 py-3 text-sm text-amber-800">
              <span>
                Tip: Upload a <strong>Marking Scheme</strong> or <strong>Answer Key</strong> under the
                References tab before evaluating so AI grading follows your rubric.
              </span>
              <button
                type="button"
                onClick={() => setActiveTab('references')}
                className="ml-4 shrink-0 rounded-lg bg-amber-100 px-3 py-1 text-xs font-semibold text-amber-900 hover:bg-amber-200"
              >
                Go to References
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
            <div className="border-b border-slate-200 px-6 py-4">
              <h3 className="text-base font-semibold text-slate-900">Submitted Answer Sheets</h3>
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
                      const isDigitizing = busySheetId === sheet.id && busyAction === 'digitizing';
                      const isBusy = isEvaluating || isDigitizing;
                      const displayStatus = isEvaluating ? 'evaluating' : sheet.status;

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
                                disabled={isBusy}
                                onClick={() => handleDigitize(sheet.id)}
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
                                disabled={isBusy}
                                onClick={() => handleEvaluate(sheet.id)}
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
          <form
            onSubmit={handleUploadReference}
            className="rounded-2xl border border-slate-200 bg-white p-6 shadow-xs"
          >
            <h3 className="flex items-center gap-2 text-base font-semibold text-slate-900">
              <BookOpen className="h-5 w-5 text-[#800020]" />
              Upload Reference Material (.pdf, .txt, .md)
            </h3>
            <p className="mt-1 text-xs text-slate-500">
              Marking schemes &amp; answer keys are chunked question-by-question for exact rubric lookup;
              lecture notes are indexed for semantic RAG retrieval.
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
                  <option value="marking_scheme">Marking Scheme / Rubric</option>
                  <option value="answer_key">Official Answer Key</option>
                  <option value="lecture_notes">Lecture Notes / Textbook</option>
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
                {references.map((doc) => (
                  <li key={doc.id} className="flex items-center justify-between px-6 py-4 hover:bg-slate-50">
                    <div>
                      <p className="font-medium text-slate-900">{doc.file_name}</p>
                      <div className="mt-1 flex items-center gap-2 text-xs text-slate-500">
                        <span className="rounded-md bg-slate-100 px-2 py-0.5 font-medium text-slate-700">
                          {DOC_TYPE_LABELS[doc.doc_type] || doc.doc_type}
                        </span>
                        {doc.chunks_indexed != null && (
                          <span className="rounded-md bg-emerald-50 px-2 py-0.5 font-medium text-emerald-700">
                            {doc.chunks_indexed} chunks indexed
                          </span>
                        )}
                      </div>
                    </div>
                    <button
                      type="button"
                      onClick={() => handleDeleteReference(doc.id)}
                      title="Delete reference"
                      className="rounded-lg p-1.5 text-slate-400 hover:bg-rose-50 hover:text-rose-600"
                    >
                      <Trash2 className="h-4 w-4" />
                    </button>
                  </li>
                ))}
              </ul>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
