import React, { Suspense, lazy, memo, useCallback, useEffect, useMemo, useState } from 'react';
import {
  AlertCircle,
  ArrowLeft,
  Award,
  CheckCircle2,
  ChevronDown,
  ChevronLeft,
  ChevronRight,
  Code,
  Cpu,
  FileText,
  Lightbulb,
  Loader2,
  RefreshCw,
  Sparkles,
  Wrench,
} from 'lucide-react';
import QuestionCard from '../components/QuestionCard';
import {
  downloadAnswerSheetPdf,
  fetchSheetPdfBlob,
  fetchSheetPdfBlobUrl,
  getCachedApiData,
  getSheetDetail,
  listBasketSheets,
  overrideEvaluation,
  prefetchSheetDetail,
  publishSheet,
  unpublishSheet,
} from '../services/api';
import { useEvaluationStore } from '../services/evaluationStore';
import { getPdfFallbackMessage, isValidRemotePdfUrl } from '../services/supabaseStorage';

const PDFViewer = lazy(() => import('../components/PDFViewer'));
const JSONViewer = lazy(() => import('../components/JSONViewer'));

const LIFECYCLE_BADGES = {
  waiting: { label: 'Waiting', cls: 'bg-slate-100 text-slate-700' },
  digitizing: { label: 'Digitizing PDF', cls: 'bg-amber-50 text-amber-800 border border-amber-200' },
  retrieving_rubric: { label: 'Retrieving Rubric', cls: 'bg-indigo-50 text-indigo-700 border border-indigo-200' },
  connecting: { label: 'Connecting to Model', cls: 'bg-sky-50 text-sky-700 border border-sky-200' },
  evaluating: { label: 'Evaluating Question', cls: 'bg-[#fbf0f2] text-[#800020] border border-[#e7b4bf]' },
  question_completed: { label: 'Question Completed', cls: 'bg-emerald-50 text-emerald-700 border border-emerald-200' },
  fallback_activated: { label: 'Fallback Model Activated', cls: 'bg-amber-50 text-amber-800 border border-amber-300' },
  saving: { label: 'Saving Results', cls: 'bg-indigo-50 text-indigo-700 border border-indigo-200' },
  completed: { label: 'Evaluation Completed', cls: 'bg-emerald-50 text-emerald-800 border border-emerald-200' },
  failed: { label: 'Evaluation Failed', cls: 'bg-rose-50 text-rose-700 border border-rose-200' },
};

function getScoreBadgeClasses(awarded, maxMarks) {
  if (maxMarks > 0 && awarded >= maxMarks) {
    return 'bg-emerald-600 text-white';
  }
  if (awarded > 0) {
    return 'bg-amber-500 text-white';
  }
  return 'bg-rose-600 text-white';
}

function getStatusPillClasses(evalStatus) {
  if (evalStatus === 'Full Marks') {
    return 'bg-emerald-50 text-emerald-700 border border-emerald-200';
  }
  if (evalStatus === 'Partial Marks') {
    return 'bg-amber-50 text-amber-800 border border-amber-200';
  }
  return 'bg-rose-50 text-rose-700 border border-rose-200';
}

const TeacherQuestionEvaluationCard = memo(function TeacherQuestionEvaluationCard({
  ev,
  isEditing,
  overrideMarks,
  overrideReason,
  overrideFeedback,
  savingOverride,
  onToggleOverride,
  onOverrideMarksChange,
  onOverrideReasonChange,
  onOverrideFeedbackChange,
  onSaveOverride,
}) {
  const evidence = ev.evidence || {};
  const categories = evidence.categories || [];
  const missingPts = evidence.missing_points || [];
  const incorrectPts = evidence.incorrect_points || [];
  const deductions = evidence.deduction_reasons || evidence.areas_to_improve || [];
  const audit = evidence.model_audit || {};
  const effectiveAwarded = ev.effective_awarded_marks ?? ev.awarded_marks;
  const evalStatus = ev.is_overridden
    ? ev.max_marks > 0 && effectiveAwarded >= ev.max_marks
      ? 'Full Marks'
      : effectiveAwarded > 0
      ? 'Partial Marks'
      : 'Zero Marks'
    : evidence.evaluation_status ||
      (effectiveAwarded >= ev.max_marks && ev.max_marks > 0
        ? 'Full Marks'
        : effectiveAwarded > 0
        ? 'Partial Marks'
        : 'Zero Marks');
  const isFullMarks = evalStatus === 'Full Marks';
  const qLabel = `${ev.question_number}${ev.sub_question ? `(${ev.sub_question})` : ''}`;
  const badgeCls = getScoreBadgeClasses(effectiveAwarded, ev.max_marks);
  const statusPillCls = getStatusPillClasses(evalStatus);

  return (
    <div className="rounded-xl border border-slate-200 bg-slate-50/50 p-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-2">
          <span className="text-sm font-bold text-slate-900">Question {qLabel}</span>
          <span className={`inline-flex items-center gap-1 rounded-full px-2 py-0.5 text-[11px] font-semibold ${statusPillCls}`}>
            {isFullMarks && <CheckCircle2 className="h-3 w-3" />}
            {evalStatus}
          </span>
          {ev.is_overridden && (
            <span className="rounded-full bg-blue-50 px-2 py-0.5 text-[10px] font-semibold text-blue-700">
              Overridden (AI: {ev.awarded_marks})
            </span>
          )}
          {evidence.marking_scheme_matched && (
            <span className="rounded-full bg-slate-200/70 px-2 py-0.5 text-[10px] font-semibold text-slate-700">
              Official Rubric Matched
            </span>
          )}
        </div>
        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={() => onToggleOverride(ev)}
            className="rounded-lg border border-slate-300 bg-white px-2.5 py-1 text-[11px] font-semibold text-slate-700 hover:bg-slate-50"
          >
            {isEditing ? 'Cancel' : 'Override Marks'}
          </button>
          <span className={`rounded-full px-3 py-1 text-xs font-bold ${badgeCls}`}>
            {effectiveAwarded} / {ev.max_marks} Marks
          </span>
        </div>
      </div>

      {isEditing && (
        <form
          onSubmit={(e) => onSaveOverride(e, ev)}
          className="mt-3 space-y-2 rounded-lg border border-blue-200 bg-blue-50/60 p-3 text-xs"
        >
          <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
            <div>
              <label className="mb-1 block font-semibold text-slate-700">
                Approved Marks (0 – {ev.max_marks})
              </label>
              <input
                type="number"
                step="0.25"
                min="0"
                max={ev.max_marks}
                required
                value={overrideMarks}
                onChange={(e) => onOverrideMarksChange(e.target.value)}
                className="w-full rounded-lg border border-slate-300 bg-white px-2.5 py-1.5"
              />
            </div>
            <div>
              <label className="mb-1 block font-semibold text-slate-700">Reason for Override</label>
              <input
                type="text"
                value={overrideReason}
                onChange={(e) => onOverrideReasonChange(e.target.value)}
                placeholder="e.g., Correct formula derivation"
                className="w-full rounded-lg border border-slate-300 bg-white px-2.5 py-1.5"
              />
            </div>
          </div>
          <div>
            <label className="mb-1 block font-semibold text-slate-700">
              Teacher Feedback (shown to student)
            </label>
            <textarea
              rows={2}
              value={overrideFeedback}
              onChange={(e) => onOverrideFeedbackChange(e.target.value)}
              placeholder="Optional updated feedback for student..."
              className="w-full rounded-lg border border-slate-300 bg-white px-2.5 py-1.5"
            />
          </div>
          <div className="flex justify-end">
            <button
              type="submit"
              disabled={savingOverride}
              className="rounded-lg bg-[#800020] px-3 py-1.5 font-semibold text-white hover:bg-[#66001a] disabled:opacity-60"
            >
              {savingOverride ? 'Saving...' : 'Save Override'}
            </button>
          </div>
        </form>
      )}

      {!isFullMarks && (missingPts.length > 0 || incorrectPts.length > 0 || deductions.length > 0 || ev.feedback) && (
        <div className="mt-3 rounded-lg border border-amber-200 bg-amber-50/60 p-3 text-xs text-slate-800">
          <p className="mb-1.5 flex items-center gap-1 text-[11px] font-bold uppercase text-amber-900">
            <Lightbulb className="h-3.5 w-3.5" /> Feedback
          </p>
          <ul className="list-disc space-y-1 pl-4">
            {missingPts.length > 0 && (
              <li>
                <strong>Missing:</strong> {missingPts.join('; ')}
              </li>
            )}
            {incorrectPts.length > 0 && (
              <li>
                <strong>Incorrect:</strong> {incorrectPts.join('; ')}
              </li>
            )}
            {deductions.length > 0 && missingPts.length === 0 && (
              <li>
                <strong>Deduction:</strong> {deductions.join('; ')}
              </li>
            )}
            {ev.feedback && <li>{ev.feedback}</li>}
          </ul>
        </div>
      )}

      {categories.length > 0 ? (
        <details open={!isFullMarks} className="mt-3 rounded-lg border border-slate-200 bg-white">
          <summary className="flex cursor-pointer items-center justify-between px-3 py-2 text-xs font-semibold text-slate-700 hover:bg-slate-50">
            <span className="inline-flex items-center gap-1.5">
              <ChevronDown className="h-3.5 w-3.5 text-slate-400" />
              Rubric Scoring Breakdown ({categories.length} {categories.length === 1 ? 'category' : 'categories'})
            </span>
            <span className="font-mono text-[11px] text-slate-500">
              {categories.map((c) => c.subtotal_awarded).join(' + ')} = {ev.awarded_marks}/{ev.max_marks}
            </span>
          </summary>
          <div className="space-y-3 border-t border-slate-100 p-3">
            {categories.map((cat, cIdx) => {
              const units = cat.scoring_units || [];
              return (
                <div
                  key={cat.criterion_id || cIdx}
                  className="overflow-hidden rounded-lg border border-slate-200 bg-white"
                >
                  <div className="flex items-center justify-between border-b border-slate-200 bg-slate-100 px-3 py-2">
                    <span className="text-xs font-bold text-slate-800">{cat.criterion_description}</span>
                    <span className="rounded bg-white px-2 py-0.5 text-xs font-bold text-[#800020] ring-1 ring-slate-200">
                      Subtotal: {cat.subtotal_awarded} / {cat.category_max_marks}
                    </span>
                  </div>
                  {units.length > 0 && (
                    <div className="overflow-x-auto">
                      <table className="w-full text-left text-xs">
                        <thead className="bg-slate-50 text-[11px] text-slate-500">
                          <tr>
                            <th className="px-2.5 py-1.5">Expected Concept / Point</th>
                            <th className="px-2.5 py-1.5">Student Evidence</th>
                            <th className="px-2.5 py-1.5">Marks</th>
                            <th className="px-2.5 py-1.5">Note</th>
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-slate-100">
                          {units.map((u, uIdx) => (
                            <tr key={u.scoring_unit_id || uIdx}>
                              <td className="px-2.5 py-2 align-top font-medium text-slate-800">
                                <span className="mr-1 font-mono text-[10px] text-slate-400">
                                  [{u.scoring_unit_id}]
                                </span>
                                {u.expected_concept}
                              </td>
                              <td className="px-2.5 py-2 align-top text-slate-600">
                                {u.student_evidence || <span className="italic text-slate-400">Not written</span>}
                              </td>
                              <td className="px-2.5 py-2 align-top whitespace-nowrap">
                                <span
                                  className={`inline-block rounded px-1.5 py-0.5 font-semibold ${
                                    u.marks_awarded >= u.marks_available && u.marks_available > 0
                                      ? 'bg-emerald-50 text-emerald-700'
                                      : u.marks_awarded > 0
                                      ? 'bg-amber-50 text-amber-800'
                                      : 'bg-rose-50 text-rose-700'
                                  }`}
                                >
                                  {u.marks_awarded}/{u.marks_available}
                                </span>
                              </td>
                              <td className="px-2.5 py-2 align-top text-slate-600">
                                <div>{u.reason || '—'}</div>
                                {u.missing_or_incorrect && (
                                  <div className="mt-0.5 text-[11px] text-rose-700">
                                    Missing/Incorrect: {u.missing_or_incorrect}
                                  </div>
                                )}
                              </td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        </details>
      ) : (
        ev.step_breakdown &&
        ev.step_breakdown.length > 0 && (
          <details open={!isFullMarks} className="mt-3 rounded-lg border border-slate-200 bg-white">
            <summary className="cursor-pointer px-3 py-2 text-xs font-semibold text-slate-700">
              Criterion Breakdown ({ev.step_breakdown.length})
            </summary>
            <div className="overflow-hidden border-t border-slate-100">
              <table className="w-full text-left text-xs">
                <thead className="bg-slate-100 text-slate-600">
                  <tr>
                    <th className="px-3 py-2">Criterion</th>
                    <th className="px-3 py-2">Marks</th>
                    <th className="px-3 py-2">Note</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {ev.step_breakdown.map((step, sIdx) => (
                    <tr key={sIdx}>
                      <td className="px-3 py-2 font-medium text-slate-800">{step.criterion}</td>
                      <td className="px-3 py-2 font-semibold text-[#800020]">
                        {step.awarded_marks}/{step.max_marks}
                      </td>
                      <td className="px-3 py-2 text-slate-600">{step.comment || '—'}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </details>
        )
      )}

      {audit.model_used && (
        <div className="mt-3 flex flex-wrap items-center gap-2 border-t border-slate-200 pt-2 text-[11px] text-slate-500">
          <span className="inline-flex items-center gap-1">
            <Cpu className="h-3 w-3" />
            Graded by: <strong className="text-slate-700">{audit.model_used}</strong>
          </span>
          {audit.fallback_activated && (
            <span className="rounded bg-amber-100 px-1.5 py-0.5 font-medium text-amber-800">
              Fallback Activated
            </span>
          )}
          {audit.duration_seconds != null && <span>&bull; {audit.duration_seconds}s</span>}
        </div>
      )}
    </div>
  );
});

export default function SheetResultView({ sheetId, basketId = null, onSelectSheet = null, onBack }) {
  const initialSheet = getCachedApiData(`/api/sheets/${sheetId}`);
  const initialBasketId = basketId || initialSheet?.basket_id || null;
  const initialBasketSheets = initialBasketId
    ? getCachedApiData(`/api/baskets/${initialBasketId}/sheets`) || []
    : [];

  const [sheet, setSheet] = useState(initialSheet);
  const [basketSheets, setBasketSheets] = useState(initialBasketSheets);
  const [leftTab, setLeftTab] = useState('digitized'); // 'digitized' | 'pdf' | 'json'
  const [pdfBlobUrl, setPdfBlobUrl] = useState(null);
  const [loading, setLoading] = useState(!initialSheet);
  const [isSwitchingSheet, setIsSwitchingSheet] = useState(false);
  const [error, setError] = useState('');
  const [publishing, setPublishing] = useState(false);
  const [editingEvalId, setEditingEvalId] = useState(null);
  const [overrideMarks, setOverrideMarks] = useState('');
  const [overrideReason, setOverrideReason] = useState('');
  const [overrideFeedback, setOverrideFeedback] = useState('');
  const [savingOverride, setSavingOverride] = useState(false);

  const { jobs, startEvaluation, startDigitization } = useEvaluationStore();
  const activeJob = jobs[sheetId];
  const reEvaluating = Boolean(activeJob?.isEvaluating);
  const isDigitizing = Boolean(activeJob?.isDigitizing);
  const digitizingLabel = activeJob?.digitizingLabel || '';
  const liveAnswers = activeJob?.liveAnswers || [];
  const lifecyclePhase = activeJob?.lifecyclePhase || 'waiting';
  const streamStage = activeJob?.stage || '';
  const streamModel = activeJob?.model || '';
  const streamFallback = activeJob?.fallbackNotice || '';
  const liveQuestions = activeJob?.questionResults || [];
  const totalLiveQuestions = activeJob?.totalQuestions || 0;
  const completedLiveCount = activeJob?.completedCount || 0;
  const currentQLabel = activeJob?.currentQuestionLabel || '';
  const diagnostics = activeJob?.diagnostics || [];

  useEffect(() => {
    let active = true;
    const cached = getCachedApiData(`/api/sheets/${sheetId}`);

    setEditingEvalId(null);
    setLeftTab('digitized');
    setPdfBlobUrl(null);
    setError('');

    if (cached) {
      setSheet(cached);
      setLoading(false);
      setIsSwitchingSheet(false);
    } else if (sheet) {
      // keepPreviousData: preserve layout while fetching next/previous sheet
      setIsSwitchingSheet(true);
      setLoading(false);
    } else {
      setLoading(true);
      setIsSwitchingSheet(false);
    }

    getSheetDetail(sheetId)
      .then((detailData) => {
        if (!active) return;
        setSheet(detailData);
      })
      .catch((err) => {
        if (active && !cached) setError(err.message || 'Failed to load sheet results.');
      })
      .finally(() => {
        if (active) {
          setLoading(false);
          setIsSwitchingSheet(false);
        }
      });

    return () => {
      active = false;
    };
  }, [sheetId]);

  const effectiveBasketId = basketId || sheet?.basket_id || null;

  // Load ordered sheet list for Next / Previous navigation (from cache first)
  useEffect(() => {
    if (!effectiveBasketId) return;
    let active = true;
    const cachedList = getCachedApiData(`/api/baskets/${effectiveBasketId}/sheets`);
    if (cachedList) {
      setBasketSheets(cachedList);
    }
    listBasketSheets(effectiveBasketId)
      .then((rows) => {
        if (active && Array.isArray(rows)) {
          setBasketSheets(rows);
        }
      })
      .catch(() => {});
    return () => {
      active = false;
    };
  }, [effectiveBasketId]);

  const { currentSheetIndex, prevSheet, nextSheet } = useMemo(() => {
    if (!basketSheets || basketSheets.length === 0) {
      return { currentSheetIndex: -1, prevSheet: null, nextSheet: null };
    }
    const idx = basketSheets.findIndex((s) => Number(s.id) === Number(sheetId));
    return {
      currentSheetIndex: idx,
      prevSheet: idx > 0 ? basketSheets[idx - 1] : null,
      nextSheet: idx >= 0 && idx < basketSheets.length - 1 ? basketSheets[idx + 1] : null,
    };
  }, [basketSheets, sheetId]);

  // Background prefetch of immediate Previous and Next sheets for instant navigation
  useEffect(() => {
    if (prevSheet?.id) prefetchSheetDetail(prevSheet.id);
    if (nextSheet?.id) prefetchSheetDetail(nextSheet.id);
  }, [prevSheet?.id, nextSheet?.id]);

  // Isolate fallback PDF blob fetching strictly to when the user opens the "Scanned PDF" tab
  useEffect(() => {
    if (leftTab !== 'pdf' || !sheet?.id || isValidRemotePdfUrl(sheet?.pdf_url)) {
      return undefined;
    }
    let active = true;
    let createdUrl = null;
    fetchSheetPdfBlobUrl(sheet.id)
      .then((url) => {
        if (!active) {
          if (url) URL.revokeObjectURL(url);
          return;
        }
        createdUrl = url;
        setPdfBlobUrl(url);
      })
      .catch(() => {});

    return () => {
      active = false;
      if (createdUrl) URL.revokeObjectURL(createdUrl);
    };
  }, [leftTab, sheet?.id, sheet?.pdf_url]);

  const remotePdfUrl = isValidRemotePdfUrl(sheet?.pdf_url) ? sheet.pdf_url : null;
  const activePdfUrl = remotePdfUrl || pdfBlobUrl;

  const handleDownloadPdf = async () => {
    try {
      await downloadAnswerSheetPdf({
        pdfUrl: remotePdfUrl,
        filename: `answer_sheet_${sheetId}.pdf`,
        fetchFallbackBlob: () => fetchSheetPdfBlob(sheetId),
      });
    } catch (err) {
      setError(err.message || 'Failed to download answer sheet PDF.');
    }
  };

  useEffect(() => {
    if ((activeJob?.status === 'completed' || activeJob?.status === 'extracted') && activeJob.updatedSheet) {
      setSheet(activeJob.updatedSheet);
    } else if (activeJob?.status === 'error' && activeJob.error) {
      setError(activeJob.error);
    }
  }, [activeJob?.status, activeJob?.updatedSheet, activeJob?.error]);

  const handleDigitize = async () => {
    if (isDigitizing || reEvaluating) return;
    setError('');
    setLeftTab('digitized');
    try {
      const updated = await startDigitization(sheetId);
      if (updated) setSheet(updated);
    } catch (err) {
      setError(err.message || 'Digitization failed.');
    }
  };

  const handleReEvaluate = async () => {
    if (reEvaluating) return;
    setError('');
    try {
      const updated = await startEvaluation(sheetId);
      if (updated) setSheet(updated);
    } catch (err) {
      setError(err.message || 'Evaluation failed.');
    }
  };

  const handleTogglePublish = async () => {
    if (!sheet || publishing) return;
    setPublishing(true);
    setError('');
    try {
      const updated = sheet.is_published
        ? await unpublishSheet(sheet.id)
        : await publishSheet(sheet.id);
      setSheet(updated);
    } catch (err) {
      setError(err.message || 'Failed to update publication status.');
    } finally {
      setPublishing(false);
    }
  };

  const handleOpenOverride = useCallback((ev) => {
    setEditingEvalId((prev) => {
      if (prev === ev.id) return null;
      const eff = ev.effective_awarded_marks ?? ev.awarded_marks;
      setOverrideMarks(String(eff));
      setOverrideReason(ev.latest_override?.reason || '');
      setOverrideFeedback(ev.latest_override?.teacher_feedback || '');
      return ev.id;
    });
  }, []);

  const handleSaveOverride = async (e, ev) => {
    e.preventDefault();
    setSavingOverride(true);
    setError('');
    try {
      await overrideEvaluation(ev.id, {
        overriddenMarks: Number(overrideMarks),
        reason: overrideReason,
        teacherFeedback: overrideFeedback,
      });
      const refreshed = await getSheetDetail(sheetId);
      setSheet(refreshed);
      setEditingEvalId(null);
    } catch (err) {
      setError(err.message || 'Failed to save override.');
    } finally {
      setSavingOverride(false);
    }
  };

  if (loading) {
    return (
      <div className="w-full px-4 py-16 text-center text-slate-500 sm:px-6 lg:px-8">
        <Loader2 className="mx-auto h-6 w-6 animate-spin text-[#800020]" />
        <p className="mt-2 text-sm">Loading digitized answer sheet &amp; evaluations...</p>
      </div>
    );
  }

  if (!sheet) {
    return (
      <div className="w-full px-4 py-10 sm:px-6 lg:px-8">
        <button onClick={onBack} className="mb-4 inline-flex items-center gap-1.5 text-sm text-slate-600">
          <ArrowLeft className="h-4 w-4" /> Back
        </button>
        <div className="rounded-xl border border-rose-200 bg-rose-50 p-4 text-sm text-rose-700">
          {error || 'Answer sheet not found.'}
        </div>
      </div>
    );
  }

  const officialMax = sheet.official_total_marks || sheet.total_max_marks;
  const pct =
    sheet.total_max_marks > 0
      ? Math.round((sheet.total_awarded_marks / sheet.total_max_marks) * 100)
      : 0;
  const answers = useMemo(
    () =>
      (isDigitizing || (reEvaluating && liveAnswers.length > 0)) && liveAnswers.length > 0
        ? liveAnswers
        : sheet?.extracted_data?.answers || [],
    [isDigitizing, reEvaluating, liveAnswers, sheet?.extracted_data]
  );
  const evaluations = useMemo(() => sheet?.evaluations || [], [sheet?.evaluations]);
  const groupedQuestionSummary = useMemo(() => {
    const grouped = [];
    const byParent = new Map();
    evaluations.forEach((ev) => {
      const pNo = String(ev.question_number || '');
      let entry = byParent.get(pNo);
      if (!entry) {
        entry = { question_number: pNo, items: [] };
        byParent.set(pNo, entry);
        grouped.push(entry);
      }
      entry.items.push(ev);
    });
    return grouped;
  }, [evaluations]);
  const rubricWarnings = sheet.rubric_warnings || [];
  const phaseBadge = LIFECYCLE_BADGES[lifecyclePhase] || LIFECYCLE_BADGES.waiting;
  const progressPct =
    totalLiveQuestions > 0 ? Math.round((completedLiveCount / totalLiveQuestions) * 100) : 0;

  return (
    <div className={`w-full px-4 py-6 transition-opacity duration-150 sm:px-6 lg:px-8 ${isSwitchingSheet ? 'opacity-75' : 'opacity-100'}`}>
      {onSelectSheet && basketSheets.length > 1 && currentSheetIndex !== -1 && (
        <div className="mb-4 flex flex-wrap items-center justify-between gap-3 rounded-xl border border-slate-200 bg-white px-4 py-2.5 shadow-xs">
          <div className="flex items-center gap-2 text-xs text-slate-600">
            <span className="font-semibold text-slate-900">
              Sheet {currentSheetIndex + 1} of {basketSheets.length}
            </span>
            {isSwitchingSheet && (
              <span className="inline-flex items-center gap-1 rounded-full bg-slate-100 px-2 py-0.5 text-[11px] font-medium text-slate-600">
                <Loader2 className="h-3 w-3 animate-spin text-[#800020]" />
                Loading Sheet #{sheetId}...
              </span>
            )}
          </div>
          <div className="flex items-center gap-2">
            <button
              type="button"
              disabled={!prevSheet}
              onClick={() => prevSheet && onSelectSheet(prevSheet.id)}
              onMouseEnter={() => prevSheet && prefetchSheetDetail(prevSheet.id)}
              className="inline-flex items-center gap-1 rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs font-semibold text-slate-700 hover:bg-slate-50 disabled:cursor-not-allowed disabled:opacity-40"
            >
              <ChevronLeft className="h-3.5 w-3.5" />
              Previous Sheet
            </button>
            <button
              type="button"
              disabled={!nextSheet}
              onClick={() => nextSheet && onSelectSheet(nextSheet.id)}
              onMouseEnter={() => nextSheet && prefetchSheetDetail(nextSheet.id)}
              className="inline-flex items-center gap-1 rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs font-semibold text-slate-700 hover:bg-slate-50 disabled:cursor-not-allowed disabled:opacity-40"
            >
              Next Sheet
              <ChevronRight className="h-3.5 w-3.5" />
            </button>
          </div>
        </div>
      )}
      {error && (
        <div className="mb-4 flex flex-wrap items-center justify-between gap-3 rounded-xl border border-rose-200 bg-rose-50 px-4 py-3 text-sm text-rose-700">
          <div className="flex items-center gap-2">
            <AlertCircle className="h-4 w-4 shrink-0" />
            <span>{error}</span>
          </div>
          <button
            type="button"
            disabled={reEvaluating}
            onClick={handleReEvaluate}
            className="inline-flex items-center gap-1.5 rounded-lg bg-[#800020] px-3 py-1.5 text-xs font-semibold text-white hover:bg-[#66001a] disabled:opacity-60"
          >
            <RefreshCw className="h-3.5 w-3.5" />
            Retry Evaluation
          </button>
        </div>
      )}

      {rubricWarnings.length > 0 && (
        <div className="mb-4 rounded-xl border border-amber-200 bg-amber-50 px-4 py-3 text-sm text-amber-900">
          <p className="font-semibold">Marking Scheme Verification Notice</p>
          <ul className="mt-1 list-disc pl-5 text-xs">
            {rubricWarnings.map((w, i) => (
              <li key={i}>{w}</li>
            ))}
          </ul>
        </div>
      )}

      {/* Score Banner */}
      <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-xs">
        <div className="flex flex-col gap-4 sm:flex-row sm:items-center sm:justify-between">
          <div>
            <div className="flex items-center gap-2">
              <span
                className={`inline-flex items-center gap-1.5 rounded-full px-2.5 py-0.5 text-xs font-semibold capitalize ${
                  isDigitizing
                    ? 'bg-amber-50 text-amber-800 border border-amber-200'
                    : reEvaluating
                    ? 'bg-indigo-50 text-indigo-700 border border-indigo-200'
                    : 'bg-emerald-50 text-emerald-700'
                }`}
              >
                {(isDigitizing || reEvaluating) && <Loader2 className="h-3 w-3 animate-spin" />}
                {isDigitizing ? 'Processing' : reEvaluating ? 'evaluating' : sheet.status}
              </span>
              <span className="font-mono text-xs text-slate-400">Sheet #{sheet.id}</span>
              {sheet.official_total_marks != null && (
                <span className="rounded-full bg-slate-100 px-2.5 py-0.5 text-xs font-medium text-slate-700">
                  Official Exam Max: {sheet.official_total_marks} Marks
                </span>
              )}
            </div>
            <h2 className="mt-2 text-2xl font-bold text-slate-900">
              {sheet.student_name || 'Student Answer Sheet'}
            </h2>
            <p className="text-sm text-slate-500">
              Roll No: <strong>{sheet.roll_number || 'N/A'}</strong> &bull;{' '}
              {answers.length} digitized question(s)
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-4">
            <div className="rounded-2xl border border-[#f3cfd6] bg-[#fbf0f2] px-5 py-3 text-center">
              <p className="text-[11px] font-semibold uppercase tracking-wider text-[#800020]">
                Total AI Score
              </p>
              <p className="text-2xl font-extrabold text-[#4a0013]">
                {sheet.total_awarded_marks}{' '}
                <span className="text-base font-medium">/ {sheet.total_max_marks || officialMax}</span>
              </p>
              <p className="text-xs font-semibold text-[#800020]">{pct}%</p>
            </div>

            <button
              type="button"
              disabled={isDigitizing || reEvaluating}
              onClick={handleDigitize}
              className="inline-flex items-center gap-2 rounded-xl border border-amber-200 bg-amber-50 px-4 py-2.5 text-sm font-semibold text-amber-800 hover:bg-amber-100 disabled:opacity-60"
            >
              {isDigitizing ? (
                <Loader2 className="h-4 w-4 animate-spin text-amber-700" />
              ) : (
                <Sparkles className="h-4 w-4" />
              )}
              {isDigitizing ? 'Digitizing...' : sheet.extracted_data ? 'Re-digitize' : 'Digitize'}
            </button>

            <button
              type="button"
              disabled={reEvaluating || isDigitizing}
              onClick={handleReEvaluate}
              className="inline-flex items-center gap-2 rounded-xl border border-slate-300 bg-white px-4 py-2.5 text-sm font-semibold text-slate-700 hover:bg-slate-50 disabled:opacity-60"
            >
              {reEvaluating ? (
                <Loader2 className="h-4 w-4 animate-spin text-[#800020]" />
              ) : (
                <RefreshCw className="h-4 w-4" />
              )}
              {reEvaluating ? 'Evaluating...' : sheet.status === 'evaluated' || sheet.status === 'reviewed' ? 'Re-evaluate' : 'Evaluate'}
            </button>

            {(sheet.status === 'evaluated' || sheet.status === 'reviewed') && (
              <button
                type="button"
                disabled={publishing || reEvaluating}
                onClick={handleTogglePublish}
                className={`inline-flex items-center gap-2 rounded-xl px-4 py-2.5 text-sm font-semibold transition disabled:opacity-60 ${
                  sheet.is_published
                    ? 'border border-emerald-300 bg-emerald-50 text-emerald-800 hover:bg-emerald-100'
                    : 'bg-[#800020] text-white hover:bg-[#66001a]'
                }`}
              >
                {publishing && <Loader2 className="h-4 w-4 animate-spin" />}
                {sheet.is_published ? 'Released to Student (Unpublish)' : 'Release Results'}
              </button>
            )}
          </div>
        </div>

        {/* Question-wise Score Summary Bar (rolls up sub-questions cleanly into parent Q) */}
        {groupedQuestionSummary.length > 0 && (
          <div className="mt-4 flex flex-wrap items-center gap-2 border-t border-slate-100 pt-3">
            <span className="text-xs font-semibold uppercase tracking-wide text-slate-500">
              Question Summary:
            </span>
            {groupedQuestionSummary.map((grp) => {
              const hasSubs = grp.items.length > 1 || grp.items.some((i) => Boolean(i.sub_question));
              const rolledAwarded = Math.round(grp.items.reduce((acc, i) => acc + Number(i.awarded_marks || 0), 0) * 100) / 100;
              const rolledMax = Math.round(grp.items.reduce((acc, i) => acc + Number(i.max_marks || 0), 0) * 100) / 100;
              if (!hasSubs) {
                const ev = grp.items[0];
                return (
                  <span
                    key={ev.id}
                    className="rounded-lg border border-slate-200 bg-slate-50 px-2.5 py-1 text-xs font-semibold text-slate-800"
                  >
                    Q{ev.question_number}:{' '}
                    <span className="text-[#800020]">
                      {ev.awarded_marks}/{ev.max_marks}
                    </span>
                  </span>
                );
              }
              return (
                <span
                  key={`grp-${grp.question_number}`}
                  className="inline-flex flex-wrap items-center gap-1.5 rounded-lg border border-slate-200 bg-slate-50 px-2.5 py-1 text-xs font-semibold text-slate-800"
                >
                  <span>
                    Q{grp.question_number}:{' '}
                    <span className="text-[#800020]">
                      {rolledAwarded}/{rolledMax}
                    </span>
                  </span>
                  <span className="text-[11px] font-medium text-slate-500">
                    (
                    {grp.items
                      .map((i) => `${i.question_number}(${i.sub_question || ''}): ${i.awarded_marks}/${i.max_marks}`)
                      .join(', ')}
                    )
                  </span>
                </span>
              );
            })}
          </div>
        )}
      </div>

      {/* Side-by-Side Workspace */}
      <div className="mt-6 grid grid-cols-1 gap-6 lg:grid-cols-2">
        {/* LEFT PANE: Digitized Extraction or Original PDF */}
        <div className="flex flex-col rounded-2xl border border-slate-200 bg-white shadow-xs">
          <div className="flex items-center justify-between border-b border-slate-200 px-5 py-3.5">
            <div className="flex items-center gap-2.5">
              <h3 className="text-sm font-bold text-slate-800">Student Submission</h3>
              {isDigitizing && (
                <span className="inline-flex items-center gap-1.5 rounded-full border border-amber-200 bg-amber-50 px-2.5 py-0.5 text-[11px] font-semibold text-amber-800">
                  <span className="h-2 w-2 animate-pulse rounded-full bg-amber-600" />
                  {digitizingLabel || 'Digitizing...'}
                </span>
              )}
            </div>
            <div className="flex rounded-lg bg-slate-100 p-1">
              <button
                type="button"
                onClick={() => setLeftTab('digitized')}
                className={`inline-flex items-center gap-1.5 rounded-md px-3 py-1 text-xs font-semibold transition ${
                  leftTab === 'digitized' ? 'bg-white text-[#800020] shadow-xs' : 'text-slate-600'
                }`}
              >
                <Sparkles className="h-3.5 w-3.5" />
                Digitized Text
              </button>
              <button
                type="button"
                onClick={() => setLeftTab('pdf')}
                className={`inline-flex items-center gap-1.5 rounded-md px-3 py-1 text-xs font-semibold transition ${
                  leftTab === 'pdf' ? 'bg-white text-[#800020] shadow-xs' : 'text-slate-600'
                }`}
              >
                <FileText className="h-3.5 w-3.5" />
                Scanned PDF
              </button>
              <button
                type="button"
                onClick={() => setLeftTab('json')}
                className={`inline-flex items-center gap-1.5 rounded-md px-3 py-1 text-xs font-semibold transition ${
                  leftTab === 'json' ? 'bg-white text-[#800020] shadow-xs' : 'text-slate-600'
                }`}
              >
                <Code className="h-3.5 w-3.5" />
                JSON
              </button>
            </div>
          </div>

          <div className="max-h-[75vh] overflow-y-auto p-5">
            {leftTab === 'digitized' ? (
              answers.length === 0 ? (
                isDigitizing ? (
                  <div className="flex items-center gap-2.5 rounded-xl border border-amber-200 bg-amber-50/70 p-4 text-sm text-amber-900">
                    <Loader2 className="h-4 w-4 animate-spin text-amber-700" />
                    <span>{digitizingLabel || 'Extracting handwritten answers question by question...'}</span>
                  </div>
                ) : (
                  <p className="text-sm text-slate-500">No digitized content available yet.</p>
                )
              ) : (
                <div className="space-y-4">
                  {answers.map((ans, idx) => (
                    <QuestionCard key={ans.question_number ? `${ans.question_number}-${idx}` : idx} answer={ans} />
                  ))}
                </div>
              )
            ) : leftTab === 'json' ? (
              sheet.extracted_data ? (
                <Suspense fallback={<div className="py-8 text-center text-xs text-slate-500">Loading JSON viewer...</div>}>
                  <JSONViewer
                    data={sheet.extracted_data}
                    filename={`sheet_${sheet.id}_extracted.json`}
                  />
                </Suspense>
              ) : (
                <p className="text-sm text-slate-500">No JSON extraction available yet.</p>
              )
            ) : leftTab === 'pdf' ? (
              <div className="h-[68vh] overflow-hidden rounded-xl border border-slate-200">
                <Suspense
                  fallback={
                    <div className="flex h-full items-center justify-center text-sm text-slate-500">
                      <Loader2 className="mr-2 h-4 w-4 animate-spin text-[#800020]" />
                      Loading PDF viewer...
                    </div>
                  }
                >
                  <PDFViewer
                    fileUrl={activePdfUrl}
                    onDownload={activePdfUrl ? handleDownloadPdf : undefined}
                    downloadLabel="Download Answer Sheet"
                    fallbackMessage={getPdfFallbackMessage(sheet?.pdf_url)}
                  />
                </Suspense>
              </div>
            ) : null}
          </div>
        </div>

        {/* RIGHT PANE: Progressive Live Evaluation & Question Results */}
        <div className="flex flex-col rounded-2xl border border-slate-200 bg-white shadow-xs">
          <div className="border-b border-slate-200 px-5 py-3.5">
            <h3 className="flex items-center gap-2 text-sm font-bold text-slate-800">
              <Award className="h-4 w-4 text-[#800020]" />
              Question-by-Question AI Evaluation
            </h3>
          </div>

          <div className="max-h-[75vh] space-y-5 overflow-y-auto p-5">
            {/* LIVE PROGRESSIVE QUESTION EVALUATION PANEL (No raw JSON) */}
            {(reEvaluating || activeJob?.status === 'error') && (
              <div className="rounded-xl border border-[#e7b4bf] bg-[#fff8f9] p-4 shadow-xs">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className={`inline-flex items-center gap-1.5 rounded-full px-2.5 py-0.5 text-xs font-semibold ${phaseBadge.cls}`}>
                      {reEvaluating && <Loader2 className="h-3 w-3 animate-spin" />}
                      {phaseBadge.label}
                    </span>
                    {totalLiveQuestions > 0 && (
                      <span className="text-xs font-semibold text-slate-600">
                        {completedLiveCount} / {totalLiveQuestions} questions
                      </span>
                    )}
                  </div>
                  {streamModel && (
                    <span className="inline-flex items-center gap-1 rounded-full bg-white px-2.5 py-0.5 font-mono text-[11px] font-medium text-slate-700 ring-1 ring-slate-200">
                      <Cpu className="h-3 w-3 text-[#800020]" />
                      {streamModel}
                    </span>
                  )}
                </div>

                {streamStage && (
                  <p className="mt-2 text-xs font-medium text-slate-700">{streamStage}</p>
                )}

                {totalLiveQuestions > 0 && (
                  <div className="mt-2.5">
                    <div className="h-1.5 w-full overflow-hidden rounded-full bg-slate-200">
                      <div
                        className="h-full bg-[#800020] transition-all duration-300"
                        style={{ width: `${progressPct}%` }}
                      />
                    </div>
                    <div className="mt-1 flex items-center justify-between text-[11px] text-slate-600">
                      <span>
                        {currentQLabel ? `Active: Question ${currentQLabel}` : 'Preparing...'}
                      </span>
                      <span className="font-semibold text-[#800020]">
                        Running Total: {activeJob?.runningAwarded || 0} /{' '}
                        {activeJob?.officialExamTotal || activeJob?.runningMax || officialMax}
                      </span>
                    </div>
                  </div>
                )}

                {streamFallback && (
                  <div className="mt-2.5 rounded-lg border border-amber-200 bg-amber-50 px-3 py-2 text-xs text-amber-900">
                    <strong>Fallback Model Activated:</strong> {streamFallback}
                  </div>
                )}

                {/* Progressive Completed Question Results (rendered immediately as each question finishes) */}
                {liveQuestions.length > 0 && (
                  <div className="mt-3 space-y-2.5">
                    {liveQuestions.map((q) => {
                      const qStatus = q.status || 'Evaluated';
                      const isFull = qStatus === 'Full Marks';
                      const badgeCls = getScoreBadgeClasses(q.awarded_marks, q.max_marks);
                      const statusCls = getStatusPillClasses(qStatus);

                      return (
                        <div
                          key={q.question_label}
                          className="rounded-lg border border-slate-200 bg-white p-3"
                        >
                          <div className="flex flex-wrap items-center justify-between gap-2">
                            <div className="flex items-center gap-2">
                              <span className="text-xs font-bold text-slate-900">
                                Question {q.question_label}
                              </span>
                              <span className={`rounded-full px-2 py-0.5 text-[11px] font-semibold ${statusCls}`}>
                                {qStatus}
                              </span>
                            </div>
                            <span className={`rounded-full px-2.5 py-0.5 text-xs font-bold ${badgeCls}`}>
                              {q.awarded_marks} / {q.max_marks}
                            </span>
                          </div>

                          {!isFull && (q.short_feedback || (q.missing_points && q.missing_points.length > 0) || (q.incorrect_points && q.incorrect_points.length > 0)) && (
                            <div className="mt-2 space-y-1 text-xs text-slate-700">
                              {q.missing_points?.length > 0 && (
                                <p>
                                  <strong className="text-rose-700">Missing:</strong>{' '}
                                  {q.missing_points.slice(0, 3).join('; ')}
                                </p>
                              )}
                              {q.incorrect_points?.length > 0 && (
                                <p>
                                  <strong className="text-amber-800">Incorrect:</strong>{' '}
                                  {q.incorrect_points.slice(0, 2).join('; ')}
                                </p>
                              )}
                              {q.short_feedback && (
                                <p className="text-slate-600">{q.short_feedback}</p>
                              )}
                            </div>
                          )}
                        </div>
                      );
                    })}
                  </div>
                )}

                {/* Collapsible Technical Diagnostics (Debug only; zero raw JSON) */}
                {diagnostics.length > 0 && (
                  <details className="mt-3 rounded-lg border border-slate-200 bg-white px-3 py-2 text-xs text-slate-600">
                    <summary className="flex cursor-pointer items-center gap-1.5 font-semibold text-slate-700">
                      <Wrench className="h-3.5 w-3.5 text-slate-500" />
                      Technical Diagnostics ({diagnostics.length})
                    </summary>
                    <ul className="mt-2 space-y-1 border-t border-slate-100 pt-2 font-mono text-[11px] text-slate-600">
                      {diagnostics.map((line, i) => (
                        <li key={i}>{line}</li>
                      ))}
                    </ul>
                  </details>
                )}
              </div>
            )}

            {/* FINAL PERSISTED QUESTION RESULTS */}
            {!reEvaluating && evaluations.length === 0 ? (
              <div className="py-12 text-center text-sm text-slate-500">
                This sheet has not been evaluated yet. Click <strong>Evaluate</strong> above to grade it.
              </div>
            ) : !reEvaluating && (
              evaluations.map((ev) => (
                <TeacherQuestionEvaluationCard
                  key={ev.id}
                  ev={ev}
                  isEditing={editingEvalId === ev.id}
                  overrideMarks={overrideMarks}
                  overrideReason={overrideReason}
                  overrideFeedback={overrideFeedback}
                  savingOverride={savingOverride}
                  onToggleOverride={handleOpenOverride}
                  onOverrideMarksChange={setOverrideMarks}
                  onOverrideReasonChange={setOverrideReason}
                  onOverrideFeedbackChange={setOverrideFeedback}
                  onSaveOverride={handleSaveOverride}
                />
              ))
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
