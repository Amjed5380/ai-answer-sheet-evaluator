import React, { Suspense, lazy, useEffect, useMemo, useState } from 'react';
import {
  AlertCircle,
  ArrowLeft,
  Award,
  BarChart3,
  Bot,
  CheckCircle2,
  FileText,
  Lightbulb,
  Loader2,
  Search,
  ShieldCheck,
  TrendingUp,
  X,
} from 'lucide-react';
import ExamTutorChat from '../components/ExamTutorChat';
import StudentQuestionEvaluationCard from '../components/StudentQuestionEvaluationCard';

const PDFViewer = lazy(() => import('../components/PDFViewer'));
import {
  downloadAnswerSheetPdf,
  fetchStudentExamPdfBlob,
  getCachedApiData,
  getStudentExamDetail,
} from '../services/api';
import { getPdfFallbackMessage, isValidRemotePdfUrl } from '../services/supabaseStorage';

function formatDate(isoStr) {
  if (!isoStr) return '—';
  const d = new Date(isoStr);
  if (Number.isNaN(d.getTime())) return '—';
  return d.toLocaleDateString(undefined, {
    year: 'numeric',
    month: 'short',
    day: 'numeric',
  });
}

export default function StudentResultPage({ sheetId, onBack }) {
  const initialExam = getCachedApiData(`/api/student/exams/${sheetId}`);
  const [exam, setExam] = useState(initialExam);
  const [pdfBlobUrl, setPdfBlobUrl] = useState(null);
  const [pdfError, setPdfError] = useState('');
  const [loading, setLoading] = useState(!initialExam);
  const [error, setError] = useState('');

  // Mobile/stacked tab: 'evaluation' | 'pdf'
  const [mobileTab, setMobileTab] = useState('evaluation');
  // Floating bottom-right ExamBuddy chat drawer
  const [tutorOpen, setTutorOpen] = useState(false);
  const [tutorQuestionLabel, setTutorQuestionLabel] = useState(null);
  const [questionFilter, setQuestionFilter] = useState('');

  useEffect(() => {
    let active = true;
    let createdUrl = null;

    async function load() {
      const cached = getCachedApiData(`/api/student/exams/${sheetId}`);
      if (!cached) setLoading(true);
      setError('');
      setPdfError('');

      let detail = cached || null;
      try {
        detail = await getStudentExamDetail(sheetId);
        if (active) setExam(detail);
      } catch (err) {
        if (active && !cached) setError(err.message || 'Failed to load examination results.');
      } finally {
        if (active) setLoading(false);
      }

      if (active && detail && !isValidRemotePdfUrl(detail.pdf_url)) {
        try {
          const blob = await fetchStudentExamPdfBlob(sheetId, { download: false });
          const url = URL.createObjectURL(blob);
          if (!active) {
            URL.revokeObjectURL(url);
            return;
          }
          createdUrl = url;
          setPdfBlobUrl(url);
        } catch (pdfErr) {
          if (active) setPdfError(pdfErr.message || getPdfFallbackMessage(detail.pdf_url));
        }
      }
    }

    load();
    return () => {
      active = false;
      if (createdUrl) URL.revokeObjectURL(createdUrl);
    };
  }, [sheetId]);

  const remotePdfUrl = isValidRemotePdfUrl(exam?.pdf_url) ? exam.pdf_url : null;
  const activePdfUrl = remotePdfUrl || pdfBlobUrl;

  const handleDownloadPdf = async () => {
    try {
      await downloadAnswerSheetPdf({
        pdfUrl: remotePdfUrl,
        filename: `answer_sheet_${sheetId}.pdf`,
        fetchFallbackBlob: () => fetchStudentExamPdfBlob(sheetId, { download: true }),
      });
    } catch (err) {
      setPdfError(err.message || 'Failed to download answer sheet PDF.');
    }
  };

  const handleAskTutor = (qLabel = null) => {
    setTutorQuestionLabel(qLabel);
    setTutorOpen(true);
  };

  const filteredQuestions = useMemo(() => {
    const questions = exam?.questions || [];
    const q = questionFilter.trim().toLowerCase();
    if (!q) return questions;
    return questions.filter((item) => {
      const lbl = (item.question_label || '').toLowerCase();
      const fb = (item.improvement_feedback || '').toLowerCase();
      const qTxt = (item.question_text || '').toLowerCase();
      return lbl.includes(q) || fb.includes(q) || qTxt.includes(q);
    });
  }, [exam, questionFilter]);

  if (loading) {
    return (
      <div className="w-full px-4 py-16 text-center text-slate-500 sm:px-6 lg:px-8">
        <Loader2 className="mx-auto h-6 w-6 animate-spin text-[#800020]" />
        <p className="mt-2 text-sm">Loading your examination results and answer sheet...</p>
      </div>
    );
  }

  if (!exam) {
    return (
      <div className="w-full px-4 py-10 sm:px-6 lg:px-8">
        <button
          type="button"
          onClick={onBack}
          className="mb-4 inline-flex items-center gap-1.5 text-sm font-medium text-slate-600 hover:text-[#800020]"
        >
          <ArrowLeft className="h-4 w-4" /> Back to Dashboard
        </button>
        <div className="flex items-center gap-2 rounded-xl border border-rose-200 bg-rose-50 p-4 text-sm text-rose-700">
          <AlertCircle className="h-4 w-4 shrink-0" />
          <span>{error || 'Examination result is not available.'}</span>
        </div>
      </div>
    );
  }

  const pct = Math.min(100, Math.max(0, Number(exam.percentage || 0)));

  return (
    <div className="w-full px-4 py-6 pb-24 sm:px-6 lg:px-8">
      {/* Section A: Overall Performance Summary */}
      <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-xs">
        <div className="flex flex-col gap-5 lg:flex-row lg:items-center lg:justify-between">
          <div>
            <div className="flex flex-wrap items-center gap-2">
              {exam.subject && (
                <span className="rounded-full bg-[#fbf0f2] px-2.5 py-0.5 text-xs font-semibold text-[#800020]">
                  {exam.subject}
                </span>
              )}
              {exam.class_name && (
                <span className="rounded-full bg-slate-100 px-2.5 py-0.5 text-xs font-medium text-slate-600">
                  {exam.class_name}
                </span>
              )}
              <span className="rounded-full border border-emerald-200 bg-emerald-50 px-2.5 py-0.5 text-xs font-semibold text-emerald-700">
                Released {formatDate(exam.published_at || exam.exam_date)}
              </span>
              {exam.has_teacher_overrides && (
                <span className="inline-flex items-center gap-1 rounded-full border border-blue-200 bg-blue-50 px-2.5 py-0.5 text-xs font-semibold text-blue-700">
                  <ShieldCheck className="h-3.5 w-3.5" />
                  Includes Teacher Review
                </span>
              )}
            </div>

            <h2 className="mt-2 text-2xl font-bold text-slate-900">{exam.exam_name}</h2>
            <p className="mt-1 text-sm text-slate-500">
              Student: <strong className="text-slate-700">{exam.student_name || 'Student'}</strong>
              {exam.roll_number ? ` • Roll No: ${exam.roll_number}` : ''} &bull;{' '}
              {exam.questions_evaluated} question(s) evaluated
            </p>
          </div>

          {/* Score Summary Cards */}
          <div className="grid grid-cols-3 gap-3">
            <div className="rounded-2xl border border-[#f3cfd6] bg-[#fbf0f2] px-4 py-3 text-center">
              <p className="text-[11px] font-semibold uppercase tracking-wider text-[#800020]">
                Total Marks
              </p>
              <p className="mt-0.5 text-xl font-extrabold text-[#4a0013] sm:text-2xl">
                {exam.total_marks_obtained}
                <span className="text-sm font-medium text-[#800020]"> / {exam.max_marks}</span>
              </p>
            </div>

            <div className="rounded-2xl border border-slate-200 bg-slate-50 px-4 py-3 text-center">
              <p className="text-[11px] font-semibold uppercase tracking-wider text-slate-500">
                Percentage
              </p>
              <p className="mt-0.5 text-xl font-extrabold text-slate-900 sm:text-2xl">
                {exam.percentage}%
              </p>
            </div>

            <div className="rounded-2xl border border-slate-200 bg-slate-50 px-4 py-3 text-center">
              <p className="text-[11px] font-semibold uppercase tracking-wider text-slate-500">
                Evaluated
              </p>
              <p className="mt-0.5 text-xl font-extrabold text-slate-900 sm:text-2xl">
                {exam.questions_evaluated} Qs
              </p>
            </div>
          </div>
        </div>

        {/* Overall Progress Bar */}
        <div className="mt-5">
          <div className="mb-1.5 flex items-center justify-between text-xs text-slate-600">
            <span className="inline-flex items-center gap-1 font-medium">
              <TrendingUp className="h-3.5 w-3.5 text-[#800020]" />
              Overall Score Progress
            </span>
            <span className="font-semibold text-slate-800">{exam.percentage}%</span>
          </div>
          <div className="h-2.5 w-full overflow-hidden rounded-full bg-slate-200">
            <div
              className="h-full rounded-full bg-[#800020] transition-all duration-500"
              style={{ width: `${pct}%` }}
            />
          </div>
        </div>

        {/* Question-wise Score Chart (rolls up sub-questions into parent Q cleanly) */}
        {exam.questions && exam.questions.length > 0 && (() => {
          const grouped = [];
          const byParent = new Map();
          exam.questions.forEach((q) => {
            const pNo = String(q.question_number || '');
            let entry = byParent.get(pNo);
            if (!entry) {
              entry = { question_number: pNo, items: [] };
              byParent.set(pNo, entry);
              grouped.push(entry);
            }
            entry.items.push(q);
          });
          return (
            <div className="mt-5 border-t border-slate-100 pt-4">
              <p className="mb-3 flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wider text-slate-500">
                <BarChart3 className="h-3.5 w-3.5 text-[#800020]" />
                Question-Wise Score Breakdown
              </p>
              <div className="grid grid-cols-2 gap-2.5 sm:grid-cols-3 md:grid-cols-6">
                {grouped.map((grp) => {
                  const hasSubs = grp.items.length > 1 || grp.items.some((i) => Boolean(i.sub_question));
                  const rolledAwarded = Math.round(grp.items.reduce((acc, i) => acc + Number(i.awarded_marks || 0), 0) * 100) / 100;
                  const rolledMax = Math.round(grp.items.reduce((acc, i) => acc + Number(i.max_marks || 0), 0) * 100) / 100;
                  const qPct = rolledMax > 0 ? Math.min(100, Math.round((rolledAwarded / rolledMax) * 100)) : 0;
                  const barColor =
                    qPct >= 100 ? 'bg-emerald-600' : qPct > 0 ? 'bg-amber-500' : 'bg-rose-500';
                  return (
                    <div
                      key={`qgrp-${grp.question_number}`}
                      className="rounded-xl border border-slate-200 bg-slate-50/70 p-2.5 text-xs"
                    >
                      <div className="flex items-center justify-between font-semibold text-slate-800">
                        <span>Q{grp.question_number}</span>
                        <span className="text-[#800020]">
                          {rolledAwarded}/{rolledMax}
                        </span>
                      </div>
                      <div className="mt-1.5 h-1.5 w-full overflow-hidden rounded-full bg-slate-200">
                        <div className={`h-full ${barColor}`} style={{ width: `${qPct}%` }} />
                      </div>
                      {hasSubs && (
                        <p className="mt-1 truncate text-[10px] text-slate-500">
                          {grp.items.map((i) => `${i.question_label}: ${i.awarded_marks}/${i.max_marks}`).join(' · ')}
                        </p>
                      )}
                    </div>
                  );
                })}
              </div>
            </div>
          );
        })()}

        {/* Overall Strengths & Areas Requiring Improvement */}
        <div className="mt-5 grid grid-cols-1 gap-4 border-t border-slate-100 pt-4 md:grid-cols-2">
          <div className="rounded-xl border border-emerald-200 bg-emerald-50/50 p-4 text-xs">
            <p className="mb-2 flex items-center gap-1.5 font-bold text-emerald-800">
              <CheckCircle2 className="h-4 w-4" />
              Overall Strengths
            </p>
            {exam.overall_strengths && exam.overall_strengths.length > 0 ? (
              <ul className="list-disc space-y-1 pl-4 text-emerald-950">
                {exam.overall_strengths.map((s, idx) => (
                  <li key={idx}>{s}</li>
                ))}
              </ul>
            ) : (
              <p className="italic text-emerald-800/80">
                No specific strength highlights recorded yet.
              </p>
            )}
          </div>

          <div className="rounded-xl border border-amber-200 bg-amber-50/50 p-4 text-xs">
            <p className="mb-2 flex items-center gap-1.5 font-bold text-amber-900">
              <Lightbulb className="h-4 w-4" />
              Overall Areas Requiring Improvement
            </p>
            {exam.overall_improvements && exam.overall_improvements.length > 0 ? (
              <ul className="list-disc space-y-1 pl-4 text-amber-950">
                {exam.overall_improvements.map((imp, idx) => (
                  <li key={idx}>{imp}</li>
                ))}
              </ul>
            ) : (
              <p className="italic text-amber-900/80">
                No major improvement areas flagged across evaluated questions.
              </p>
            )}
          </div>
        </div>
      </div>

      {/* Responsive Mobile Tab Bar (hidden on lg+) */}
      <div className="mt-6 flex rounded-xl border border-slate-200 bg-white p-1 lg:hidden">
        <button
          type="button"
          onClick={() => setMobileTab('evaluation')}
          className={`flex-1 rounded-lg py-2 text-xs font-semibold transition ${
            mobileTab === 'evaluation' ? 'bg-[#800020] text-white' : 'text-slate-600'
          }`}
        >
          Question Evaluation
        </button>
        <button
          type="button"
          onClick={() => setMobileTab('pdf')}
          className={`flex-1 rounded-lg py-2 text-xs font-semibold transition ${
            mobileTab === 'pdf' ? 'bg-[#800020] text-white' : 'text-slate-600'
          }`}
        >
          Original PDF
        </button>
      </div>

      {/* Main Side-by-Side Workspace (Desktop: PDF Left + Evaluation/Tutor Right) */}
      <div className="mt-6 grid grid-cols-1 gap-6 lg:grid-cols-12">
        {/* LEFT COLUMN: Original Handwritten Answer Sheet PDF */}
        <div
          className={`lg:col-span-5 ${
            mobileTab === 'pdf' ? 'block' : 'hidden lg:block'
          }`}
        >
          <div className="flex h-[78vh] flex-col overflow-hidden rounded-2xl border border-slate-200 bg-white shadow-xs">
            <div className="flex items-center justify-between border-b border-slate-200 px-5 py-3.5">
              <h3 className="flex items-center gap-2 text-sm font-bold text-slate-800">
                <FileText className="h-4 w-4 text-[#800020]" />
                Original Answer Sheet PDF
              </h3>
            </div>
            <div className="flex-1 overflow-hidden">
              {activePdfUrl ? (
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
                    onDownload={handleDownloadPdf}
                    downloadLabel="Download Answer Sheet"
                  />
                </Suspense>
              ) : (
                <div className="flex h-full flex-col items-center justify-center p-6 text-center text-sm text-slate-500">
                  <FileText className="mb-2 h-8 w-8 text-slate-300" />
                  <p>{pdfError || getPdfFallbackMessage(exam?.pdf_url)}</p>
                </div>
              )}
            </div>
          </div>
        </div>

        {/* RIGHT COLUMN: Question-Wise Evaluation */}
        <div
          className={`lg:col-span-7 ${
            mobileTab === 'evaluation' ? 'block' : 'hidden lg:block'
          }`}
        >
          {/* Desktop Evaluation Header & Filter */}
          <div className="mb-4 hidden items-center justify-between rounded-2xl border border-slate-200 bg-white px-4 py-2.5 shadow-xs lg:flex">
            <div className="inline-flex items-center gap-1.5 px-1.5 py-1 text-xs font-semibold text-[#800020]">
              <Award className="h-3.5 w-3.5" />
              Question-Wise Evaluation ({exam.questions.length})
            </div>

            <div className="relative w-56">
              <Search className="pointer-events-none absolute left-2.5 top-2 h-3.5 w-3.5 text-slate-400" />
              <input
                type="text"
                value={questionFilter}
                onChange={(e) => setQuestionFilter(e.target.value)}
                placeholder="Filter question or feedback..."
                className="w-full rounded-lg border border-slate-200 py-1.5 pl-8 pr-2.5 text-xs focus:border-[#800020] focus:outline-none"
              />
            </div>
          </div>

          <div className="space-y-4">
            {filteredQuestions.length === 0 ? (
              <div className="rounded-2xl border border-slate-200 bg-white p-8 text-center text-sm text-slate-500">
                No questions matched your filter.
              </div>
            ) : (
              filteredQuestions.map((q) => (
                <StudentQuestionEvaluationCard
                  key={q.evaluation_id}
                  question={q}
                  onAskTutor={handleAskTutor}
                />
              ))
            )}
          </div>
        </div>
      </div>

      {/* Bottom-Right Floating ExamBuddy Chatbot */}
      <div className="fixed bottom-6 right-6 z-50 flex flex-col items-end gap-3">
        {tutorOpen && (
          <div className="w-[calc(100vw-2rem)] sm:w-[560px] md:w-[620px] lg:w-[660px]">
            <ExamTutorChat
              sheetId={sheetId}
              examName={exam.exam_name}
              focusedQuestionLabel={tutorQuestionLabel}
              onClearFocusedQuestion={() => setTutorQuestionLabel(null)}
              onClose={() => setTutorOpen(false)}
              isFloating
            />
          </div>
        )}

        <button
          type="button"
          onClick={() => {
            if (!tutorOpen) setTutorQuestionLabel(null);
            setTutorOpen((v) => !v);
          }}
          title={tutorOpen ? 'Close ExamBuddy' : 'Open ExamBuddy'}
          aria-label={tutorOpen ? 'Close ExamBuddy' : 'Open ExamBuddy'}
          className="flex h-20 w-20 flex-col items-center justify-center rounded-full bg-[#800020] text-white shadow-xl ring-4 ring-[#800020]/15 transition hover:scale-105 hover:bg-[#66001a] focus:outline-none focus:ring-[#800020]/30"
        >
          {tutorOpen ? (
            <X className="h-7 w-7" />
          ) : (
            <>
              <span className="relative inline-flex items-center justify-center">
                <Bot className="h-7 w-7" />
                <span className="absolute -right-1.5 -top-1 flex h-3.5 w-3.5 items-center justify-center">
                  <span className="absolute inline-flex h-full w-full animate-ping rounded-full bg-emerald-400 opacity-75" />
                  <span className="relative inline-flex h-3 w-3 rounded-full bg-emerald-400 shadow-[0_0_8px_2px_rgba(52,211,153,0.9)] ring-2 ring-[#800020]" />
                </span>
              </span>
              <span className="mt-1 text-[11px] font-bold leading-none tracking-tight">
                ExamBuddy
              </span>
            </>
          )}
        </button>
      </div>
    </div>
  );
}
