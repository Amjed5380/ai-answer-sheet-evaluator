import React, { useEffect, useMemo, useState } from 'react';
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
} from 'lucide-react';
import ExamTutorChat from '../components/ExamTutorChat';
import PDFViewer from '../components/PDFViewer';
import StudentQuestionEvaluationCard from '../components/StudentQuestionEvaluationCard';
import { fetchStudentExamPdfBlob, getStudentExamDetail } from '../services/api';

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
  const [exam, setExam] = useState(null);
  const [pdfBlobUrl, setPdfBlobUrl] = useState(null);
  const [pdfError, setPdfError] = useState('');
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');

  // Mobile/stacked tab: 'evaluation' | 'pdf' | 'tutor'
  const [mobileTab, setMobileTab] = useState('evaluation');
  // Desktop right-side mode or tutor drawer: 'evaluation' | 'tutor'
  const [tutorOpen, setTutorOpen] = useState(false);
  const [tutorQuestionLabel, setTutorQuestionLabel] = useState(null);
  const [questionFilter, setQuestionFilter] = useState('');

  useEffect(() => {
    let active = true;
    let createdUrl = null;

    async function load() {
      setLoading(true);
      setError('');
      setPdfError('');
      try {
        const detail = await getStudentExamDetail(sheetId);
        if (active) setExam(detail);

        try {
          const blob = await fetchStudentExamPdfBlob(sheetId, { download: false });
          createdUrl = URL.createObjectURL(blob);
          if (active) setPdfBlobUrl(createdUrl);
        } catch (pdfErr) {
          if (active) setPdfError(pdfErr.message || 'Original PDF is unavailable.');
        }
      } catch (err) {
        if (active) setError(err.message || 'Failed to load examination results.');
      } finally {
        if (active) setLoading(false);
      }
    }

    load();
    return () => {
      active = false;
      if (createdUrl) URL.revokeObjectURL(createdUrl);
    };
  }, [sheetId]);

  const handleDownloadPdf = async () => {
    try {
      const blob = await fetchStudentExamPdfBlob(sheetId, { download: true });
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = `answer_sheet_${sheetId}.pdf`;
      document.body.appendChild(a);
      a.click();
      document.body.removeChild(a);
      URL.revokeObjectURL(url);
    } catch (err) {
      setPdfError(err.message || 'Failed to download answer sheet PDF.');
    }
  };

  const handleAskTutor = (qLabel = null) => {
    setTutorQuestionLabel(qLabel);
    setTutorOpen(true);
    setMobileTab('tutor');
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
      <div className="mx-auto max-w-7xl px-4 py-16 text-center text-slate-500">
        <Loader2 className="mx-auto h-6 w-6 animate-spin text-[#800020]" />
        <p className="mt-2 text-sm">Loading your examination results and answer sheet...</p>
      </div>
    );
  }

  if (!exam) {
    return (
      <div className="mx-auto max-w-7xl px-4 py-10">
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
    <div className="mx-auto max-w-7xl px-4 py-6 sm:px-6">
      {/* Top Navigation */}
      <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
        <button
          type="button"
          onClick={onBack}
          className="inline-flex items-center gap-1.5 text-sm font-medium text-slate-600 hover:text-[#800020]"
        >
          <ArrowLeft className="h-4 w-4" />
          Back to Student Dashboard
        </button>

        <button
          type="button"
          onClick={() => {
            setTutorQuestionLabel(null);
            setTutorOpen((v) => !v);
            if (!tutorOpen) setMobileTab('tutor');
          }}
          className="inline-flex items-center gap-2 rounded-xl bg-[#800020] px-4 py-2 text-xs font-semibold text-white shadow-xs transition hover:bg-[#66001a]"
        >
          <Bot className="h-4 w-4" />
          {tutorOpen ? 'Hide AI Tutor' : 'Open Exam AI Tutor'}
        </button>
      </div>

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

        {/* Question-wise Score Chart */}
        {exam.questions && exam.questions.length > 0 && (
          <div className="mt-5 border-t border-slate-100 pt-4">
            <p className="mb-3 flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wider text-slate-500">
              <BarChart3 className="h-3.5 w-3.5 text-[#800020]" />
              Question-Wise Score Breakdown
            </p>
            <div className="grid grid-cols-2 gap-2.5 sm:grid-cols-3 md:grid-cols-6">
              {exam.questions.map((q) => {
                const qPct =
                  q.max_marks > 0
                    ? Math.min(100, Math.round((q.awarded_marks / q.max_marks) * 100))
                    : 0;
                const barColor =
                  qPct >= 100
                    ? 'bg-emerald-600'
                    : qPct > 0
                    ? 'bg-amber-500'
                    : 'bg-rose-500';
                return (
                  <div
                    key={q.evaluation_id}
                    className="rounded-xl border border-slate-200 bg-slate-50/70 p-2.5 text-xs"
                  >
                    <div className="flex items-center justify-between font-semibold text-slate-800">
                      <span>Q{q.question_label}</span>
                      <span className="text-[#800020]">
                        {q.awarded_marks}/{q.max_marks}
                      </span>
                    </div>
                    <div className="mt-1.5 h-1.5 w-full overflow-hidden rounded-full bg-slate-200">
                      <div className={`h-full ${barColor}`} style={{ width: `${qPct}%` }} />
                    </div>
                  </div>
                );
              })}
            </div>
          </div>
        )}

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
        <button
          type="button"
          onClick={() => {
            setTutorOpen(true);
            setMobileTab('tutor');
          }}
          className={`flex-1 rounded-lg py-2 text-xs font-semibold transition ${
            mobileTab === 'tutor' ? 'bg-[#800020] text-white' : 'text-slate-600'
          }`}
        >
          AI Tutor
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
              {pdfBlobUrl ? (
                <PDFViewer
                  fileUrl={pdfBlobUrl}
                  onDownload={handleDownloadPdf}
                  downloadLabel="Download Answer Sheet"
                />
              ) : (
                <div className="flex h-full flex-col items-center justify-center p-6 text-center text-sm text-slate-500">
                  <FileText className="mb-2 h-8 w-8 text-slate-300" />
                  <p>{pdfError || 'Original PDF preview is unavailable.'}</p>
                </div>
              )}
            </div>
          </div>
        </div>

        {/* RIGHT COLUMN: Question-Wise Evaluation OR AI Tutor */}
        <div
          className={`lg:col-span-7 ${
            mobileTab === 'evaluation' || mobileTab === 'tutor' ? 'block' : 'hidden lg:block'
          }`}
        >
          {/* Desktop switcher between Evaluation & AI Tutor */}
          <div className="mb-4 hidden items-center justify-between rounded-2xl border border-slate-200 bg-white px-4 py-2.5 shadow-xs lg:flex">
            <div className="flex items-center gap-1 rounded-xl bg-slate-100 p-1">
              <button
                type="button"
                onClick={() => setTutorOpen(false)}
                className={`inline-flex items-center gap-1.5 rounded-lg px-3.5 py-1.5 text-xs font-semibold transition ${
                  !tutorOpen ? 'bg-white text-[#800020] shadow-xs' : 'text-slate-600'
                }`}
              >
                <Award className="h-3.5 w-3.5" />
                Question-Wise Evaluation ({exam.questions.length})
              </button>
              <button
                type="button"
                onClick={() => setTutorOpen(true)}
                className={`inline-flex items-center gap-1.5 rounded-lg px-3.5 py-1.5 text-xs font-semibold transition ${
                  tutorOpen ? 'bg-white text-[#800020] shadow-xs' : 'text-slate-600'
                }`}
              >
                <Bot className="h-3.5 w-3.5" />
                Exam AI Tutor
              </button>
            </div>

            {!tutorOpen && (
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
            )}
          </div>

          {/* Tutor View */}
          {(tutorOpen || mobileTab === 'tutor') && (mobileTab !== 'evaluation' || tutorOpen) ? (
            <ExamTutorChat
              sheetId={sheetId}
              examName={exam.exam_name}
              focusedQuestionLabel={tutorQuestionLabel}
              onClearFocusedQuestion={() => setTutorQuestionLabel(null)}
            />
          ) : (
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
          )}
        </div>
      </div>
    </div>
  );
}
