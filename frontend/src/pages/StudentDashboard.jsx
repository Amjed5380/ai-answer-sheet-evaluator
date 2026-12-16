import React, { useEffect, useState } from 'react';
import {
  AlertCircle,
  Award,
  BookOpen,
  Calendar,
  CheckCircle2,
  Clock,
  Eye,
  FileCheck2,
  GraduationCap,
  Loader2,
  Mail,
  RefreshCw,
  TrendingUp,
} from 'lucide-react';
import { getCachedApiData, getStudentDashboard } from '../services/api';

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

function StatusBadge({ resultStatus }) {
  if (resultStatus === 'released') {
    return (
      <span className="inline-flex items-center gap-1 rounded-full border border-emerald-200 bg-emerald-50 px-2.5 py-0.5 text-xs font-semibold text-emerald-700">
        <CheckCircle2 className="h-3.5 w-3.5" />
        Released
      </span>
    );
  }
  if (resultStatus === 'awaiting_release') {
    return (
      <span className="inline-flex items-center gap-1 rounded-full border border-amber-200 bg-amber-50 px-2.5 py-0.5 text-xs font-semibold text-amber-800">
        <Clock className="h-3.5 w-3.5" />
        Awaiting Release
      </span>
    );
  }
  return (
    <span className="inline-flex items-center gap-1 rounded-full border border-slate-200 bg-slate-100 px-2.5 py-0.5 text-xs font-semibold text-slate-600">
      <Clock className="h-3.5 w-3.5" />
      Pending Evaluation
    </span>
  );
}

export default function StudentDashboard({ user, onSelectExam }) {
  const initialDashboard = getCachedApiData('/api/student/dashboard');
  const [dashboard, setDashboard] = useState(initialDashboard);
  const [loading, setLoading] = useState(!initialDashboard);
  const [error, setError] = useState('');

  const loadDashboard = async (force = false) => {
    const hasCache = Boolean(getCachedApiData('/api/student/dashboard'));
    if (!hasCache || force) setLoading(true);
    setError('');
    try {
      const data = await getStudentDashboard({ force });
      setDashboard(data);
    } catch (err) {
      if (!hasCache || force) setError(err.message || 'Failed to load your student dashboard.');
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadDashboard();
  }, []);

  const profile = dashboard?.student || user;
  const summary = dashboard?.summary || {
    total_assigned_exams: 0,
    released_exams_count: 0,
    pending_exams_count: 0,
    average_percentage: null,
    best_percentage: null,
    total_marks_obtained: 0,
    total_max_marks: 0,
  };
  const exams = dashboard?.exams || [];

  return (
    <div className="w-full px-4 py-8 sm:px-6 lg:px-8">
      {/* Student Profile & Welcome Banner */}
      <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-xs">
        <div className="flex flex-col gap-4 sm:flex-row sm:items-center sm:justify-between">
          <div className="flex items-start gap-4">
            <div className="flex h-12 w-12 shrink-0 items-center justify-center rounded-2xl bg-[#fbf0f2] text-[#800020] ring-1 ring-[#f3cfd6]">
              <GraduationCap className="h-6 w-6" />
            </div>
            <div>
              <div className="flex flex-wrap items-center gap-2">
                <h2 className="text-xl font-bold tracking-tight text-slate-900 sm:text-2xl">
                  Welcome, {profile?.name || 'Student'}
                </h2>
                <span className="rounded-full bg-[#fbf0f2] px-2.5 py-0.5 text-[11px] font-semibold uppercase tracking-wider text-[#800020]">
                  Student Portal
                </span>
              </div>
              <div className="mt-1 flex flex-wrap items-center gap-x-4 gap-y-1 text-[13px] text-slate-500">
                {profile?.email && (
                  <span className="inline-flex items-center gap-1.5">
                    <Mail className="h-4 w-4" />
                    {profile.email}
                  </span>
                )}
                {profile?.created_at && (
                  <span className="inline-flex items-center gap-1.5">
                    <Calendar className="h-4 w-4" />
                    Member since {formatDate(profile.created_at)}
                  </span>
                )}
              </div>
            </div>
          </div>

          <button
            type="button"
            onClick={() => loadDashboard(true)}
            disabled={loading}
            className="inline-flex items-center justify-center gap-1.5 rounded-xl border border-slate-300 bg-white px-3.5 py-2 text-[13px] font-semibold text-slate-700 transition hover:bg-slate-50 disabled:opacity-60"
          >
            <RefreshCw className={`h-4 w-4 ${loading ? 'animate-spin' : ''}`} />
            Refresh
          </button>
        </div>

        {/* Overall Academic Performance Summary Bar */}
        {!loading && !error && (
          <div className="mt-5 rounded-xl border border-slate-100 bg-slate-50/80 px-4 py-3 text-[13px] text-slate-600">
            {summary.released_exams_count > 0 ? (
              <div className="flex flex-wrap items-center justify-between gap-2">
                <span>
                  Overall Academic Summary: Across{' '}
                  <strong className="text-slate-900">{summary.released_exams_count}</strong>{' '}
                  released examination{summary.released_exams_count === 1 ? '' : 's'}, you have
                  scored{' '}
                  <strong className="text-[#800020]">
                    {summary.total_marks_obtained} / {summary.total_max_marks}
                  </strong>{' '}
                  marks ({summary.average_percentage}% average).
                </span>
                {summary.best_percentage != null && (
                  <span className="font-semibold text-emerald-700">
                    Highest Score: {summary.best_percentage}%
                  </span>
                )}
              </div>
            ) : (
              <span>
                {summary.total_assigned_exams > 0
                  ? `You have ${summary.total_assigned_exams} examination(s) awaiting evaluation or teacher release.`
                  : 'No examinations have been linked to your account yet.'}
              </span>
            )}
          </div>
        )}
      </div>

      {/* KPI Summary Cards */}
      <div className="mt-6 grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-xs">
          <div className="flex items-center gap-3.5">
            <div className="rounded-xl bg-[#fbf0f2] p-2.5 text-[#800020]">
              <FileCheck2 className="h-5 w-5" />
            </div>
            <div>
              <p className="text-xs font-medium uppercase tracking-wider text-slate-500">
                Released Exams
              </p>
              <p className="text-2xl font-bold text-slate-900">
                {loading ? '—' : summary.released_exams_count}
              </p>
            </div>
          </div>
        </div>

        <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-xs">
          <div className="flex items-center gap-3.5">
            <div className="rounded-xl bg-emerald-50 p-2.5 text-emerald-700">
              <TrendingUp className="h-5 w-5" />
            </div>
            <div>
              <p className="text-xs font-medium uppercase tracking-wider text-slate-500">
                Average Percentage
              </p>
              <p className="text-2xl font-bold text-slate-900">
                {loading
                  ? '—'
                  : summary.average_percentage != null
                  ? `${summary.average_percentage}%`
                  : 'N/A'}
              </p>
            </div>
          </div>
        </div>

        <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-xs">
          <div className="flex items-center gap-3.5">
            <div className="rounded-xl bg-amber-50 p-2.5 text-amber-700">
              <Award className="h-5 w-5" />
            </div>
            <div>
              <p className="text-xs font-medium uppercase tracking-wider text-slate-500">
                Cumulative Marks
              </p>
              <p className="text-2xl font-bold text-slate-900">
                {loading
                  ? '—'
                  : summary.released_exams_count > 0
                  ? `${summary.total_marks_obtained} / ${summary.total_max_marks}`
                  : '—'}
              </p>
            </div>
          </div>
        </div>

        <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-xs">
          <div className="flex items-center gap-3.5">
            <div className="rounded-xl bg-slate-100 p-2.5 text-slate-600">
              <Clock className="h-5 w-5" />
            </div>
            <div>
              <p className="text-xs font-medium uppercase tracking-wider text-slate-500">
                Pending / Unreleased
              </p>
              <p className="text-2xl font-bold text-slate-900">
                {loading ? '—' : summary.pending_exams_count}
              </p>
            </div>
          </div>
        </div>
      </div>

      {/* Error State */}
      {error && (
        <div className="mt-6 flex items-center justify-between gap-4 rounded-xl border border-rose-200 bg-rose-50 px-4 py-3 text-sm text-rose-700">
          <div className="flex items-center gap-2">
            <AlertCircle className="h-4 w-4 shrink-0" />
            <span>{error}</span>
          </div>
          <button
            type="button"
            onClick={() => loadDashboard(true)}
            className="shrink-0 rounded-lg bg-rose-100 px-3 py-1 text-xs font-semibold text-rose-800 hover:bg-rose-200"
          >
            Try Again
          </button>
        </div>
      )}

      {/* Examinations List */}
      <div className="mt-8">
        <div className="mb-4 flex items-center justify-between">
          <h3 className="text-base font-semibold text-slate-900">Your Examinations</h3>
          {!loading && exams.length > 0 && (
            <span className="text-xs text-slate-500">
              Showing {exams.length} examination{exams.length === 1 ? '' : 's'}
            </span>
          )}
        </div>

        {loading ? (
          <div className="flex items-center justify-center rounded-2xl border border-slate-200 bg-white py-16 text-slate-500">
            <Loader2 className="mr-2 h-5 w-5 animate-spin text-[#800020]" />
            Loading your examination records...
          </div>
        ) : exams.length === 0 ? (
          <div className="rounded-2xl border border-dashed border-slate-300 bg-white py-14 text-center">
            <BookOpen className="mx-auto h-10 w-10 text-slate-300" />
            <h4 className="mt-3 text-base font-semibold text-slate-800">No examinations found</h4>
            <p className="mx-auto mt-1 max-w-md text-sm text-slate-500">
              Once your teacher links your answer sheet to your student account and releases the
              results, your examinations will appear here.
            </p>
          </div>
        ) : (
          <div className="overflow-hidden rounded-2xl border border-slate-200 bg-white shadow-xs">
            <div className="overflow-x-auto">
              <table className="w-full text-left text-sm">
                <thead className="bg-slate-50 text-xs font-semibold uppercase tracking-wider text-slate-500">
                  <tr>
                    <th className="px-6 py-3.5">Examination</th>
                    <th className="px-6 py-3.5">Subject</th>
                    <th className="px-6 py-3.5">Date</th>
                    <th className="px-6 py-3.5">Marks</th>
                    <th className="px-6 py-3.5">Percentage</th>
                    <th className="px-6 py-3.5">Status</th>
                    <th className="px-6 py-3.5 text-right">Action</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {exams.map((exam) => (
                    <tr key={exam.sheet_id} className="hover:bg-slate-50/70">
                      <td className="px-6 py-4">
                        <p className="text-[15px] font-semibold text-slate-900">{exam.exam_name}</p>
                        <div className="mt-0.5 flex flex-wrap items-center gap-2 text-xs text-slate-500">
                          {exam.class_name && <span>{exam.class_name}</span>}
                          {exam.roll_number && <span>Roll: {exam.roll_number}</span>}
                          {exam.has_teacher_overrides && exam.is_published && (
                            <span className="rounded bg-blue-50 px-1.5 py-0.5 text-[10px] font-semibold text-blue-700">
                              Teacher Reviewed
                            </span>
                          )}
                        </div>
                      </td>
                      <td className="px-6 py-4">
                        {exam.subject ? (
                          <span className="inline-block rounded-full bg-[#fbf0f2] px-2.5 py-0.5 text-xs font-semibold text-[#800020]">
                            {exam.subject}
                          </span>
                        ) : (
                          <span className="text-slate-400">—</span>
                        )}
                      </td>
                      <td className="px-6 py-4 text-[13px] text-slate-600">
                        {formatDate(exam.published_at || exam.exam_date)}
                      </td>
                      <td className="px-6 py-4 text-[15px] font-semibold text-slate-900">
                        {exam.is_published ? (
                          <span>
                            {exam.marks_obtained}{' '}
                            <span className="font-normal text-slate-500">/ {exam.max_marks}</span>
                          </span>
                        ) : (
                          <span className="text-xs font-normal italic text-slate-400">
                            Withheld until release
                          </span>
                        )}
                      </td>
                      <td className="px-6 py-4">
                        {exam.is_published && exam.percentage != null ? (
                          <div className="flex items-center gap-2">
                            <span className="font-bold text-[#800020]">{exam.percentage}%</span>
                            <div className="hidden h-2 w-16 overflow-hidden rounded-full bg-slate-200 sm:block">
                              <div
                                className="h-full bg-[#800020]"
                                style={{ width: `${Math.min(100, Math.max(0, exam.percentage))}%` }}
                              />
                            </div>
                          </div>
                        ) : (
                          <span className="text-slate-400">—</span>
                        )}
                      </td>
                      <td className="px-6 py-4">
                        <StatusBadge resultStatus={exam.result_status} />
                      </td>
                      <td className="px-6 py-4 text-right">
                        {exam.is_published ? (
                          <button
                            type="button"
                            onClick={() => onSelectExam(exam.sheet_id)}
                            className="inline-flex items-center gap-1.5 rounded-xl bg-[#800020] px-3.5 py-2 text-[13px] font-semibold text-white shadow-xs transition hover:bg-[#66001a]"
                          >
                            <Eye className="h-4 w-4" />
                            View Result
                          </button>
                        ) : (
                          <span className="text-xs text-slate-400">Not released yet</span>
                        )}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
