import React, { useEffect, useState } from 'react';
import {
  AlertCircle,
  BookOpen,
  ChevronRight,
  FileText,
  FolderPlus,
  Layers,
  Loader2,
  Plus,
  Trash2,
  Users,
} from 'lucide-react';
import {
  createBasket,
  deleteBasket,
  getCachedApiData,
  listBaskets,
  prefetchBasketWorkspace,
} from '../services/api';

export default function TeacherDashboard({ onSelectBasket }) {
  const initialBaskets = getCachedApiData('/api/baskets');
  const [baskets, setBaskets] = useState(initialBaskets || []);
  const [loading, setLoading] = useState(!initialBaskets);
  const [error, setError] = useState('');

  // Create form state
  const [showCreateForm, setShowCreateForm] = useState(false);
  const [name, setName] = useState('');
  const [subject, setSubject] = useState('');
  const [className, setClassName] = useState('');
  const [creating, setCreating] = useState(false);

  const loadBaskets = async ({ force = false } = {}) => {
    const hasCache = Boolean(getCachedApiData('/api/baskets'));
    if (!hasCache) setLoading(true);
    setError('');
    try {
      const data = await listBaskets({ force });
      setBaskets(data);
    } catch (err) {
      if (!hasCache) setError(err.message || 'Failed to load exams.');
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadBaskets();
  }, []);

  const handleCreate = async (e) => {
    e.preventDefault();
    setCreating(true);
    setError('');
    try {
      const created = await createBasket({ name, subject, class_name: className });
      setBaskets((prev) => [created, ...prev]);
      setName('');
      setSubject('');
      setClassName('');
      setShowCreateForm(false);
    } catch (err) {
      setError(err.message || 'Failed to create exam.');
    } finally {
      setCreating(false);
    }
  };

  const handleDelete = async (e, basketId, basketName) => {
    e.stopPropagation();
    if (!window.confirm(`Delete exam "${basketName}" and all its reference files & answer sheets?`)) {
      return;
    }
    try {
      await deleteBasket(basketId);
      setBaskets((prev) => prev.filter((b) => b.id !== basketId));
    } catch (err) {
      setError(err.message || 'Failed to delete exam.');
    }
  };

  const totalRefs = baskets.reduce((sum, b) => sum + (b.reference_count || 0), 0);
  const totalSheets = baskets.reduce((sum, b) => sum + (b.sheet_count || 0), 0);

  return (
    <div className="w-full px-4 py-8 sm:px-6 lg:px-8">
      {/* Header Row */}
      <div className="flex flex-col gap-4 sm:flex-row sm:items-center sm:justify-between">
        <div>
          <h2 className="text-2xl font-bold tracking-tight text-slate-900">Teacher Exam Dashboard</h2>
          <p className="mt-1 text-[15px] text-slate-600">
            Create exams, upload marking schemes &amp; notes, and grade handwritten student PDFs.
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2.5">
          <button
            type="button"
            onClick={() => setShowCreateForm((v) => !v)}
            className="inline-flex items-center justify-center gap-2 rounded-xl bg-[#800020] px-4 py-2 text-sm font-semibold text-white shadow-sm transition hover:bg-[#66001a]"
          >
            <Plus className="h-4 w-4" />
            {showCreateForm ? 'Cancel' : 'Create New Exam'}
          </button>
        </div>
      </div>

      {/* Stats Strip */}
      <div className="mt-6 grid grid-cols-1 gap-4 sm:grid-cols-3">
        <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-xs">
          <div className="flex items-center gap-3.5">
            <div className="rounded-xl bg-[#fbf0f2] p-2.5 text-[#800020]">
              <Layers className="h-5 w-5" />
            </div>
            <div>
              <p className="text-xs font-medium uppercase tracking-wider text-slate-500">Total Exams</p>
              <p className="text-2xl font-bold text-slate-900">{baskets.length}</p>
            </div>
          </div>
        </div>
        <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-xs">
          <div className="flex items-center gap-3.5">
            <div className="rounded-xl bg-amber-50 p-2.5 text-amber-700">
              <BookOpen className="h-5 w-5" />
            </div>
            <div>
              <p className="text-xs font-medium uppercase tracking-wider text-slate-500">
                Reference Materials
              </p>
              <p className="text-2xl font-bold text-slate-900">{totalRefs}</p>
            </div>
          </div>
        </div>
        <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-xs">
          <div className="flex items-center gap-3.5">
            <div className="rounded-xl bg-emerald-50 p-2.5 text-emerald-700">
              <Users className="h-5 w-5" />
            </div>
            <div>
              <p className="text-xs font-medium uppercase tracking-wider text-slate-500">
                Answer Sheets
              </p>
              <p className="text-2xl font-bold text-slate-900">{totalSheets}</p>
            </div>
          </div>
        </div>
      </div>

      {error && (
        <div className="mt-6 flex items-center gap-2 rounded-xl border border-rose-200 bg-rose-50 px-4 py-3 text-sm text-rose-700">
          <AlertCircle className="h-4 w-4 shrink-0" />
          <span>{error}</span>
        </div>
      )}

      {/* Create Exam Form */}
      {showCreateForm && (
        <form
          onSubmit={handleCreate}
          className="mt-6 rounded-2xl border border-[#f3cfd6] bg-white p-6 shadow-sm"
        >
          <div className="mb-4 flex items-center gap-2 text-base font-semibold text-slate-900">
            <FolderPlus className="h-5 w-5 text-[#800020]" />
            <span>New Exam Basket</span>
          </div>
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-3">
            <div>
              <label className="mb-1.5 block text-xs font-semibold uppercase tracking-wide text-slate-600">
                Exam Title *
              </label>
              <input
                type="text"
                required
                minLength={2}
                value={name}
                onChange={(e) => setName(e.target.value)}
                placeholder="e.g., Midterm Exam 2026"
                className="w-full rounded-xl border border-slate-300 px-3 py-2 text-sm focus:border-[#800020] focus:outline-none"
              />
            </div>
            <div>
              <label className="mb-1.5 block text-xs font-semibold uppercase tracking-wide text-slate-600">
                Subject *
              </label>
              <input
                type="text"
                required
                minLength={2}
                value={subject}
                onChange={(e) => setSubject(e.target.value)}
                placeholder="e.g., Computer Networks"
                className="w-full rounded-xl border border-slate-300 px-3 py-2 text-sm focus:border-[#800020] focus:outline-none"
              />
            </div>
            <div>
              <label className="mb-1.5 block text-xs font-semibold uppercase tracking-wide text-slate-600">
                Class / Batch
              </label>
              <input
                type="text"
                value={className}
                onChange={(e) => setClassName(e.target.value)}
                placeholder="e.g., CS-3rd Year"
                className="w-full rounded-xl border border-slate-300 px-3 py-2 text-sm focus:border-[#800020] focus:outline-none"
              />
            </div>
          </div>
          <div className="mt-4 flex justify-end gap-2">
            <button
              type="button"
              onClick={() => setShowCreateForm(false)}
              className="rounded-xl border border-slate-300 px-4 py-2 text-sm font-medium text-slate-700 hover:bg-slate-50"
            >
              Cancel
            </button>
            <button
              type="submit"
              disabled={creating}
              className="inline-flex items-center gap-2 rounded-xl bg-[#800020] px-5 py-2 text-sm font-semibold text-white hover:bg-[#66001a] disabled:opacity-60"
            >
              {creating && <Loader2 className="h-4 w-4 animate-spin" />}
              Create Exam
            </button>
          </div>
        </form>
      )}

      {/* Baskets Grid */}
      <div className="mt-8">
        <h3 className="mb-4 text-base font-semibold text-slate-800">Your Exams</h3>
        {loading ? (
          <div className="flex items-center justify-center rounded-2xl border border-slate-200 bg-white py-16 text-slate-500">
            <Loader2 className="mr-2 h-5 w-5 animate-spin text-[#800020]" />
            Loading your exams from PostgreSQL...
          </div>
        ) : baskets.length === 0 ? (
          <div className="rounded-2xl border border-dashed border-slate-300 bg-white py-14 text-center">
            <FileText className="mx-auto h-10 w-10 text-slate-300" />
            <h4 className="mt-3 text-base font-semibold text-slate-800">No exams created yet</h4>
            <p className="mt-1 text-sm text-slate-500">
              Click <strong>Create New Exam</strong> above to upload reference rubrics and student PDFs.
            </p>
          </div>
        ) : (
          <div className="grid grid-cols-1 gap-4 md:grid-cols-2 lg:grid-cols-3">
            {baskets.map((basket) => (
              <div
                key={basket.id}
                onClick={() => onSelectBasket(basket.id)}
                onMouseEnter={() => prefetchBasketWorkspace(basket.id)}
                onFocus={() => prefetchBasketWorkspace(basket.id)}
                className="group cursor-pointer rounded-2xl border border-slate-200 bg-white p-5 shadow-xs transition hover:border-[#800020]/50 hover:shadow-md"
              >
                <div className="flex items-start justify-between gap-2">
                  <div>
                    <span className="inline-block rounded-full bg-[#fbf0f2] px-2.5 py-0.5 text-xs font-semibold text-[#800020]">
                      {basket.subject}
                    </span>
                    <h4 className="mt-2 text-lg font-bold text-slate-900 group-hover:text-[#800020]">
                      {basket.name}
                    </h4>
                    {basket.class_name && (
                      <p className="text-[13px] text-slate-500">Batch: {basket.class_name}</p>
                    )}
                  </div>
                  <button
                    type="button"
                    onClick={(e) => handleDelete(e, basket.id, basket.name)}
                    title="Delete exam"
                    className="rounded-lg p-1.5 text-slate-400 transition hover:bg-rose-50 hover:text-rose-600"
                  >
                    <Trash2 className="h-4 w-4" />
                  </button>
                </div>

                <div className="mt-5 flex items-center justify-between border-t border-slate-100 pt-3.5 text-[13px] text-slate-600">
                  <div className="flex items-center gap-4">
                    <span>
                      <strong className="text-slate-900">{basket.reference_count}</strong> Refs
                    </span>
                    <span>
                      <strong className="text-slate-900">{basket.sheet_count}</strong> Sheets
                    </span>
                  </div>
                  <span className="inline-flex items-center gap-1 font-semibold text-[#800020]">
                    Manage <ChevronRight className="h-4 w-4" />
                  </span>
                </div>
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}
