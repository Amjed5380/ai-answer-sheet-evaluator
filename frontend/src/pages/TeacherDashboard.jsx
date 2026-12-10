import React, { useEffect, useState } from 'react';
import {
  AlertCircle,
  BookOpen,
  Check,
  ChevronRight,
  Copy,
  FileText,
  FolderPlus,
  KeyRound,
  Layers,
  Loader2,
  Plus,
  ShieldCheck,
  Trash2,
  Users,
} from 'lucide-react';
import {
  createBasket,
  createTeacherAccessCode,
  deleteBasket,
  deleteTeacherAccessCode,
  listBaskets,
  listTeacherAccessCodes,
} from '../services/api';

export default function TeacherDashboard({ onSelectBasket }) {
  const [baskets, setBaskets] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');

  // Create form state
  const [showCreateForm, setShowCreateForm] = useState(false);
  const [name, setName] = useState('');
  const [subject, setSubject] = useState('');
  const [className, setClassName] = useState('');
  const [creating, setCreating] = useState(false);

  // Teacher Unique IDs management state
  const [showTeacherIds, setShowTeacherIds] = useState(false);
  const [teacherCodes, setTeacherCodes] = useState([]);
  const [loadingCodes, setLoadingCodes] = useState(false);
  const [customTeacherCode, setCustomTeacherCode] = useState('');
  const [teacherCodeLabel, setTeacherCodeLabel] = useState('');
  const [creatingCode, setCreatingCode] = useState(false);
  const [copiedCodeId, setCopiedCodeId] = useState(null);

  const loadBaskets = async () => {
    setLoading(true);
    setError('');
    try {
      const data = await listBaskets();
      setBaskets(data);
    } catch (err) {
      setError(err.message || 'Failed to load exams.');
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadBaskets();
  }, []);

  const loadTeacherCodes = async () => {
    setLoadingCodes(true);
    try {
      const data = await listTeacherAccessCodes();
      setTeacherCodes(data);
    } catch (err) {
      setError(err.message || 'Failed to load Teacher Unique IDs.');
    } finally {
      setLoadingCodes(false);
    }
  };

  const handleToggleTeacherIds = () => {
    const next = !showTeacherIds;
    setShowTeacherIds(next);
    if (next) {
      loadTeacherCodes();
    }
  };

  const handleCreateTeacherCode = async (e) => {
    e.preventDefault();
    setCreatingCode(true);
    setError('');
    try {
      const created = await createTeacherAccessCode({
        code: customTeacherCode,
        label: teacherCodeLabel,
      });
      setTeacherCodes((prev) => [created, ...prev]);
      setCustomTeacherCode('');
      setTeacherCodeLabel('');
    } catch (err) {
      setError(err.message || 'Failed to create Teacher Unique ID.');
    } finally {
      setCreatingCode(false);
    }
  };

  const handleDeleteTeacherCode = async (codeObj) => {
    try {
      await deleteTeacherAccessCode(codeObj.id);
      setTeacherCodes((prev) => prev.filter((c) => c.id !== codeObj.id));
    } catch (err) {
      setError(err.message || 'Failed to revoke Teacher Unique ID.');
    }
  };

  const handleCopyCode = async (codeObj) => {
    try {
      await navigator.clipboard.writeText(codeObj.code);
      setCopiedCodeId(codeObj.id);
      setTimeout(() => setCopiedCodeId(null), 1500);
    } catch {
      // ignore clipboard errors
    }
  };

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
    <div className="mx-auto max-w-7xl px-4 py-8 sm:px-6">
      {/* Header Row */}
      <div className="flex flex-col gap-4 sm:flex-row sm:items-center sm:justify-between">
        <div>
          <h2 className="text-2xl font-bold tracking-tight text-slate-900">Teacher Exam Dashboard</h2>
          <p className="mt-1 text-sm text-slate-600">
            Create exams, upload marking schemes &amp; notes, and grade handwritten student PDFs.
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2.5">
          <button
            type="button"
            onClick={handleToggleTeacherIds}
            className="inline-flex items-center justify-center gap-2 rounded-xl border border-slate-300 bg-white px-4 py-2.5 text-sm font-semibold text-slate-700 shadow-xs transition hover:bg-slate-50"
          >
            <KeyRound className="h-4 w-4 text-[#800020]" />
            {showTeacherIds ? 'Hide Teacher IDs' : 'Manage Teacher IDs'}
          </button>
          <button
            type="button"
            onClick={() => setShowCreateForm((v) => !v)}
            className="inline-flex items-center justify-center gap-2 rounded-xl bg-[#800020] px-4 py-2.5 text-sm font-semibold text-white shadow-sm transition hover:bg-[#66001a]"
          >
            <Plus className="h-4 w-4" />
            {showCreateForm ? 'Cancel' : 'Create New Exam'}
          </button>
        </div>
      </div>

      {/* Stats Strip */}
      <div className="mt-6 grid grid-cols-1 gap-4 sm:grid-cols-3">
        <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-xs">
          <div className="flex items-center gap-3">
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
          <div className="flex items-center gap-3">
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
          <div className="flex items-center gap-3">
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

      {/* Teacher Unique IDs Management Panel */}
      {showTeacherIds && (
        <div className="mt-6 rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-100 pb-4">
            <div className="flex items-center gap-2">
              <ShieldCheck className="h-5 w-5 text-[#800020]" />
              <div>
                <h3 className="text-base font-semibold text-slate-900">
                  Unified Teacher Registration Code
                </h3>
                <p className="text-xs text-slate-500">
                  Teachers must enter an active code from this database table when creating a Teacher account. Students cannot register as teachers without it.
                </p>
              </div>
            </div>
          </div>

          <form onSubmit={handleCreateTeacherCode} className="mt-4 grid grid-cols-1 gap-3 sm:grid-cols-3">
            <div>
              <label className="mb-1 block text-xs font-semibold uppercase tracking-wide text-slate-600">
                Custom Teacher ID (optional)
              </label>
              <input
                type="text"
                minLength={4}
                maxLength={64}
                value={customTeacherCode}
                onChange={(e) => setCustomTeacherCode(e.target.value.toUpperCase())}
                placeholder="Leave blank to auto-generate"
                className="w-full rounded-xl border border-slate-300 px-3 py-2 font-mono text-sm uppercase focus:border-[#800020] focus:outline-none"
              />
            </div>
            <div>
              <label className="mb-1 block text-xs font-semibold uppercase tracking-wide text-slate-600">
                Label / Faculty Name (optional)
              </label>
              <input
                type="text"
                maxLength={255}
                value={teacherCodeLabel}
                onChange={(e) => setTeacherCodeLabel(e.target.value)}
                placeholder="e.g., Prof. Nair - Java"
                className="w-full rounded-xl border border-slate-300 px-3 py-2 text-sm focus:border-[#800020] focus:outline-none"
              />
            </div>
            <div className="flex items-end">
              <button
                type="submit"
                disabled={creatingCode}
                className="inline-flex w-full items-center justify-center gap-2 rounded-xl bg-[#800020] px-4 py-2 text-sm font-semibold text-white transition hover:bg-[#66001a] disabled:opacity-60"
              >
                {creatingCode ? <Loader2 className="h-4 w-4 animate-spin" /> : <Plus className="h-4 w-4" />}
                Generate Teacher ID
              </button>
            </div>
          </form>

          <div className="mt-4 overflow-hidden rounded-xl border border-slate-200">
            {loadingCodes ? (
              <div className="flex items-center justify-center py-6 text-xs text-slate-500">
                <Loader2 className="mr-2 h-4 w-4 animate-spin text-[#800020]" />
                Loading Teacher Unique IDs...
              </div>
            ) : teacherCodes.length === 0 ? (
              <div className="py-6 text-center text-xs text-slate-500">
                No Teacher Unique IDs generated yet.
              </div>
            ) : (
              <table className="w-full text-left text-xs">
                <thead className="bg-slate-50 font-semibold uppercase tracking-wider text-slate-500">
                  <tr>
                    <th className="px-4 py-2.5">Teacher Unique ID</th>
                    <th className="px-4 py-2.5">Label</th>
                    <th className="px-4 py-2.5">Status</th>
                    <th className="px-4 py-2.5 text-right">Actions</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {teacherCodes.map((item) => (
                    <tr key={item.id}>
                      <td className="px-4 py-2.5 font-mono font-semibold text-slate-900">
                        {item.code}
                      </td>
                      <td className="px-4 py-2.5 text-slate-600">{item.label || '—'}</td>
                      <td className="px-4 py-2.5">
                        {!item.is_used ? (
                          <span className="inline-flex rounded-full border border-emerald-200 bg-emerald-50 px-2 py-0.5 text-[11px] font-semibold text-emerald-700">
                            Active (Reusable)
                          </span>
                        ) : (
                          <span className="inline-flex rounded-full border border-slate-200 bg-slate-100 px-2 py-0.5 text-[11px] font-semibold text-slate-600">
                            Archived
                          </span>
                        )}
                      </td>
                      <td className="px-4 py-2.5 text-right">
                        <div className="inline-flex items-center gap-2">
                          <button
                            type="button"
                            onClick={() => handleCopyCode(item)}
                            className="inline-flex items-center gap-1 rounded-lg border border-slate-200 px-2 py-1 text-[11px] font-medium text-slate-600 hover:bg-slate-50"
                          >
                            {copiedCodeId === item.id ? (
                              <>
                                <Check className="h-3 w-3 text-emerald-600" />
                                Copied
                              </>
                            ) : (
                              <>
                                <Copy className="h-3 w-3" />
                                Copy
                              </>
                            )}
                          </button>
                          <button
                            type="button"
                            onClick={() => handleDeleteTeacherCode(item)}
                            title="Remove Teacher Code"
                            className="inline-flex items-center gap-1 rounded-lg border border-rose-200 px-2 py-1 text-[11px] font-medium text-rose-700 hover:bg-rose-50"
                          >
                            <Trash2 className="h-3 w-3" />
                            Remove
                          </button>
                        </div>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            )}
          </div>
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
                      <p className="text-xs text-slate-500">Batch: {basket.class_name}</p>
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

                <div className="mt-5 flex items-center justify-between border-t border-slate-100 pt-3.5 text-xs text-slate-600">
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
