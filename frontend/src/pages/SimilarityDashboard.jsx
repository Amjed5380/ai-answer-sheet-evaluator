import React, { useEffect, useMemo, useState } from 'react';
import {
  AlertTriangle,
  Columns2,
  FileWarning,
  Loader2,
  RefreshCw,
  ShieldAlert,
  Sparkles,
} from 'lucide-react';
import {
  getBasket,
  getBasketSimilarity,
  getCachedApiData,
  runBasketSimilarity,
} from '../services/api';

const RISK_STYLES = {
  high: 'bg-rose-100 text-rose-800 border border-rose-200',
  moderate: 'bg-amber-100 text-amber-800 border border-amber-200',
  low: 'bg-emerald-50 text-emerald-700 border border-emerald-200',
};

const RISK_LABELS = {
  high: 'High Similarity',
  moderate: 'Moderate Similarity',
  low: 'Low Similarity',
};

const REVIEW_BADGES = {
  unreviewed: 'bg-slate-100 text-slate-600',
  under_review: 'bg-indigo-50 text-indigo-700 border border-indigo-200',
  cleared: 'bg-emerald-50 text-emerald-700 border border-emerald-200',
  flagged_confirmed: 'bg-rose-50 text-rose-700 border border-rose-200',
};

const REVIEW_LABELS = {
  unreviewed: 'Unreviewed',
  under_review: 'Under Review',
  cleared: 'Cleared',
  flagged_confirmed: 'Flagged for Review',
};

export default function SimilarityDashboard({ basketId, onBack, onOpenComparison }) {
  const initialBasket = getCachedApiData(`/api/baskets/${basketId}`);
  const initialSim = getCachedApiData(`/api/baskets/${basketId}/similarity`);
  const [basket, setBasket] = useState(initialBasket);
  const [runData, setRunData] = useState(initialSim);
  const [loading, setLoading] = useState(!initialSim);
  const [running, setRunning] = useState(false);
  const [error, setError] = useState('');
  const [filterMode, setFilterMode] = useState('all'); // 'all' | 'flagged' | 'unreviewed'

  const loadOrRun = async ({ forceRecompute = false } = {}) => {
    const hasWarm = Boolean(getCachedApiData(`/api/baskets/${basketId}/similarity`));
    setError('');
    if (forceRecompute) {
      setRunning(true);
    } else if (!hasWarm) {
      setLoading(true);
    }
    try {
      const [bData, existingSim] = await Promise.all([
        getBasket(basketId),
        !forceRecompute ? getBasketSimilarity(basketId) : Promise.resolve(null),
      ]);
      setBasket(bData);

      let simData = existingSim;
      if (!simData || forceRecompute) {
        setRunning(true);
        simData = await runBasketSimilarity(basketId, { forceRecompute });
      }
      setRunData(simData);
    } catch (err) {
      if (!hasWarm) {
        setError(err.message || 'Failed to run answer sheet similarity check.');
      }
    } finally {
      setLoading(false);
      setRunning(false);
    }
  };

  useEffect(() => {
    loadOrRun({ forceRecompute: false });
  }, [basketId]);

  const filteredPairs = useMemo(() => {
    const pairs = runData?.pairs || [];
    if (filterMode === 'flagged') {
      return pairs.filter((p) => p.risk_level === 'high' || p.risk_level === 'moderate');
    }
    if (filterMode === 'unreviewed') {
      return pairs.filter(
        (p) => (p.risk_level === 'high' || p.risk_level === 'moderate') && p.review_status === 'unreviewed'
      );
    }
    return pairs;
  }, [runData, filterMode]);

  const reviewPendingCount = useMemo(() => {
    return (runData?.pairs || []).filter(
      (p) => (p.risk_level === 'high' || p.risk_level === 'moderate') && p.review_status === 'unreviewed'
    ).length;
  }, [runData]);

  return (
    <div className="w-full px-4 py-6 sm:px-6 lg:px-8">
      {/* Header */}
      <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-xs">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div>
            <h1 className="flex items-center gap-2 text-2xl font-bold text-slate-900">
              <Columns2 className="h-6 w-6 text-[#800020]" />
              Answer Sheet Similarity &amp; Copy Detection
            </h1>
            {basket && (
              <p className="mt-1 text-sm text-slate-500">
                Exam: <strong className="text-slate-800">{basket.name}</strong> ({basket.subject}) &middot;{' '}
                Pure algorithmic comparison (N-grams 2/3/5, Jaccard, IDF rare phrases &amp; shared mistakes)
              </p>
            )}
          </div>

          <button
            type="button"
            disabled={loading || running}
            onClick={() => loadOrRun({ forceRecompute: true })}
            className="inline-flex items-center gap-2 rounded-xl bg-[#800020] px-4 py-2 text-sm font-semibold text-white hover:bg-[#66001a] disabled:opacity-60"
          >
            {running ? <Loader2 className="h-4 w-4 animate-spin" /> : <RefreshCw className="h-4 w-4" />}
            {running ? 'Comparing Papers...' : 'Re-run Algorithmic Check'}
          </button>
        </div>

        {/* Non-misconduct notice */}
        <div className="mt-4 flex items-start gap-2.5 rounded-xl border border-amber-200 bg-amber-50/70 px-4 py-3 text-xs text-amber-900">
          <ShieldAlert className="mt-0.5 h-4 w-4 shrink-0 text-amber-700" />
          <span>
            <strong>Important:</strong> High similarity indicates overlapping phrasing or shared unusual errors for{' '}
            <em>teacher verification only</em> — not automated proof of academic misconduct. Always inspect both
            original handwritten PDFs side by side before taking action.
          </span>
        </div>
      </div>

      {error && (
        <div className="mt-4 flex items-center gap-2 rounded-xl border border-rose-200 bg-rose-50 px-4 py-3 text-sm text-rose-700">
          <AlertTriangle className="h-4 w-4 shrink-0" />
          <span>{error}</span>
        </div>
      )}

      {loading ? (
        <div className="mt-8 rounded-2xl border border-slate-200 bg-white py-16 text-center text-slate-500">
          <Loader2 className="mx-auto h-7 w-7 animate-spin text-[#800020]" />
          <p className="mt-3 text-sm font-medium">Computing pairwise question similarity across evaluated papers...</p>
        </div>
      ) : runData ? (
        <div className="mt-6 space-y-6">
          {/* KPI Overview */}
          <div className="grid grid-cols-2 gap-4 lg:grid-cols-4">
            <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-xs">
              <p className="text-xs font-semibold uppercase tracking-wide text-slate-500">Evaluated Papers</p>
              <p className="mt-1 text-2xl font-bold text-slate-900">{runData.eligible_sheet_count}</p>
              <p className="mt-1 text-xs text-slate-500">
                {runData.cached ? 'Loaded cached cohort run' : 'Freshly computed'}
              </p>
            </div>
            <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-xs">
              <p className="text-xs font-semibold uppercase tracking-wide text-slate-500">Pairs Compared</p>
              <p className="mt-1 text-2xl font-bold text-slate-900">{runData.total_pairs}</p>
              <p className="mt-1 text-xs text-slate-500">All unique N(N-1)/2 pairs</p>
            </div>
            <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-xs">
              <p className="text-xs font-semibold uppercase tracking-wide text-slate-500">Flagged Pairs</p>
              <p className="mt-1 text-2xl font-bold text-amber-700">{runData.flagged_pair_count}</p>
              <p className="mt-1 text-xs text-slate-500">Moderate or high overlap</p>
            </div>
            <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-xs">
              <p className="text-xs font-semibold uppercase tracking-wide text-slate-500">Needs Manual Review</p>
              <p className="mt-1 text-2xl font-bold text-[#800020]">{reviewPendingCount}</p>
              <p className="mt-1 text-xs text-slate-500">Flagged pairs still unreviewed</p>
            </div>
          </div>

          {/* Excluded / Incomplete Papers Alert */}
          {runData.ineligible_details && runData.ineligible_details.length > 0 && (
            <div className="rounded-2xl border border-slate-200 bg-slate-50 p-4">
              <h3 className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wide text-slate-700">
                <FileWarning className="h-4 w-4 text-amber-600" />
                {runData.ineligible_details.length} Paper(s) Excluded From Similarity Check
              </h3>
              <ul className="mt-2 space-y-1 text-xs text-slate-600">
                {runData.ineligible_details.map((item) => (
                  <li key={item.sheet_id}>
                    <strong>{item.student_name}</strong> ({item.roll_number || `#${item.sheet_id}`}) &mdash;{' '}
                    {item.reason}
                  </li>
                ))}
              </ul>
            </div>
          )}

          {/* Ranked Comparison List */}
          <div className="overflow-hidden rounded-2xl border border-slate-200 bg-white shadow-xs">
            <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-200 px-6 py-4">
              <h2 className="text-base font-semibold text-slate-900">
                Ranked Student Pair Comparisons ({filteredPairs.length})
              </h2>
              <div className="flex items-center gap-1.5 rounded-xl bg-slate-100 p-1 text-xs">
                {[
                  { id: 'all', label: `All (${runData.pairs.length})` },
                  {
                    id: 'flagged',
                    label: `Flagged (${
                      runData.pairs.filter((p) => p.risk_level === 'high' || p.risk_level === 'moderate').length
                    })`,
                  },
                  { id: 'unreviewed', label: `Needs Review (${reviewPendingCount})` },
                ].map((tab) => (
                  <button
                    key={tab.id}
                    type="button"
                    onClick={() => setFilterMode(tab.id)}
                    className={`rounded-lg px-3 py-1.5 font-semibold transition ${
                      filterMode === tab.id
                        ? 'bg-white text-[#800020] shadow-xs'
                        : 'text-slate-600 hover:text-slate-900'
                    }`}
                  >
                    {tab.label}
                  </button>
                ))}
              </div>
            </div>

            {filteredPairs.length === 0 ? (
              <div className="py-12 text-center text-sm text-slate-500">
                No student pairs match this filter.
              </div>
            ) : (
              <div className="overflow-x-auto">
                <table className="w-full text-left text-sm">
                  <thead className="bg-slate-50 text-xs font-semibold uppercase tracking-wider text-slate-500">
                    <tr>
                      <th className="px-6 py-3">Student A</th>
                      <th className="px-6 py-3">Student B</th>
                      <th className="px-6 py-3">Similarity</th>
                      <th className="px-6 py-3">Matching Qs</th>
                      <th className="px-6 py-3">Phrases</th>
                      <th className="px-6 py-3">Shared Errors</th>
                      <th className="px-6 py-3">Review Status</th>
                      <th className="px-6 py-3 text-right">Action</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100">
                    {filteredPairs.map((pair) => {
                      const pct = Math.round((pair.overall_score || 0) * 100);
                      return (
                        <tr key={pair.id} className="hover:bg-slate-50/70">
                          <td className="px-6 py-4">
                            <p className="font-semibold text-slate-900">{pair.student_a_name}</p>
                            <p className="text-xs text-slate-500">
                              {pair.student_a_roll || `Sheet #${pair.sheet_a_id}`}
                            </p>
                          </td>
                          <td className="px-6 py-4">
                            <p className="font-semibold text-slate-900">{pair.student_b_name}</p>
                            <p className="text-xs text-slate-500">
                              {pair.student_b_roll || `Sheet #${pair.sheet_b_id}`}
                            </p>
                          </td>
                          <td className="px-6 py-4">
                            <div className="flex flex-col gap-1">
                              <span className="text-base font-bold text-slate-900">{pct}%</span>
                              <span
                                className={`inline-flex w-fit items-center rounded-full px-2.5 py-0.5 text-[11px] font-semibold ${
                                  RISK_STYLES[pair.risk_level] || RISK_STYLES.low
                                }`}
                              >
                                {RISK_LABELS[pair.risk_level] || pair.risk_level}
                              </span>
                            </div>
                          </td>
                          <td className="px-6 py-4 font-medium text-slate-700">
                            {pair.matching_question_count}
                          </td>
                          <td className="px-6 py-4 font-medium text-slate-700">
                            {pair.matching_phrase_count}
                          </td>
                          <td className="px-6 py-4 font-medium text-slate-700">
                            {pair.shared_mistake_count}
                          </td>
                          <td className="px-6 py-4">
                            <div className="flex flex-col gap-1">
                              <span
                                className={`inline-flex w-fit items-center rounded-full px-2.5 py-0.5 text-xs font-semibold ${
                                  REVIEW_BADGES[pair.review_status] || REVIEW_BADGES.unreviewed
                                }`}
                              >
                                {REVIEW_LABELS[pair.review_status] || pair.review_status}
                              </span>
                              {pair.has_ai_report && (
                                <span className="inline-flex w-fit items-center gap-1 rounded-full bg-purple-50 px-2 py-0.5 text-[10px] font-semibold text-purple-700">
                                  <Sparkles className="h-2.5 w-2.5" />
                                  AI Report Saved
                                </span>
                              )}
                            </div>
                          </td>
                          <td className="px-6 py-4 text-right">
                            <button
                              type="button"
                              onClick={() => onOpenComparison(pair.id)}
                              className="inline-flex items-center gap-1.5 rounded-xl bg-[#800020] px-3.5 py-2 text-xs font-semibold text-white hover:bg-[#66001a]"
                            >
                              <Columns2 className="h-3.5 w-3.5" />
                              Compare Papers
                            </button>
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
      ) : null}
    </div>
  );
}
