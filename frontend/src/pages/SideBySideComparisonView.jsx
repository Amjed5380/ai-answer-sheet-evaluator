import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertTriangle,
  ArrowLeft,
  Brain,
  CheckCircle2,
  ChevronLeft,
  ChevronRight,
  Columns2,
  FileText,
  Link2,
  Loader2,
  RefreshCw,
  ShieldAlert,
  Sparkles,
} from 'lucide-react';
import {
  fetchSheetPageImageUrl,
  getSimilarityComparison,
  getSimilarityPapers,
  runAISimilarityInvestigation,
  updateSimilarityReview,
} from '../services/api';

const AI_CLASS_STYLES = {
  likely_similar_source: 'bg-rose-100 text-rose-800 border border-rose-200',
  inconclusive: 'bg-amber-100 text-amber-800 border border-amber-200',
  no_strong_evidence: 'bg-emerald-50 text-emerald-700 border border-emerald-200',
};

const AI_CLASS_LABELS = {
  likely_similar_source: 'Likely Similar Source',
  inconclusive: 'Inconclusive — Manual Verification Recommended',
  no_strong_evidence: 'No Strong Evidence of Copying',
};

function HighlightedText({ text, intervals }) {
  if (!text) {
    return <span className="italic text-slate-400">No text extracted for this question.</span>;
  }
  if (!intervals || intervals.length === 0) {
    return <span className="whitespace-pre-wrap">{text}</span>;
  }

  // Merge overlapping/adjacent highlight intervals safely
  const sorted = [...intervals]
    .filter((iv) => Number.isFinite(iv.start) && Number.isFinite(iv.end) && iv.end > iv.start)
    .sort((a, b) => a.start - b.start);

  const merged = [];
  for (const iv of sorted) {
    const start = Math.max(0, Math.min(iv.start, text.length));
    const end = Math.max(0, Math.min(iv.end, text.length));
    if (end <= start) continue;
    if (merged.length === 0 || start > merged[merged.length - 1].end) {
      merged.push({ start, end, distinctive: Boolean(iv.distinctive) });
    } else {
      merged[merged.length - 1].end = Math.max(merged[merged.length - 1].end, end);
      merged[merged.length - 1].distinctive = merged[merged.length - 1].distinctive || Boolean(iv.distinctive);
    }
  }

  if (merged.length === 0) {
    return <span className="whitespace-pre-wrap">{text}</span>;
  }

  const segments = [];
  let cursor = 0;
  merged.forEach((iv, idx) => {
    if (iv.start > cursor) {
      segments.push(
        <span key={`t-${idx}`} className="whitespace-pre-wrap">
          {text.slice(cursor, iv.start)}
        </span>
      );
    }
    segments.push(
      <mark
        key={`m-${idx}`}
        className={`rounded px-0.5 whitespace-pre-wrap ${
          iv.distinctive ? 'bg-amber-200/90 text-slate-950 font-medium' : 'bg-yellow-100 text-slate-900'
        }`}
        title={iv.distinctive ? 'Distinctive matching passage' : 'Matching phrase'}
      >
        {text.slice(iv.start, iv.end)}
      </mark>
    );
    cursor = iv.end;
  });
  if (cursor < text.length) {
    segments.push(
      <span key="tail" className="whitespace-pre-wrap">
        {text.slice(cursor)}
      </span>
    );
  }
  return <>{segments}</>;
}

function StudentPagePane({
  title,
  rollNumber,
  sheetId,
  pageNo,
  totalPages,
  onPageChange,
  scrollRef,
  onScroll,
  highlightPages = [],
}) {
  const [imgUrl, setImgUrl] = useState(null);
  const [loadingImg, setLoadingImg] = useState(false);
  const [imgErr, setImgErr] = useState('');

  useEffect(() => {
    let cancelled = false;
    let objectUrl = null;
    if (!sheetId || !pageNo) return;
    setLoadingImg(true);
    setImgErr('');
    fetchSheetPageImageUrl(sheetId, pageNo, 180)
      .then((url) => {
        if (cancelled) {
          URL.revokeObjectURL(url);
          return;
        }
        objectUrl = url;
        setImgUrl(url);
      })
      .catch((err) => {
        if (!cancelled) setImgErr(err.message || 'Unable to render page image.');
      })
      .finally(() => {
        if (!cancelled) setLoadingImg(false);
      });

    return () => {
      cancelled = true;
      if (objectUrl) URL.revokeObjectURL(objectUrl);
    };
  }, [sheetId, pageNo]);

  return (
    <div className="flex flex-col overflow-hidden rounded-2xl border border-slate-200 bg-white shadow-xs">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-200 bg-slate-50 px-4 py-3">
        <div>
          <p className="text-sm font-bold text-slate-900">{title}</p>
          <p className="text-xs text-slate-500">
            {rollNumber || `Sheet #${sheetId}`}
            {highlightPages.length > 0 && ` · Selected Q on page(s): ${highlightPages.join(', ')}`}
          </p>
        </div>

        <div className="flex items-center gap-1.5">
          <button
            type="button"
            disabled={pageNo <= 1}
            onClick={() => onPageChange(Math.max(1, pageNo - 1))}
            className="rounded-lg border border-slate-300 bg-white p-1 text-slate-700 hover:bg-slate-100 disabled:opacity-40"
            title="Previous page"
          >
            <ChevronLeft className="h-4 w-4" />
          </button>
          <span className="px-2 text-xs font-semibold text-slate-700">
            Page {pageNo} / {totalPages}
          </span>
          <button
            type="button"
            disabled={pageNo >= totalPages}
            onClick={() => onPageChange(Math.min(totalPages, pageNo + 1))}
            className="rounded-lg border border-slate-300 bg-white p-1 text-slate-700 hover:bg-slate-100 disabled:opacity-40"
            title="Next page"
          >
            <ChevronRight className="h-4 w-4" />
          </button>
        </div>
      </div>

      <div
        ref={scrollRef}
        onScroll={onScroll}
        className="h-[520px] overflow-y-auto bg-slate-100 p-3 flex justify-center items-start"
      >
        {loadingImg ? (
          <div className="flex h-full items-center justify-center text-slate-500">
            <Loader2 className="h-6 w-6 animate-spin text-[#800020]" />
          </div>
        ) : imgErr ? (
          <div className="flex h-full flex-col items-center justify-center p-4 text-center text-xs text-rose-600">
            <AlertTriangle className="mb-1 h-5 w-5" />
            {imgErr}
          </div>
        ) : imgUrl ? (
          <img
            src={imgUrl}
            alt={`${title} Page ${pageNo}`}
            className="w-full max-w-[780px] rounded-lg border border-slate-200 bg-white shadow-sm"
          />
        ) : null}
      </div>
    </div>
  );
}

export default function SideBySideComparisonView({ comparisonId, onBack }) {
  const [detail, setDetail] = useState(null);
  const [papers, setPapers] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');
  const [banner, setBanner] = useState('');

  // Question & PDF page navigation
  const [selectedQLabel, setSelectedQLabel] = useState(null);
  const [pageA, setPageA] = useState(1);
  const [pageB, setPageB] = useState(1);
  const [syncScroll, setSyncScroll] = useState(true);
  const scrollARef = useRef(null);
  const scrollBRef = useRef(null);
  const syncingRef = useRef(false);

  // Manual review form
  const [reviewStatus, setReviewStatus] = useState('unreviewed');
  const [reviewNotes, setReviewNotes] = useState('');
  const [savingReview, setSavingReview] = useState(false);

  // Optional AI investigation state
  const [runningAI, setRunningAI] = useState(false);

  useEffect(() => {
    let active = true;
    setLoading(true);
    setError('');
    Promise.all([
      getSimilarityComparison(comparisonId, { force: true }),
      getSimilarityPapers(comparisonId, { force: true }),
    ])
      .then(([compData, paperData]) => {
        if (!active) return;
        setDetail(compData);
        setPapers(paperData);
        setReviewStatus(compData.review_status || 'unreviewed');
        setReviewNotes(compData.review_notes || '');

        const sortedMatches = [...(compData.question_matches || [])].sort(
          (a, b) => (b.question_score || 0) - (a.question_score || 0)
        );
        const firstQ = sortedMatches[0] || compData.question_matches?.[0];
        if (firstQ) {
          setSelectedQLabel(firstQ.question_label);
          if (firstQ.a_page_numbers?.length) setPageA(firstQ.a_page_numbers[0]);
          if (firstQ.b_page_numbers?.length) setPageB(firstQ.b_page_numbers[0]);
        }
      })
      .catch((err) => {
        if (active) setError(err.message || 'Failed to load side-by-side comparison.');
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, [comparisonId]);

  const handleSelectQuestion = (qm) => {
    setSelectedQLabel(qm.question_label);
    if (qm.a_page_numbers?.length) setPageA(qm.a_page_numbers[0]);
    if (qm.b_page_numbers?.length) setPageB(qm.b_page_numbers[0]);
  };

  const handlePaneScroll = (source) => {
    if (!syncScroll || syncingRef.current) return;
    const src = source === 'A' ? scrollARef.current : scrollBRef.current;
    const dst = source === 'A' ? scrollBRef.current : scrollARef.current;
    if (!src || !dst) return;
    const srcMax = src.scrollHeight - src.clientHeight;
    const dstMax = dst.scrollHeight - dst.clientHeight;
    if (srcMax <= 0 || dstMax <= 0) return;

    syncingRef.current = true;
    const ratio = src.scrollTop / srcMax;
    dst.scrollTop = ratio * dstMax;
    window.requestAnimationFrame(() => {
      syncingRef.current = false;
    });
  };

  const handleSaveReview = async (e) => {
    e.preventDefault();
    setSavingReview(true);
    setError('');
    setBanner('');
    try {
      const updated = await updateSimilarityReview(comparisonId, {
        reviewStatus,
        reviewNotes,
      });
      setDetail((prev) => (prev ? { ...prev, ...updated } : prev));
      setBanner('Teacher review decision saved.');
    } catch (err) {
      setError(err.message || 'Failed to save review status.');
    } finally {
      setSavingReview(false);
    }
  };

  const handleRunAI = async (forceReanalyze = false) => {
    setRunningAI(true);
    setError('');
    setBanner('');
    try {
      const report = await runAISimilarityInvestigation(comparisonId, {
        forceReanalyze,
      });
      setDetail((prev) => (prev ? { ...prev, ai_report: report, has_ai_report: true } : prev));
      setBanner('Independent AI investigation report generated and saved.');
    } catch (err) {
      setError(err.message || 'AI investigation failed.');
    } finally {
      setRunningAI(false);
    }
  };

  const selectedMatch = useMemo(() => {
    if (!detail?.question_matches?.length) return null;
    return (
      detail.question_matches.find((q) => q.question_label === selectedQLabel) ||
      detail.question_matches[0]
    );
  }, [detail, selectedQLabel]);

  const answerTextA = useMemo(() => {
    if (!papers?.sheet_a?.answers || !selectedMatch) return '';
    return (
      papers.sheet_a.answers.find((a) => a.question_label === selectedMatch.question_label)?.rendered_text || ''
    );
  }, [papers, selectedMatch]);

  const answerTextB = useMemo(() => {
    if (!papers?.sheet_b?.answers || !selectedMatch) return '';
    return (
      papers.sheet_b.answers.find((a) => a.question_label === selectedMatch.question_label)?.rendered_text || ''
    );
  }, [papers, selectedMatch]);

  const intervalsA = useMemo(
    () =>
      (selectedMatch?.matching_phrases || []).map((p) => ({
        start: p.a_start,
        end: p.a_end,
        distinctive: p.is_distinctive,
      })),
    [selectedMatch]
  );

  const intervalsB = useMemo(
    () =>
      (selectedMatch?.matching_phrases || []).map((p) => ({
        start: p.b_start,
        end: p.b_end,
        distinctive: p.is_distinctive,
      })),
    [selectedMatch]
  );

  if (loading) {
    return (
      <div className="w-full px-4 py-16 text-center text-slate-500">
        <Loader2 className="mx-auto h-7 w-7 animate-spin text-[#800020]" />
        <p className="mt-2 text-sm">Loading side-by-side answer papers...</p>
      </div>
    );
  }

  if (!detail || !papers) {
    return (
      <div className="w-full px-4 py-10">
        <button
          type="button"
          onClick={onBack}
          className="mb-4 inline-flex items-center gap-1.5 text-sm font-semibold text-slate-600 hover:text-[#800020]"
        >
          <ArrowLeft className="h-4 w-4" /> Back
        </button>
        <div className="rounded-xl border border-rose-200 bg-rose-50 p-4 text-sm text-rose-700">
          {error || 'Comparison not found.'}
        </div>
      </div>
    );
  }

  const aiReport = detail.ai_report;
  const aiData = aiReport?.report_data || null;

  return (
    <div className="w-full space-y-6 px-4 py-6 sm:px-6 lg:px-8">
      {/* Header */}
      <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-xs">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div>
            <button
              type="button"
              onClick={onBack}
              className="mb-2 inline-flex items-center gap-1.5 text-xs font-semibold text-slate-600 hover:text-[#800020]"
            >
              <ArrowLeft className="h-3.5 w-3.5" />
              Back to Similarity Dashboard
            </button>
            <h1 className="flex items-center gap-2 text-xl font-bold text-slate-900">
              <Columns2 className="h-5 w-5 text-[#800020]" />
              {papers.sheet_a.student_name} vs {papers.sheet_b.student_name}
            </h1>
            <p className="mt-1 text-xs text-slate-500">
              Overall Algorithmic Similarity:{' '}
              <strong className="text-slate-900">{Math.round((detail.overall_score || 0) * 100)}%</strong> &middot;{' '}
              Matching Qs: <strong>{detail.matching_question_count}</strong> &middot; Shared Errors:{' '}
              <strong>{detail.shared_mistake_count}</strong>
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-3">
            <button
              type="button"
              onClick={() => setSyncScroll((s) => !s)}
              className={`inline-flex items-center gap-1.5 rounded-xl border px-3 py-2 text-xs font-semibold transition ${
                syncScroll
                  ? 'border-[#800020] bg-[#fbf0f2] text-[#800020]'
                  : 'border-slate-300 bg-white text-slate-700 hover:bg-slate-50'
              }`}
            >
              <Link2 className="h-3.5 w-3.5" />
              Sync Scroll: {syncScroll ? 'ON' : 'OFF'}
            </button>

            <button
              type="button"
              disabled={runningAI}
              onClick={() => handleRunAI(Boolean(aiReport))}
              className="inline-flex items-center gap-1.5 rounded-xl bg-purple-700 px-4 py-2 text-xs font-semibold text-white hover:bg-purple-800 disabled:opacity-60"
            >
              {runningAI ? (
                <Loader2 className="h-4 w-4 animate-spin" />
              ) : aiReport ? (
                <RefreshCw className="h-3.5 w-3.5" />
              ) : (
                <Brain className="h-4 w-4" />
              )}
              {runningAI ? 'Analyzing Independently...' : aiReport ? 'Re-run Analyze with AI' : 'Analyze with AI'}
            </button>
          </div>
        </div>

        {/* Question-wise quick jump bar */}
        {detail.question_matches?.length > 0 && (
          <div className="mt-4 flex flex-wrap items-center gap-2 border-t border-slate-100 pt-4">
            <span className="text-xs font-semibold uppercase tracking-wide text-slate-500">
              Jump to Question:
            </span>
            {detail.question_matches.map((qm) => {
              const active = selectedMatch?.question_label === qm.question_label;
              const qPct = Math.round((qm.question_score || 0) * 100);
              return (
                <button
                  key={qm.question_label}
                  type="button"
                  onClick={() => handleSelectQuestion(qm)}
                  className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-semibold transition ${
                    active
                      ? 'bg-[#800020] text-white shadow-xs'
                      : qPct >= 65
                      ? 'bg-rose-50 text-rose-800 border border-rose-200 hover:bg-rose-100'
                      : qPct >= 35
                      ? 'bg-amber-50 text-amber-800 border border-amber-200 hover:bg-amber-100'
                      : 'bg-slate-100 text-slate-700 hover:bg-slate-200'
                  }`}
                >
                  <span>Q{qm.question_label}</span>
                  <span className="opacity-80">({qPct}%)</span>
                </button>
              );
            })}
          </div>
        )}
      </div>

      {error && (
        <div className="flex items-center gap-2 rounded-xl border border-rose-200 bg-rose-50 px-4 py-3 text-sm text-rose-700">
          <AlertTriangle className="h-4 w-4 shrink-0" />
          <span>{error}</span>
        </div>
      )}

      {banner && (
        <div className="flex items-center gap-2 rounded-xl border border-emerald-200 bg-emerald-50 px-4 py-3 text-sm text-emerald-800">
          <CheckCircle2 className="h-4 w-4 shrink-0" />
          <span>{banner}</span>
        </div>
      )}

      {/* Side-by-Side Original Handwritten PDF Pages */}
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        <StudentPagePane
          title={`Student A: ${papers.sheet_a.student_name}`}
          rollNumber={papers.sheet_a.roll_number}
          sheetId={papers.sheet_a.sheet_id}
          pageNo={pageA}
          totalPages={papers.sheet_a.total_pages || 1}
          onPageChange={setPageA}
          scrollRef={scrollARef}
          onScroll={() => handlePaneScroll('A')}
          highlightPages={selectedMatch?.a_page_numbers || []}
        />
        <StudentPagePane
          title={`Student B: ${papers.sheet_b.student_name}`}
          rollNumber={papers.sheet_b.roll_number}
          sheetId={papers.sheet_b.sheet_id}
          pageNo={pageB}
          totalPages={papers.sheet_b.total_pages || 1}
          onPageChange={setPageB}
          scrollRef={scrollBRef}
          onScroll={() => handlePaneScroll('B')}
          highlightPages={selectedMatch?.b_page_numbers || []}
        />
      </div>

      {/* Selected Question Digitized Answers with Highlighted Matching Passages */}
      {selectedMatch && (
        <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-xs">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-200 pb-4">
            <div>
              <h2 className="flex items-center gap-2 text-base font-bold text-slate-900">
                <FileText className="h-4 w-4 text-[#800020]" />
                Question {selectedMatch.question_label} &mdash; Gemini Digitized Comparison &amp; Highlights
              </h2>
              <p className="mt-0.5 text-xs text-slate-500">
                Question Score: <strong>{Math.round(selectedMatch.question_score * 100)}%</strong> &middot; N-gram:{' '}
                {Math.round(selectedMatch.ngram_score * 100)}% &middot; Jaccard:{' '}
                {Math.round(selectedMatch.jaccard_score * 100)}% &middot; Rare Phrase:{' '}
                {Math.round(selectedMatch.rare_phrase_score * 100)}% &middot; Shared Mistake:{' '}
                {Math.round(selectedMatch.shared_mistake_score * 100)}%
              </p>
            </div>
            <span className="text-[11px] text-slate-500">
              <mark className="rounded bg-amber-200/90 px-1.5 py-0.5 font-medium">Highlighted</mark> = Exact
              matching sequences
            </span>
          </div>

          <div className="mt-4 grid grid-cols-1 gap-4 lg:grid-cols-2">
            <div className="rounded-xl border border-slate-200 bg-slate-50/70 p-4">
              <p className="mb-2 text-xs font-bold uppercase tracking-wide text-slate-600">
                {papers.sheet_a.student_name} (Extracted Text)
              </p>
              <div className="text-sm leading-relaxed text-slate-800">
                <HighlightedText text={answerTextA} intervals={intervalsA} />
              </div>
            </div>
            <div className="rounded-xl border border-slate-200 bg-slate-50/70 p-4">
              <p className="mb-2 text-xs font-bold uppercase tracking-wide text-slate-600">
                {papers.sheet_b.student_name} (Extracted Text)
              </p>
              <div className="text-sm leading-relaxed text-slate-800">
                <HighlightedText text={answerTextB} intervals={intervalsB} />
              </div>
            </div>
          </div>

          {/* Matching Phrases & Shared Unusual Mistakes Evidence */}
          {(selectedMatch.matching_phrases?.length > 0 || selectedMatch.shared_mistakes?.length > 0) && (
            <div className="mt-4 grid grid-cols-1 gap-4 border-t border-slate-100 pt-4 md:grid-cols-2">
              {selectedMatch.matching_phrases?.length > 0 && (
                <div>
                  <p className="text-xs font-bold uppercase tracking-wide text-slate-600">
                    Exact Matching Passages ({selectedMatch.matching_phrases.length})
                  </p>
                  <ul className="mt-2 space-y-1.5 text-xs text-slate-700">
                    {selectedMatch.matching_phrases.slice(0, 6).map((p, idx) => (
                      <li key={idx} className="rounded-lg border border-amber-200 bg-amber-50/60 px-3 py-2">
                        &ldquo;{p.text}&rdquo;{' '}
                        <span className="ml-1 text-[10px] font-semibold text-amber-800">
                          ({p.word_count} words{p.is_distinctive ? ' · distinctive' : ''})
                        </span>
                      </li>
                    ))}
                  </ul>
                </div>
              )}

              {selectedMatch.shared_mistakes?.length > 0 && (
                <div>
                  <p className="text-xs font-bold uppercase tracking-wide text-rose-700">
                    Shared Unusual Mistakes ({selectedMatch.shared_mistakes.length})
                  </p>
                  <ul className="mt-2 space-y-1.5 text-xs text-rose-900">
                    {selectedMatch.shared_mistakes.map((m, idx) => (
                      <li key={idx} className="rounded-lg border border-rose-200 bg-rose-50 px-3 py-2">
                        {m.description}
                      </li>
                    ))}
                  </ul>
                </div>
              )}
            </div>
          )}
        </div>
      )}

      {/* Question-wise Breakdown Table */}
      <div className="overflow-hidden rounded-2xl border border-slate-200 bg-white shadow-xs">
        <div className="border-b border-slate-200 px-6 py-4">
          <h3 className="text-sm font-bold text-slate-900">Question-wise Algorithmic Similarity Breakdown</h3>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="bg-slate-50 font-semibold uppercase tracking-wider text-slate-500">
              <tr>
                <th className="px-6 py-3">Question</th>
                <th className="px-6 py-3">Overall</th>
                <th className="px-6 py-3">N-gram</th>
                <th className="px-6 py-3">Jaccard</th>
                <th className="px-6 py-3">Rare Phrase</th>
                <th className="px-6 py-3">Shared Mistake</th>
                <th className="px-6 py-3">Matches</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {[...detail.question_matches]
                .sort((a, b) => (b.question_score || 0) - (a.question_score || 0))
                .map((qm) => (
                  <tr
                    key={qm.question_label}
                    onClick={() => handleSelectQuestion(qm)}
                    className={`cursor-pointer hover:bg-slate-50 ${
                      selectedMatch?.question_label === qm.question_label ? 'bg-[#fbf0f2]/50' : ''
                    }`}
                  >
                    <td className="px-6 py-3 font-bold text-slate-900">Q{qm.question_label}</td>
                    <td className="px-6 py-3 font-bold text-[#800020]">{Math.round(qm.question_score * 100)}%</td>
                    <td className="px-6 py-3">{Math.round(qm.ngram_score * 100)}%</td>
                    <td className="px-6 py-3">{Math.round(qm.jaccard_score * 100)}%</td>
                    <td className="px-6 py-3">{Math.round(qm.rare_phrase_score * 100)}%</td>
                    <td className="px-6 py-3">{Math.round(qm.shared_mistake_score * 100)}%</td>
                    <td className="px-6 py-3">
                      {qm.matching_phrases?.length || 0} phrase(s), {qm.shared_mistakes?.length || 0} mistake(s)
                    </td>
                  </tr>
                ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* Independent Optional AI Investigation Report */}
      <div className="rounded-2xl border border-purple-200 bg-white p-6 shadow-xs">
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-purple-100 pb-4">
          <div>
            <h2 className="flex items-center gap-2 text-base font-bold text-slate-900">
              <Sparkles className="h-5 w-5 text-purple-700" />
              Independent AI Investigation Report
            </h2>
            <p className="mt-0.5 text-xs text-slate-500">
              Triggered explicitly by teacher. Sends ONLY Student A &amp; Student B&apos;s digitized answers to the
              configured LLM (excludes algorithmic scores, evaluation marks, and prior reports).
            </p>
          </div>
          {!aiReport && (
            <button
              type="button"
              disabled={runningAI}
              onClick={() => handleRunAI(false)}
              className="inline-flex items-center gap-2 rounded-xl bg-purple-700 px-4 py-2 text-xs font-semibold text-white hover:bg-purple-800 disabled:opacity-60"
            >
              {runningAI ? <Loader2 className="h-4 w-4 animate-spin" /> : <Brain className="h-4 w-4" />}
              {runningAI ? 'Running AI Investigation...' : 'Analyze with AI'}
            </button>
          )}
        </div>

        {aiReport && aiData ? (
          <div className="mt-4 space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-amber-200 bg-amber-50/70 px-4 py-3 text-xs text-amber-900">
              <div className="flex items-center gap-2">
                <ShieldAlert className="h-4 w-4 shrink-0 text-amber-700" />
                <span>{aiReport.disclaimer}</span>
              </div>
              {aiReport.model_audit?.model_used && (
                <span className="rounded-md bg-white px-2 py-0.5 text-[11px] font-medium text-slate-600">
                  Model: {aiReport.model_audit.model_used}
                </span>
              )}
            </div>

            <div className="flex flex-wrap items-center gap-3">
              <span
                className={`inline-flex items-center rounded-full px-3 py-1 text-xs font-bold ${
                  AI_CLASS_STYLES[aiReport.classification] || AI_CLASS_STYLES.inconclusive
                }`}
              >
                {AI_CLASS_LABELS[aiReport.classification] || aiReport.classification}
              </span>
              <span className="text-xs font-semibold text-slate-700">
                Evidence Confidence: {Math.round((aiReport.confidence || 0) * 100)}%
              </span>
            </div>

            <div className="rounded-xl bg-slate-50 p-4 text-sm text-slate-800">
              <p className="mb-1 text-xs font-bold uppercase tracking-wide text-slate-500">Executive Summary</p>
              <p>{aiData.executive_summary}</p>
            </div>

            {aiData.common_technical_content_note && (
              <div className="rounded-xl border border-emerald-200 bg-emerald-50/60 p-4 text-xs text-emerald-900">
                <strong>Expected Technical / Textbook Similarity (Not Suspicious): </strong>
                {aiData.common_technical_content_note}
              </div>
            )}

            <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
              <div className="rounded-xl border border-slate-200 p-4">
                <p className="text-xs font-bold uppercase tracking-wide text-slate-600">
                  Notable Similarities / Passages
                </p>
                {aiData.exact_matching_passages?.length > 0 ? (
                  <ul className="mt-2 list-disc space-y-1 pl-4 text-xs text-slate-700">
                    {aiData.exact_matching_passages.map((p, i) => (
                      <li key={i}>{p}</li>
                    ))}
                  </ul>
                ) : (
                  <p className="mt-2 text-xs italic text-slate-400">No verbatim distinctive passages reported.</p>
                )}
              </div>
              <div className="rounded-xl border border-slate-200 p-4">
                <p className="text-xs font-bold uppercase tracking-wide text-slate-600">
                  Differences Indicating Independent Work
                </p>
                {aiData.differences?.length > 0 ? (
                  <ul className="mt-2 list-disc space-y-1 pl-4 text-xs text-slate-700">
                    {aiData.differences.map((d, i) => (
                      <li key={i}>{d}</li>
                    ))}
                  </ul>
                ) : (
                  <p className="mt-2 text-xs italic text-slate-400">No major structural differences noted.</p>
                )}
              </div>
            </div>

            <div className="rounded-xl border border-slate-200 bg-slate-50 p-4 text-xs text-slate-700">
              <p>
                <strong>Final Conclusion:</strong> {aiData.final_conclusion}
              </p>
              <p className="mt-1">
                <strong>Recommendation for Teacher:</strong> {aiData.recommendation_for_teacher}
              </p>
            </div>
          </div>
        ) : (
          <p className="mt-4 text-xs text-slate-500">
            No AI investigation report has been generated for this pair yet. Click <strong>Analyze with AI</strong> above
            when you want a second-stage independent assessment.
          </p>
        )}
      </div>

      {/* Teacher Manual Review Form */}
      <form onSubmit={handleSaveReview} className="rounded-2xl border border-slate-200 bg-white p-6 shadow-xs">
        <h3 className="text-sm font-bold text-slate-900">Teacher Manual Review Status</h3>
        <div className="mt-3 grid grid-cols-1 gap-4 md:grid-cols-3">
          <div>
            <label className="mb-1 block text-xs font-semibold uppercase tracking-wide text-slate-600">
              Decision Status
            </label>
            <select
              value={reviewStatus}
              onChange={(e) => setReviewStatus(e.target.value)}
              className="w-full rounded-xl border border-slate-300 bg-white px-3 py-2 text-sm focus:border-[#800020] focus:outline-none"
            >
              <option value="unreviewed">Unreviewed</option>
              <option value="under_review">Under Review</option>
              <option value="cleared">Cleared (Independent Answers)</option>
              <option value="flagged_confirmed">Flagged for Follow-up</option>
            </select>
          </div>
          <div className="md:col-span-2">
            <label className="mb-1 block text-xs font-semibold uppercase tracking-wide text-slate-600">
              Reviewer Notes (Optional)
            </label>
            <div className="flex flex-col gap-2 sm:flex-row">
              <input
                type="text"
                value={reviewNotes}
                onChange={(e) => setReviewNotes(e.target.value)}
                placeholder="Record visual verification notes after inspecting handwritten PDFs..."
                className="w-full rounded-xl border border-slate-300 px-3 py-2 text-sm focus:border-[#800020] focus:outline-none"
              />
              <button
                type="submit"
                disabled={savingReview}
                className="inline-flex shrink-0 items-center justify-center gap-1.5 rounded-xl bg-[#800020] px-5 py-2 text-sm font-semibold text-white hover:bg-[#66001a] disabled:opacity-60"
              >
                {savingReview && <Loader2 className="h-4 w-4 animate-spin" />}
                Save Review
              </button>
            </div>
          </div>
        </div>
      </form>
    </div>
  );
}
