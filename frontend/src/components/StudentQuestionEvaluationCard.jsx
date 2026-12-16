import React, { memo } from 'react';
import {
  AlertTriangle,
  Bot,
  CheckCircle2,
  ChevronDown,
  HelpCircle,
  Lightbulb,
  MessageSquarePlus,
  MinusCircle,
  ShieldCheck,
  XCircle,
} from 'lucide-react';
import QuestionCard from './QuestionCard';

function getScoreBadgeClasses(awarded, maxMarks) {
  if (maxMarks > 0 && awarded >= maxMarks) return 'bg-emerald-600 text-white';
  if (awarded > 0) return 'bg-amber-500 text-white';
  return 'bg-rose-600 text-white';
}

function getStatusPillClasses(evalStatus) {
  if (evalStatus === 'Full Marks') return 'border-emerald-200 bg-emerald-50 text-emerald-700';
  if (evalStatus === 'Partial Marks') return 'border-amber-200 bg-amber-50 text-amber-800';
  return 'border-rose-200 bg-rose-50 text-rose-700';
}

const StudentQuestionEvaluationCard = memo(function StudentQuestionEvaluationCard({ question, onAskTutor }) {
  const {
    question_label,
    question_text,
    digitized_answer,
    max_marks,
    awarded_marks,
    marks_deducted,
    is_overridden,
    override_info,
    evaluation_status,
    categories = [],
    step_breakdown = [],
    correct_points = [],
    incorrect_points = [],
    missing_concepts = [],
    deduction_reasons = [],
    areas_to_improve = [],
    improvement_feedback,
  } = question;

  const isFullMarks = max_marks > 0 && awarded_marks >= max_marks;
  const badgeCls = getScoreBadgeClasses(awarded_marks, max_marks);
  const statusPillCls = getStatusPillClasses(evaluation_status);

  return (
    <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-xs">
      {/* Header Row */}
      <div className="flex flex-wrap items-start justify-between gap-3 border-b border-slate-100 pb-3.5">
        <div>
          <div className="flex flex-wrap items-center gap-2">
            <h4 className="text-base font-bold text-slate-900">
              Question {question_label}
            </h4>
            <span className={`inline-flex items-center gap-1 rounded-full border px-2.5 py-0.5 text-xs font-semibold ${statusPillCls}`}>
              {isFullMarks && <CheckCircle2 className="h-3.5 w-3.5" />}
              {evaluation_status}
            </span>
            {is_overridden && (
              <span className="inline-flex items-center gap-1 rounded-full border border-blue-200 bg-blue-50 px-2.5 py-0.5 text-xs font-semibold text-blue-700">
                <ShieldCheck className="h-3.5 w-3.5" />
                Teacher Reviewed
              </span>
            )}
          </div>
          {question_text ? (
            <p className="mt-1.5 text-xs font-medium text-slate-600">{question_text}</p>
          ) : (
            <p className="mt-1 text-[11px] italic text-slate-400">
              Question text not separately stored in rubric metadata.
            </p>
          )}
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <div className="flex items-center gap-1.5 rounded-xl border border-slate-200 bg-slate-50 px-3 py-1.5 text-xs">
            <span className="text-slate-500">Awarded:</span>
            <span className={`rounded-full px-2.5 py-0.5 font-bold ${badgeCls}`}>
              {awarded_marks} / {max_marks}
            </span>
            {marks_deducted > 0 && (
              <span className="ml-1 inline-flex items-center gap-0.5 font-semibold text-rose-700">
                <MinusCircle className="h-3 w-3" />
                {marks_deducted} deducted
              </span>
            )}
          </div>

          {onAskTutor && (
            <button
              type="button"
              onClick={() => onAskTutor(question_label)}
              className="inline-flex items-center gap-1.5 rounded-xl border border-[#e7b4bf] bg-[#fbf0f2] px-3 py-1.5 text-xs font-semibold text-[#800020] transition hover:bg-[#f5dce1]"
            >
              <Bot className="h-3.5 w-3.5" />
              Ask ExamBuddy
            </button>
          )}
        </div>
      </div>

      {/* Teacher Override Notice */}
      {is_overridden && override_info && (
        <div className="mt-3 rounded-xl border border-blue-200 bg-blue-50/70 px-3.5 py-2.5 text-xs text-blue-950">
          <p className="font-semibold">
            Teacher-Approved Marks: {override_info.overridden_marks} / {max_marks}{' '}
            <span className="font-normal text-blue-800">
              (Original AI score: {override_info.original_marks})
            </span>
          </p>
          {override_info.reason && (
            <p className="mt-1 text-blue-900">
              <strong>Review Reason:</strong> {override_info.reason}
            </p>
          )}
          {override_info.teacher_feedback && (
            <p className="mt-1 text-blue-900">
              <strong>Teacher Feedback:</strong> {override_info.teacher_feedback}
            </p>
          )}
        </div>
      )}

      {/* Digitized Student Answer (preserving KaTeX, tables, diagrams, reading order) */}
      <div className="mt-4">
        <p className="mb-2 text-[11px] font-bold uppercase tracking-wider text-slate-500">
          Your Digitized Answer
        </p>
        {digitized_answer ? (
          <QuestionCard answer={digitized_answer} />
        ) : (
          <div className="rounded-xl border border-dashed border-slate-200 bg-slate-50 p-3 text-xs italic text-slate-500">
            No digitized answer content was recorded for this question (unattempted or blank).
          </div>
        )}
      </div>

      {/* Correct / Incorrect / Missing Visual Breakdown */}
      <div className="mt-4 grid grid-cols-1 gap-3 md:grid-cols-3">
        <div className="rounded-xl border border-emerald-200 bg-emerald-50/60 p-3 text-xs">
          <p className="mb-1.5 flex items-center gap-1.5 font-bold text-emerald-800">
            <CheckCircle2 className="h-3.5 w-3.5 shrink-0" />
            Answered Correctly
          </p>
          {correct_points.length > 0 ? (
            <ul className="list-disc space-y-1 pl-4 text-emerald-950">
              {correct_points.map((pt, i) => (
                <li key={i}>{pt}</li>
              ))}
            </ul>
          ) : (
            <p className="italic text-emerald-800/75">
              No fully credited points recorded.
            </p>
          )}
        </div>

        <div className="rounded-xl border border-rose-200 bg-rose-50/60 p-3 text-xs">
          <p className="mb-1.5 flex items-center gap-1.5 font-bold text-rose-800">
            <XCircle className="h-3.5 w-3.5 shrink-0" />
            Incorrect Portions
          </p>
          {incorrect_points.length > 0 ? (
            <ul className="list-disc space-y-1 pl-4 text-rose-950">
              {incorrect_points.map((pt, i) => (
                <li key={i}>{pt}</li>
              ))}
            </ul>
          ) : (
            <p className="italic text-rose-800/75">
              No specific incorrect statements flagged.
            </p>
          )}
        </div>

        <div className="rounded-xl border border-amber-200 bg-amber-50/60 p-3 text-xs">
          <p className="mb-1.5 flex items-center gap-1.5 font-bold text-amber-900">
            <AlertTriangle className="h-3.5 w-3.5 shrink-0" />
            Missing Concepts
          </p>
          {missing_concepts.length > 0 ? (
            <ul className="list-disc space-y-1 pl-4 text-amber-950">
              {missing_concepts.map((pt, i) => (
                <li key={i}>{pt}</li>
              ))}
            </ul>
          ) : (
            <p className="italic text-amber-900/75">
              {isFullMarks ? 'No missing concepts.' : 'No specific missing concepts listed.'}
            </p>
          )}
        </div>
      </div>

      {/* Deduction Reasons & Improvement Suggestions */}
      {(marks_deducted > 0 || improvement_feedback || areas_to_improve.length > 0 || deduction_reasons.length > 0) && (
        <div className="mt-3 rounded-xl border border-slate-200 bg-slate-50/80 p-3.5 text-xs text-slate-800">
          <p className="mb-1.5 flex items-center gap-1.5 font-bold text-slate-900">
            <Lightbulb className="h-3.5 w-3.5 text-[#800020]" />
            Mark Deductions &amp; Improvement Guidance
          </p>

          {deduction_reasons.length > 0 && (
            <div className="mb-2">
              <span className="font-semibold text-rose-800">Reasons for deduction:</span>
              <ul className="mt-1 list-disc space-y-0.5 pl-4 text-slate-700">
                {deduction_reasons.map((r, i) => (
                  <li key={i}>{r}</li>
                ))}
              </ul>
            </div>
          )}

          {areas_to_improve.length > 0 && (
            <div className="mb-2">
              <span className="font-semibold text-amber-900">Areas requiring improvement:</span>
              <ul className="mt-1 list-disc space-y-0.5 pl-4 text-slate-700">
                {areas_to_improve.map((a, i) => (
                  <li key={i}>{a}</li>
                ))}
              </ul>
            </div>
          )}

          {improvement_feedback ? (
            <p className="text-slate-700">
              <strong className="text-slate-900">How to improve:</strong> {improvement_feedback}
            </p>
          ) : (
            marks_deducted > 0 &&
            deduction_reasons.length === 0 && (
              <p className="flex items-center gap-1 italic text-slate-500">
                <HelpCircle className="h-3.5 w-3.5" />
                No additional written improvement feedback recorded. Use Ask ExamBuddy for a detailed explanation.
              </p>
            )
          )}
        </div>
      )}

      {/* Criterion-wise Rubric Breakdown */}
      {categories.length > 0 ? (
        <details open={!isFullMarks} className="mt-3 rounded-xl border border-slate-200 bg-white">
          <summary className="flex cursor-pointer items-center justify-between px-3.5 py-2.5 text-xs font-semibold text-slate-700 hover:bg-slate-50">
            <span className="inline-flex items-center gap-1.5">
              <ChevronDown className="h-3.5 w-3.5 text-slate-400" />
              Criterion-Wise Marking Breakdown ({categories.length}{' '}
              {categories.length === 1 ? 'category' : 'categories'})
            </span>
            <span className="font-mono text-[11px] text-slate-500">
              {categories.map((c) => c.subtotal_awarded).join(' + ')}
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
                    <span className="text-xs font-bold text-slate-800">
                      {cat.criterion_description}
                    </span>
                    <span className="rounded bg-white px-2 py-0.5 text-xs font-bold text-[#800020] ring-1 ring-slate-200">
                      {cat.subtotal_awarded} / {cat.category_max_marks}
                    </span>
                  </div>
                  {units.length > 0 && (
                    <div className="overflow-x-auto">
                      <table className="w-full text-left text-xs">
                        <thead className="bg-slate-50 text-[11px] text-slate-500">
                          <tr>
                            <th className="px-2.5 py-1.5">Expected Concept</th>
                            <th className="px-2.5 py-1.5">Your Evidence</th>
                            <th className="px-2.5 py-1.5">Marks</th>
                            <th className="px-2.5 py-1.5">Note</th>
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-slate-100">
                          {units.map((u, uIdx) => (
                            <tr key={u.scoring_unit_id || uIdx}>
                              <td className="px-2.5 py-2 align-top font-medium text-slate-800">
                                {u.expected_concept}
                              </td>
                              <td className="px-2.5 py-2 align-top text-slate-600">
                                {u.student_evidence || (
                                  <span className="italic text-slate-400">Not written</span>
                                )}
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
        step_breakdown &&
        step_breakdown.length > 0 && (
          <details open={!isFullMarks} className="mt-3 rounded-xl border border-slate-200 bg-white">
            <summary className="cursor-pointer px-3.5 py-2.5 text-xs font-semibold text-slate-700 hover:bg-slate-50">
              Criterion-Wise Marking Breakdown ({step_breakdown.length})
            </summary>
            <div className="overflow-x-auto border-t border-slate-100">
              <table className="w-full text-left text-xs">
                <thead className="bg-slate-100 text-slate-600">
                  <tr>
                    <th className="px-3 py-2">Criterion</th>
                    <th className="px-3 py-2">Marks</th>
                    <th className="px-3 py-2">Note</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {step_breakdown.map((step, sIdx) => (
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

      {onAskTutor && (
        <div className="mt-3 flex justify-end border-t border-slate-100 pt-2.5">
          <button
            type="button"
            onClick={() => onAskTutor(question_label)}
            className="inline-flex items-center gap-1.5 text-xs font-semibold text-[#800020] hover:underline"
          >
            <MessageSquarePlus className="h-3.5 w-3.5" />
            Discuss Question {question_label} with ExamBuddy
          </button>
        </div>
      )}
    </div>
  );
});

export default StudentQuestionEvaluationCard;
