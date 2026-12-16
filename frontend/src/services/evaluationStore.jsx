import React, { createContext, useCallback, useContext, useRef, useState } from 'react';
import { digitizeSheetStream, evaluateSheetStream } from './api';

const EvaluationContext = createContext(null);

function compareQuestionLabels(a, b) {
  const numA = Number.parseInt(String(a.question_number ?? a.question_label ?? ''), 10);
  const numB = Number.parseInt(String(b.question_number ?? b.question_label ?? ''), 10);
  const isNumA = Number.isFinite(numA);
  const isNumB = Number.isFinite(numB);
  if (isNumA && isNumB && numA !== numB) return numA - numB;
  if (isNumA !== isNumB) return isNumA ? -1 : 1;
  return String(a.question_label || '').localeCompare(String(b.question_label || ''), undefined, {
    numeric: true,
    sensitivity: 'base',
  });
}

function formatEvaluationError(rawMessage) {
  const txt = String(rawMessage || '').trim();
  const low = txt.toLowerCase();
  if (!txt) return 'Evaluation failed. Please retry.';
  if (low.includes('429') || low.includes('rate limit') || low.includes('rate-limited')) {
    return 'AI provider rate limit reached. Please wait a few seconds and retry evaluation.';
  }
  if (low.includes('503') || low.includes('unavailable') || low.includes('overloaded')) {
    return 'AI provider is temporarily unavailable. Please try again in a moment.';
  }
  if (low.includes('timed out') || low.includes('timeout')) {
    return 'Primary model took longer than expected and the fallback model could not finish. Please retry evaluation.';
  }
  if (low.includes('401') || low.includes('403') || low.includes('api key') || low.includes('unauthorized')) {
    return 'AI service authentication error. Please verify backend API configuration.';
  }
  if (
    low.includes('evaluation failed across') ||
    low.includes('please retry') ||
    low.includes('upload and process')
  ) {
    return txt;
  }
  return 'Evaluation failed. Please retry.';
}

function mergeDigitizedAnswer(existingList, evt) {
  const ans = evt?.answer || (evt?.question_number
    ? {
        question_number: evt.question_number,
        page_numbers: evt.page_numbers || [],
        content_blocks: evt.content_blocks || [],
      }
    : null);
  if (!ans) return existingList;
  const qNum = String(ans.question_number || '');
  const idx = existingList.findIndex((item) => String(item.question_number || '') === qNum);
  if (idx >= 0) {
    return existingList.map((item, i) => (i === idx ? ans : item));
  }
  return [...existingList, ans];
}

function makeInitialJob() {
  return {
    isEvaluating: false,
    isDigitizing: false,
    digitizingLabel: '',
    liveAnswers: [],
    status: 'idle',
    lifecyclePhase: 'waiting',
    stage: 'Waiting to start evaluation...',
    model: '',
    primaryModel: '',
    fallbackModel: '',
    fallbackActivated: false,
    fallbackNotice: '',
    rubricWarning: '',
    totalQuestions: 0,
    completedCount: 0,
    currentQuestionLabel: '',
    currentQuestionIndex: 0,
    runningAwarded: 0,
    runningMax: 0,
    officialExamTotal: null,
    questionResults: [],
    diagnostics: [],
    error: '',
    updatedSheet: null,
  };
}

export function EvaluationProvider({ children }) {
  const [jobs, setJobs] = useState({});
  const inFlightRef = useRef(new Set());

  const updateJob = useCallback((sheetId, updater) => {
    setJobs((prev) => {
      const current = prev[sheetId] || makeInitialJob();
      const patch = typeof updater === 'function' ? updater(current) : updater;
      return { ...prev, [sheetId]: { ...current, ...patch } };
    });
  }, []);

  const startEvaluation = useCallback(
    async (sheetId) => {
      if (inFlightRef.current.has(sheetId)) {
        return null;
      }
      inFlightRef.current.add(sheetId);
      updateJob(sheetId, {
        ...makeInitialJob(),
        isEvaluating: true,
        status: 'evaluating',
        lifecyclePhase: 'waiting',
        stage: 'Starting evaluation...',
        diagnostics: ['Evaluation requested'],
      });

      try {
        const updated = await evaluateSheetStream(sheetId, {
          onEvent: (evt) => {
            const type = evt.event;

            if (type === 'digitization_started') {
              updateJob(sheetId, (cur) => ({
                isDigitizing: true,
                lifecyclePhase: 'digitizing',
                digitizingLabel: evt.message || 'Digitizing handwritten pages...',
                liveAnswers: [],
                stage: evt.message || 'Digitizing handwritten PDF...',
                diagnostics: [...cur.diagnostics.slice(-30), evt.message || 'Digitization started'],
              }));
            } else if (type === 'digitized_question') {
              const qLabel = evt.question_number || evt.index || '';
              updateJob(sheetId, (cur) => ({
                isDigitizing: true,
                lifecyclePhase: 'digitizing',
                digitizingLabel: qLabel ? `Digitizing Question ${qLabel}...` : 'Digitizing answers...',
                liveAnswers: mergeDigitizedAnswer(cur.liveAnswers || [], evt),
                stage: qLabel ? `Digitized Question ${qLabel}` : cur.stage,
                diagnostics: [...cur.diagnostics.slice(-30), `Digitized Q${qLabel}`],
              }));
            } else if (type === 'digitization_completed' || type === 'done') {
              updateJob(sheetId, (cur) => ({
                isDigitizing: false,
                digitizingLabel: '',
                liveAnswers: evt.sheet?.extracted_data?.answers || cur.liveAnswers,
                updatedSheet: evt.sheet || cur.updatedSheet,
                diagnostics: [...cur.diagnostics.slice(-30), 'Digitization complete'],
              }));
            } else if (type === 'status') {
              const stageKey = evt.stage || '';
              let phase = 'evaluating';
              if (stageKey === 'retrieving_rubric' || stageKey === 'collecting_context') {
                phase = 'retrieving_rubric';
              } else if (stageKey === 'digitizing' || stageKey === 'saving') {
                phase = stageKey;
              }
              updateJob(sheetId, (cur) => ({
                lifecyclePhase: phase,
                stage: evt.message || cur.stage,
                model: evt.model || cur.model,
                diagnostics: [...cur.diagnostics.slice(-30), evt.message || stageKey],
              }));
            } else if (type === 'evaluation_started' || type === 'context_ready') {
              updateJob(sheetId, (cur) => ({
                lifecyclePhase: 'evaluating',
                totalQuestions: evt.total_questions || 0,
                completedCount: 0,
                officialExamTotal: evt.official_exam_total || evt.computed_max_sum || null,
                primaryModel: evt.primary_model || cur.primaryModel,
                fallbackModel: evt.fallback_model || cur.fallbackModel,
                model: evt.primary_model || cur.model,
                rubricWarning: evt.rubric_warning || '',
                stage: evt.message || 'Retrieved rubric context from RAG.',
                diagnostics: [
                  ...cur.diagnostics.slice(-30),
                  `RAG ready: ${evt.total_questions || 0} question(s), primary=${evt.primary_model || 'configured'}`,
                ],
              }));
            } else if (type === 'question_started') {
              updateJob(sheetId, (cur) => ({
                lifecyclePhase: evt.attempted === false ? 'evaluating' : 'connecting',
                currentQuestionLabel: evt.question_label || evt.question_id || '',
                currentQuestionIndex: evt.index || 0,
                model: evt.attempted === false ? cur.model : evt.model || cur.model,
                stage: evt.message || `Evaluating Question ${evt.question_label}...`,
                diagnostics: [
                  ...cur.diagnostics.slice(-30),
                  `Q${evt.question_label} started (${evt.index}/${evt.total_questions})`,
                ],
              }));
            } else if (type === 'model_started') {
              updateJob(sheetId, (cur) => ({
                lifecyclePhase: 'connecting',
                model: evt.model || cur.model,
                stage: evt.message || `Connecting to ${evt.model}...`,
                diagnostics: [...cur.diagnostics.slice(-30), `Connecting to ${evt.model}`],
              }));
            } else if (type === 'fallback') {
              updateJob(sheetId, (cur) => ({
                lifecyclePhase: 'fallback_activated',
                fallbackActivated: true,
                fallbackNotice: 'Primary model is unavailable or taking longer than expected. Switching to fallback model.',
                model: evt.fallback_model || cur.model,
                stage: 'Switching to fallback model...',
                diagnostics: [
                  ...cur.diagnostics.slice(-30),
                  `Switching to fallback model (${evt.error_category || 'provider_error'}): ${evt.primary_model} -> ${evt.fallback_model}`,
                ],
              }));
            } else if (type === 'question_completed') {
              updateJob(sheetId, (cur) => {
                const existsIdx = cur.questionResults.findIndex(
                  (q) => q.question_label === evt.question_label
                );
                const nextResults = (
                  existsIdx >= 0
                    ? cur.questionResults.map((q, i) => (i === existsIdx ? evt : q))
                    : [...cur.questionResults, evt]
                ).sort(compareQuestionLabels);
                const runningAwarded = Number(
                  nextResults.reduce((acc, q) => acc + Number(q.awarded_marks || 0), 0).toFixed(2)
                );
                const runningMax = Number(
                  nextResults.reduce((acc, q) => acc + Number(q.max_marks || 0), 0).toFixed(2)
                );
                return {
                  lifecyclePhase: 'question_completed',
                  questionResults: nextResults,
                  completedCount: evt.completed_count || nextResults.length,
                  runningAwarded,
                  runningMax,
                  model: evt.model_used && evt.model_used !== 'deterministic_unattempted_check'
                    ? evt.model_used
                    : cur.model,
                  fallbackActivated: cur.fallbackActivated || Boolean(evt.fallback_activated),
                  stage: `Question ${evt.question_label} completed (${evt.awarded_marks} / ${evt.max_marks})`,
                  diagnostics: [
                    ...cur.diagnostics.slice(-30),
                    `Q${evt.question_label}: ${evt.awarded_marks}/${evt.max_marks} [${evt.status}] via ${evt.model_used || 'LLM'}${
                      evt.duration_seconds != null ? ` (${evt.duration_seconds}s)` : ''
                    }`,
                  ],
                };
              });
            } else if (type === 'question_feedback') {
              updateJob(sheetId, (cur) => ({
                questionResults: cur.questionResults.map((q) =>
                  q.question_label === evt.question_label
                    ? {
                        ...q,
                        short_feedback: evt.short_feedback ?? q.short_feedback,
                        missing_points: evt.missing_points ?? q.missing_points,
                        incorrect_points: evt.incorrect_points ?? q.incorrect_points,
                      }
                    : q
                ),
              }));
            } else if (type === 'evaluation_failed') {
              const friendlyErr = formatEvaluationError(evt.message || evt.error);
              updateJob(sheetId, (cur) => ({
                lifecyclePhase: 'failed',
                fallbackActivated: cur.fallbackActivated || Boolean(evt.fallback_activated),
                fallbackNotice: evt.fallback_activated
                  ? 'Switching to fallback model did not succeed — AI provider is temporarily unavailable.'
                  : cur.fallbackNotice,
                error: friendlyErr,
                diagnostics: [
                  ...cur.diagnostics.slice(-30),
                  `Failed: ${friendlyErr}`,
                ],
              }));
            }
          },
        });

        updateJob(sheetId, (cur) => ({
          isEvaluating: false,
          status: 'completed',
          lifecyclePhase: 'completed',
          stage: 'Evaluation completed',
          updatedSheet: updated,
          diagnostics: [...cur.diagnostics.slice(-30), 'Evaluation completed & saved'],
        }));
        return updated;
      } catch (err) {
        const friendlyErr = formatEvaluationError(err?.message);
        updateJob(sheetId, (cur) => ({
          isEvaluating: false,
          isDigitizing: false,
          digitizingLabel: '',
          status: 'error',
          lifecyclePhase: 'failed',
          stage: 'Evaluation failed. Please retry.',
          error: friendlyErr,
          diagnostics: [...cur.diagnostics.slice(-30), `Error: ${friendlyErr}`],
        }));
        throw new Error(friendlyErr);
      } finally {
        inFlightRef.current.delete(sheetId);
      }
    },
    [updateJob]
  );

  const startDigitization = useCallback(
    async (sheetId) => {
      if (inFlightRef.current.has(sheetId)) {
        return null;
      }
      inFlightRef.current.add(sheetId);
      updateJob(sheetId, {
        ...makeInitialJob(),
        isDigitizing: true,
        status: 'digitizing',
        lifecyclePhase: 'digitizing',
        digitizingLabel: 'Connecting to Gemini Vision...',
        stage: 'Digitizing handwritten PDF...',
        diagnostics: ['Digitization requested'],
      });

      try {
        const updated = await digitizeSheetStream(sheetId, {
          onEvent: (evt) => {
            const type = evt.event;
            if (type === 'digitization_started') {
              updateJob(sheetId, (cur) => ({
                isDigitizing: true,
                lifecyclePhase: 'digitizing',
                digitizingLabel: evt.message || 'Extracting handwritten answers...',
                liveAnswers: [],
              }));
            } else if (type === 'digitized_question') {
              const qLabel = evt.question_number || evt.index || '';
              updateJob(sheetId, (cur) => ({
                isDigitizing: true,
                lifecyclePhase: 'digitizing',
                digitizingLabel: qLabel ? `Digitizing Question ${qLabel}...` : 'Digitizing answers...',
                liveAnswers: mergeDigitizedAnswer(cur.liveAnswers || [], evt),
                stage: qLabel ? `Digitized Question ${qLabel}` : cur.stage,
              }));
            } else if (type === 'done' || type === 'digitization_completed') {
              updateJob(sheetId, (cur) => ({
                isDigitizing: false,
                digitizingLabel: '',
                status: 'extracted',
                lifecyclePhase: 'completed',
                liveAnswers: evt.sheet?.extracted_data?.answers || cur.liveAnswers,
                updatedSheet: evt.sheet || cur.updatedSheet,
                stage: 'Digitization complete',
              }));
            }
          },
        });

        updateJob(sheetId, (cur) => ({
          isDigitizing: false,
          digitizingLabel: '',
          status: 'extracted',
          lifecyclePhase: 'completed',
          liveAnswers: updated?.extracted_data?.answers || cur.liveAnswers,
          updatedSheet: updated,
          stage: 'Digitization complete',
        }));
        return updated;
      } catch (err) {
        const msg = err?.message || 'Digitization failed.';
        updateJob(sheetId, (cur) => ({
          isDigitizing: false,
          digitizingLabel: '',
          status: 'error',
          lifecyclePhase: 'failed',
          error: msg,
          stage: 'Digitization failed',
        }));
        throw err;
      } finally {
        inFlightRef.current.delete(sheetId);
      }
    },
    [updateJob]
  );

  const clearJob = useCallback((sheetId) => {
    setJobs((prev) => {
      if (!(sheetId in prev)) return prev;
      const copy = { ...prev };
      delete copy[sheetId];
      return copy;
    });
  }, []);

  return (
    <EvaluationContext.Provider value={{ jobs, startEvaluation, startDigitization, clearJob }}>
      {children}
    </EvaluationContext.Provider>
  );
}

export function useEvaluationStore() {
  const ctx = useContext(EvaluationContext);
  if (!ctx) {
    throw new Error('useEvaluationStore must be used inside EvaluationProvider');
  }
  return ctx;
}
