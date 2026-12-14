import React, { memo, useCallback, useEffect, useRef, useState } from 'react';
import {
  AlertCircle,
  ArrowDown,
  BookOpen,
  Bot,
  Loader2,
  RotateCcw,
  Send,
  Sparkles,
  User,
  X,
} from 'lucide-react';
import {
  getTutorChatHistory,
  resetTutorChatHistory,
  sendTutorChatMessageStream,
} from '../services/api';
import MarkdownMathRenderer from './MarkdownMathRenderer';

const STARTER_QUESTIONS = [
  'Explain my overall performance.',
  'Where did I lose marks?',
  'What were my main mistakes?',
  'Which topics should I revise?',
  'How can I improve my answers?',
];

const ChatMessageBubble = memo(function ChatMessageBubble({ msg }) {
  const isStudent = msg.sender === 'student';
  return (
    <div className={`flex items-start gap-2.5 ${isStudent ? 'justify-end' : 'justify-start'}`}>
      {!isStudent && (
        <div className="mt-0.5 flex h-7 w-7 shrink-0 items-center justify-center rounded-lg bg-[#800020] text-white">
          <Bot className="h-4 w-4" />
        </div>
      )}

      <div
        className={`min-w-0 max-w-[88%] rounded-2xl px-4 py-2.5 shadow-2xs ${
          isStudent
            ? 'bg-[#800020] text-white'
            : 'border border-slate-200 bg-slate-50/80 text-slate-800'
        }`}
      >
        {isStudent ? (
          <p className="whitespace-pre-wrap break-words text-[15px] leading-relaxed">
            {msg.message}
          </p>
        ) : (
          <>
            <MarkdownMathRenderer content={msg.message} />
            {msg.sources && msg.sources.length > 0 && (
              <div className="mt-2.5 flex flex-wrap items-center gap-1.5 border-t border-slate-200/80 pt-2">
                <span className="inline-flex items-center gap-1 text-[11px] font-semibold uppercase tracking-wider text-slate-500">
                  <BookOpen className="h-3 w-3" />
                  Sources:
                </span>
                {msg.sources.map((src, sIdx) => (
                  <span
                    key={sIdx}
                    title={src.excerpt || src.label}
                    className="rounded-md border border-slate-200 bg-white px-2 py-0.5 text-[11px] font-medium text-slate-700"
                  >
                    {src.label}
                    {src.question_label && !src.label.includes(src.question_label)
                      ? ` (Q${src.question_label})`
                      : ''}
                  </span>
                ))}
              </div>
            )}
          </>
        )}
      </div>

      {isStudent && (
        <div className="mt-0.5 flex h-7 w-7 shrink-0 items-center justify-center rounded-lg bg-slate-200 text-slate-700">
          <User className="h-4 w-4" />
        </div>
      )}
    </div>
  );
});

export default function ExamTutorChat({
  sheetId,
  examName,
  focusedQuestionLabel,
  onClearFocusedQuestion,
  onClose,
  isFloating = false,
}) {
  const [messages, setMessages] = useState([]);
  const [loadingHistory, setLoadingHistory] = useState(true);
  const [sending, setSending] = useState(false);
  const [streamStatus, setStreamStatus] = useState('');
  const [streamingText, setStreamingText] = useState('');
  const [resetting, setResetting] = useState(false);
  const [confirmReset, setConfirmReset] = useState(false);
  const [input, setInput] = useState('');
  const [error, setError] = useState('');
  const [showScrollButton, setShowScrollButton] = useState(false);

  const scrollContainerRef = useRef(null);
  const autoScrollRef = useRef(true);
  const pendingDeltaRef = useRef('');
  const rafIdRef = useRef(null);

  const scrollToBottomInstant = useCallback(() => {
    const el = scrollContainerRef.current;
    if (!el) return;
    el.scrollTop = el.scrollHeight;
  }, []);

  const handleScroll = useCallback(() => {
    const el = scrollContainerRef.current;
    if (!el) return;
    const distanceFromBottom = el.scrollHeight - el.scrollTop - el.clientHeight;
    const nearBottom = distanceFromBottom < 72;
    autoScrollRef.current = nearBottom;
    setShowScrollButton(!nearBottom);
  }, []);

  useEffect(() => {
    let active = true;
    setLoadingHistory(true);
    setError('');
    setConfirmReset(false);

    getTutorChatHistory(sheetId)
      .then((data) => {
        if (active) setMessages(data.messages || []);
      })
      .catch((err) => {
        if (active) setError(err.message || 'Failed to load chat history.');
      })
      .finally(() => {
        if (active) setLoadingHistory(false);
      });

    return () => {
      active = false;
    };
  }, [sheetId]);

  useEffect(() => {
    if (autoScrollRef.current) {
      scrollToBottomInstant();
    }
  }, [messages, sending, streamingText, streamStatus, scrollToBottomInstant]);

  useEffect(() => {
    return () => {
      if (rafIdRef.current != null) {
        cancelAnimationFrame(rafIdRef.current);
      }
    };
  }, []);

  useEffect(() => {
    if (focusedQuestionLabel) {
      setInput((prev) =>
        prev.trim()
          ? prev
          : `Can you explain my evaluation and how I can improve Question ${focusedQuestionLabel}?`
      );
    }
  }, [focusedQuestionLabel]);

  const handleSend = async (overrideText = null) => {
    const text = (overrideText ?? input).trim();
    if (!text || sending) return;

    setSending(true);
    setError('');
    setStreamStatus('Searching your answer sheet & exam references...');
    setStreamingText('');
    pendingDeltaRef.current = '';
    autoScrollRef.current = true;
    setShowScrollButton(false);
    if (overrideText == null) {
      setInput('');
    }

    // Optimistic student bubble
    const tempId = `temp-${Date.now()}`;
    const optimisticMsg = {
      id: tempId,
      sender: 'student',
      message: text,
      sources: [],
      created_at: new Date().toISOString(),
    };
    setMessages((prev) => [...prev, optimisticMsg]);

    const flushPendingDeltas = () => {
      rafIdRef.current = null;
      const buf = pendingDeltaRef.current;
      if (!buf) return;
      // Release large chunks smoothly across frames while draining quickly (~60fps)
      const take = buf.length <= 24 ? buf.length : Math.max(16, Math.ceil(buf.length / 4));
      const chunk = buf.slice(0, take);
      pendingDeltaRef.current = buf.slice(take);
      setStreamingText((prev) => prev + chunk);
      if (pendingDeltaRef.current) {
        rafIdRef.current = requestAnimationFrame(flushPendingDeltas);
      }
    };

    try {
      const reply = await sendTutorChatMessageStream(sheetId, {
        message: text,
        questionLabel: focusedQuestionLabel || null,
        onEvent: (evt) => {
          if (evt.event === 'status') {
            setStreamStatus(evt.message || 'Searching your answer sheet & exam references...');
          } else if (evt.event === 'reset') {
            pendingDeltaRef.current = '';
            if (rafIdRef.current != null) {
              cancelAnimationFrame(rafIdRef.current);
              rafIdRef.current = null;
            }
            setStreamingText('');
          } else if (evt.event === 'delta' && evt.delta) {
            pendingDeltaRef.current += evt.delta;
            if (rafIdRef.current == null) {
              rafIdRef.current = requestAnimationFrame(flushPendingDeltas);
            }
          }
        },
      });
      if (rafIdRef.current != null) {
        cancelAnimationFrame(rafIdRef.current);
        rafIdRef.current = null;
      }
      pendingDeltaRef.current = '';
      setMessages((prev) => [
        ...prev.filter((m) => m.id !== tempId),
        reply.user_message,
        reply.assistant_message,
      ]);
    } catch (err) {
      if (rafIdRef.current != null) {
        cancelAnimationFrame(rafIdRef.current);
        rafIdRef.current = null;
      }
      pendingDeltaRef.current = '';
      setMessages((prev) => prev.filter((m) => m.id !== tempId));
      setError(
        err.message ||
          'ExamBuddy could not respond right now. Please try again in a moment.'
      );
    } finally {
      setSending(false);
      setStreamStatus('');
      setStreamingText('');
    }
  };

  const handleReset = async () => {
    if (resetting) return;
    setResetting(true);
    setError('');
    try {
      await resetTutorChatHistory(sheetId);
      setMessages([]);
      setConfirmReset(false);
    } catch (err) {
      setError(err.message || 'Failed to reset conversation.');
    } finally {
      setResetting(false);
    }
  };

  const handleKeyDown = (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      handleSend();
    }
  };

  return (
    <div
      className={`flex flex-col overflow-hidden rounded-2xl border border-slate-200 bg-white ${
        isFloating
          ? 'h-[680px] max-h-[calc(100vh-8.5rem)] shadow-2xl'
          : 'h-[78vh] shadow-xs'
      }`}
    >
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-200 bg-slate-50/70 px-4 py-3">
        <div className="flex items-center gap-2.5">
          <div className="relative flex h-8 w-8 items-center justify-center rounded-full bg-[#800020] text-white">
            <Bot className="h-4 w-4" />
            <span className="absolute -right-0.5 -top-0.5 flex h-2.5 w-2.5 items-center justify-center">
              <span className="absolute inline-flex h-full w-full animate-ping rounded-full bg-emerald-400 opacity-75" />
              <span className="relative inline-flex h-2 w-2 rounded-full bg-emerald-400 shadow-[0_0_6px_1px_rgba(52,211,153,0.9)] ring-2 ring-white" />
            </span>
          </div>
          <div>
            <h3 className="text-base font-bold text-slate-900">ExamBuddy</h3>
            <p className="text-xs text-slate-500">
              Grounded in {examName || 'this examination'} &amp; your evaluated answers
            </p>
          </div>
        </div>

        <div className="flex items-center gap-2">
          {focusedQuestionLabel && (
            <span className="inline-flex items-center gap-1 rounded-full border border-[#e7b4bf] bg-[#fbf0f2] px-2.5 py-0.5 text-[11px] font-semibold text-[#800020]">
              Context: Q{focusedQuestionLabel}
              {onClearFocusedQuestion && (
                <button
                  type="button"
                  onClick={onClearFocusedQuestion}
                  title="Clear question focus"
                  className="ml-0.5 rounded-full hover:bg-[#f3cfd6]"
                >
                  <X className="h-3 w-3" />
                </button>
              )}
            </span>
          )}

          {messages.length > 0 && !confirmReset && (
            <button
              type="button"
              onClick={() => setConfirmReset(true)}
              className="inline-flex items-center gap-1 rounded-lg border border-slate-300 bg-white px-2.5 py-1 text-[11px] font-semibold text-slate-600 hover:bg-slate-50"
            >
              <RotateCcw className="h-3 w-3" />
              New Chat
            </button>
          )}

          {confirmReset && (
            <div className="flex items-center gap-1.5 rounded-lg border border-rose-200 bg-rose-50 px-2.5 py-1 text-[11px]">
              <span className="font-medium text-rose-800">Clear chat?</span>
              <button
                type="button"
                disabled={resetting}
                onClick={handleReset}
                className="font-bold text-rose-700 hover:underline disabled:opacity-60"
              >
                {resetting ? 'Clearing...' : 'Yes'}
              </button>
              <button
                type="button"
                onClick={() => setConfirmReset(false)}
                className="text-slate-600 hover:underline"
              >
                No
              </button>
            </div>
          )}

          {onClose && (
            <button
              type="button"
              onClick={onClose}
              title="Close ExamBuddy"
              aria-label="Close ExamBuddy"
              className="rounded-lg p-1 text-slate-500 transition hover:bg-slate-200/70 hover:text-slate-800"
            >
              <X className="h-4 w-4" />
            </button>
          )}
        </div>
      </div>

      {/* Scrollable Conversation Area */}
      <div className="relative min-h-0 flex-1">
        <div
          ref={scrollContainerRef}
          onScroll={handleScroll}
          className="h-full space-y-4 overflow-y-auto overscroll-contain p-4"
        >
          {loadingHistory ? (
            <div className="flex h-full items-center justify-center text-sm text-slate-500">
              <Loader2 className="mr-2 h-4 w-4 animate-spin text-[#800020]" />
              Loading exam conversation...
            </div>
          ) : messages.length === 0 ? (
            <div className="flex h-full flex-col items-center justify-center px-4 text-center">
              <div className="flex h-12 w-12 items-center justify-center rounded-2xl bg-[#fbf0f2] text-[#800020]">
                <Sparkles className="h-6 w-6" />
              </div>
              <h4 className="mt-3 text-base font-bold text-slate-900">
                Ask ExamBuddy
              </h4>
              <p className="mt-1 max-w-md text-sm text-slate-500">
                Ask about why marks were deducted, which concepts you missed, how to improve your
                diagrams or calculations, or which topics to revise for this exam.
              </p>

              <div className="mt-5 flex max-w-lg flex-wrap justify-center gap-2">
                {STARTER_QUESTIONS.map((q) => (
                  <button
                    key={q}
                    type="button"
                    onClick={() => handleSend(q)}
                    className="rounded-xl border border-slate-200 bg-slate-50 px-3 py-1.5 text-[13px] font-medium text-slate-700 transition hover:border-[#e7b4bf] hover:bg-[#fbf0f2] hover:text-[#800020]"
                  >
                    {q}
                  </button>
                ))}
              </div>
            </div>
          ) : (
            messages.map((msg) => <ChatMessageBubble key={msg.id} msg={msg} />)
          )}

          {/* Streaming / Searching Indicator */}
          {sending && (
            <div className="flex items-start gap-2.5">
              <div className="mt-0.5 flex h-7 w-7 shrink-0 items-center justify-center rounded-lg bg-[#800020] text-white">
                <Bot className="h-4 w-4" />
              </div>
              {streamingText ? (
                <div className="min-w-0 max-w-[88%] rounded-2xl border border-slate-200 bg-slate-50/80 px-4 py-2.5 text-slate-800 shadow-2xs">
                  <MarkdownMathRenderer content={streamingText} />
                  <div className="mt-1.5 flex items-center gap-1.5 text-[10px] font-medium text-slate-500">
                    <span className="inline-block h-2 w-2 animate-pulse rounded-full bg-emerald-500" />
                    <span>Streaming response...</span>
                  </div>
                </div>
              ) : (
                <div className="flex items-center gap-2 rounded-2xl border border-slate-200 bg-slate-50 px-4 py-2.5 text-sm text-slate-600">
                  <Loader2 className="h-4 w-4 animate-spin text-[#800020]" />
                  <span>{streamStatus || 'Searching your answer sheet & exam references...'}</span>
                </div>
              )}
            </div>
          )}
        </div>

        {showScrollButton && (
          <button
            type="button"
            onClick={() => {
              autoScrollRef.current = true;
              setShowScrollButton(false);
              scrollToBottomInstant();
            }}
            title="Scroll to latest message"
            className="absolute bottom-3 right-4 inline-flex items-center gap-1 rounded-full border border-slate-200 bg-white/95 px-2.5 py-1 text-[11px] font-semibold text-slate-700 shadow-md backdrop-blur transition hover:bg-slate-50"
          >
            <ArrowDown className="h-3 w-3 text-[#800020]" />
            Latest
          </button>
        )}
      </div>

      {/* Friendly Error Banner */}
      {error && (
        <div className="mx-4 mb-2 flex items-center justify-between gap-2 rounded-xl border border-rose-200 bg-rose-50 px-3 py-2 text-xs text-rose-700">
          <div className="flex items-center gap-1.5">
            <AlertCircle className="h-3.5 w-3.5 shrink-0" />
            <span>{error}</span>
          </div>
          <button
            type="button"
            onClick={() => setError('')}
            className="rounded p-0.5 hover:bg-rose-100"
          >
            <X className="h-3.5 w-3.5" />
          </button>
        </div>
      )}

      {/* Quick Starter Chips when chat already has messages */}
      {!loadingHistory && messages.length > 0 && (
        <div className="flex flex-wrap gap-1.5 border-t border-slate-100 bg-slate-50/40 px-4 py-2">
          {STARTER_QUESTIONS.slice(0, 3).map((q) => (
            <button
              key={q}
              type="button"
              disabled={sending}
              onClick={() => handleSend(q)}
              className="rounded-full border border-slate-200 bg-white px-2.5 py-1 text-xs font-medium text-slate-600 hover:border-[#e7b4bf] hover:text-[#800020] disabled:opacity-50"
            >
              {q}
            </button>
          ))}
        </div>
      )}

      {/* Input Area */}
      <div className="border-t border-slate-200 bg-white p-3">
        <div className="flex items-end gap-2">
          <textarea
            rows={2}
            value={input}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={handleKeyDown}
            disabled={sending}
            placeholder={
              focusedQuestionLabel
                ? `Ask about Question ${focusedQuestionLabel}...`
                : 'Ask about your marks, mistakes, or concepts in this exam...'
            }
            className="flex-1 resize-none rounded-xl border border-slate-300 px-3.5 py-2.5 text-sm text-slate-900 focus:border-[#800020] focus:outline-none focus:ring-2 focus:ring-[#800020]/15 disabled:bg-slate-50"
          />
          <button
            type="button"
            disabled={sending || !input.trim()}
            onClick={() => handleSend()}
            className="inline-flex h-11 items-center justify-center gap-1.5 rounded-xl bg-[#800020] px-4 text-sm font-semibold text-white transition hover:bg-[#66001a] disabled:opacity-50"
          >
            {sending ? <Loader2 className="h-4 w-4 animate-spin" /> : <Send className="h-4 w-4" />}
            Send
          </button>
        </div>
      </div>
    </div>
  );
}
