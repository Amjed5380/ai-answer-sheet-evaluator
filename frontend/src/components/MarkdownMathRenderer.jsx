import React, { useMemo } from 'react';
import katex from 'katex';

function renderInlineWithMath(text, keyPrefix = 'in') {
  if (!text) return null;
  // Split by $$...$$, $...$, `code`, **bold**, *italic*
  const tokenRegex = /(\$\$[\s\S]+?\$\$|\$[^\$\n]+?\$|`[^`\n]+`|\*\*[^*\n]+\*\*|\*[^*\n]+\*)/g;
  const parts = [];
  let lastIndex = 0;
  let match;
  let idx = 0;

  while ((match = tokenRegex.exec(text)) !== null) {
    if (match.index > lastIndex) {
      parts.push(<span key={`${keyPrefix}-t-${idx++}`}>{text.slice(lastIndex, match.index)}</span>);
    }
    const tok = match[0];
    if (tok.startsWith('$$') && tok.endsWith('$$')) {
      const math = tok.slice(2, -2).trim();
      try {
        const html = katex.renderToString(math, { displayMode: true, throwOnError: false });
        parts.push(
          <div
            key={`${keyPrefix}-mb-${idx++}`}
            className="my-2 overflow-x-auto"
            dangerouslySetInnerHTML={{ __html: html }}
          />
        );
      } catch {
        parts.push(<code key={`${keyPrefix}-mbf-${idx++}`}>{tok}</code>);
      }
    } else if (tok.startsWith('$') && tok.endsWith('$')) {
      const math = tok.slice(1, -1).trim();
      try {
        const html = katex.renderToString(math, { throwOnError: false });
        parts.push(
          <span key={`${keyPrefix}-mi-${idx++}`} dangerouslySetInnerHTML={{ __html: html }} />
        );
      } catch {
        parts.push(<code key={`${keyPrefix}-mif-${idx++}`}>{tok}</code>);
      }
    } else if (tok.startsWith('`') && tok.endsWith('`')) {
      parts.push(
        <code
          key={`${keyPrefix}-c-${idx++}`}
          className="rounded bg-slate-100 px-1 py-0.5 font-mono text-[11px] text-slate-800"
        >
          {tok.slice(1, -1)}
        </code>
      );
    } else if (tok.startsWith('**') && tok.endsWith('**')) {
      parts.push(
        <strong key={`${keyPrefix}-b-${idx++}`} className="font-semibold text-slate-900">
          {renderInlineWithMath(tok.slice(2, -2), `${keyPrefix}-bi-${idx}`)}
        </strong>
      );
    } else if (tok.startsWith('*') && tok.endsWith('*')) {
      parts.push(
        <em key={`${keyPrefix}-em-${idx++}`}>
          {renderInlineWithMath(tok.slice(1, -1), `${keyPrefix}-emi-${idx}`)}
        </em>
      );
    }
    lastIndex = tokenRegex.lastIndex;
  }

  if (lastIndex < text.length) {
    parts.push(<span key={`${keyPrefix}-end-${idx++}`}>{text.slice(lastIndex)}</span>);
  }
  return parts;
}

export default function MarkdownMathRenderer({ content }) {
  const rendered = useMemo(() => {
    if (!content) return null;

    // Split fenced code blocks first so they aren't parsed as lists/headings
    const segments = content.split(/(```[\s\S]*?```)/g);
    const elements = [];

    segments.forEach((seg, sIdx) => {
      if (!seg) return;
      if (seg.startsWith('```') && seg.endsWith('```')) {
        const inner = seg.slice(3, -3).replace(/^[a-zA-Z0-9_-]+\n/, '');
        elements.push(
          <pre
            key={`code-${sIdx}`}
            className="my-2 overflow-x-auto rounded-lg bg-slate-900 p-3 font-mono text-xs text-slate-100"
          >
            <code>{inner}</code>
          </pre>
        );
        return;
      }

      const lines = seg.split('\n');
      let listItems = [];
      let listOrdered = false;

      const flushList = (keyBase) => {
        if (listItems.length === 0) return;
        if (listOrdered) {
          elements.push(
            <ol key={`ol-${keyBase}`} className="my-1.5 list-decimal space-y-1 pl-5">
              {listItems.map((item, i) => (
                <li key={i}>{renderInlineWithMath(item, `oli-${keyBase}-${i}`)}</li>
              ))}
            </ol>
          );
        } else {
          elements.push(
            <ul key={`ul-${keyBase}`} className="my-1.5 list-disc space-y-1 pl-5">
              {listItems.map((item, i) => (
                <li key={i}>{renderInlineWithMath(item, `uli-${keyBase}-${i}`)}</li>
              ))}
            </ul>
          );
        }
        listItems = [];
      };

      lines.forEach((rawLine, lIdx) => {
        const line = rawLine.trimEnd();
        const trimmed = line.trim();
        const keyBase = `${sIdx}-${lIdx}`;

        if (!trimmed) {
          flushList(keyBase);
          return;
        }

        const ulMatch = trimmed.match(/^[-*•]\s+(.*)$/);
        const olMatch = trimmed.match(/^\d+[.)]\s+(.*)$/);
        if (ulMatch) {
          if (listItems.length > 0 && listOrdered) flushList(keyBase);
          listOrdered = false;
          listItems.push(ulMatch[1]);
          return;
        }
        if (olMatch) {
          if (listItems.length > 0 && !listOrdered) flushList(keyBase);
          listOrdered = true;
          listItems.push(olMatch[1]);
          return;
        }

        flushList(keyBase);

        const hMatch = trimmed.match(/^(#{1,4})\s+(.*)$/);
        if (hMatch) {
          elements.push(
            <p key={`h-${keyBase}`} className="mt-2 mb-1 font-bold text-slate-900">
              {renderInlineWithMath(hMatch[2], `hi-${keyBase}`)}
            </p>
          );
          return;
        }

        elements.push(
          <p key={`p-${keyBase}`} className="my-1 leading-relaxed">
            {renderInlineWithMath(trimmed, `pi-${keyBase}`)}
          </p>
        );
      });

      flushList(`${sIdx}-end`);
    });

    return elements;
  }, [content]);

  return <div className="space-y-1 text-[13px] leading-relaxed">{rendered}</div>;
}
