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
          className="rounded bg-slate-100 px-1.5 py-0.5 font-mono text-[13px] text-slate-800"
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

function isTableSeparatorLine(line) {
  return /^\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)+\|?$/.test(line);
}

function parseTableRow(line) {
  let trimmed = line.trim();
  if (trimmed.startsWith('|')) trimmed = trimmed.slice(1);
  if (trimmed.endsWith('|')) trimmed = trimmed.slice(0, -1);
  // Split on unescaped pipe characters
  const cells = [];
  let current = '';
  for (let i = 0; i < trimmed.length; i++) {
    if (trimmed[i] === '\\' && trimmed[i + 1] === '|') {
      current += '|';
      i++;
    } else if (trimmed[i] === '|') {
      cells.push(current.trim());
      current = '';
    } else {
      current += trimmed[i];
    }
  }
  cells.push(current.trim());
  return cells;
}

function parseTableAlignments(separatorLine) {
  return parseTableRow(separatorLine).map((cell) => {
    const c = cell.trim();
    if (c.startsWith(':') && c.endsWith(':')) return 'text-center';
    if (c.endsWith(':')) return 'text-right';
    return 'text-left';
  });
}

export default function MarkdownMathRenderer({ content }) {
  const rendered = useMemo(() => {
    if (!content) return null;

    // Split fenced code blocks first so they aren't parsed as lists/headings/tables
    const segments = content.split(/(```[\s\S]*?```)/g);
    const elements = [];

    segments.forEach((seg, sIdx) => {
      if (!seg) return;
      if (seg.startsWith('```') && seg.endsWith('```')) {
        const inner = seg.slice(3, -3).replace(/^[a-zA-Z0-9_-]+\n/, '');
        elements.push(
          <pre
            key={`code-${sIdx}`}
            className="my-2 overflow-x-auto rounded-lg bg-slate-900 p-3 font-mono text-[13px] text-slate-100"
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

      for (let lIdx = 0; lIdx < lines.length; lIdx++) {
        const line = lines[lIdx].trimEnd();
        const trimmed = line.trim();
        const keyBase = `${sIdx}-${lIdx}`;

        if (!trimmed) {
          flushList(keyBase);
          continue;
        }

        // Markdown Table: header line with '|' followed by separator line '|---|---|'
        const nextTrimmed = lIdx + 1 < lines.length ? lines[lIdx + 1].trim() : '';
        if (trimmed.includes('|') && isTableSeparatorLine(nextTrimmed)) {
          flushList(keyBase);
          const headers = parseTableRow(trimmed);
          const alignments = parseTableAlignments(nextTrimmed);
          const rows = [];
          lIdx += 2;
          while (lIdx < lines.length) {
            const rowTrimmed = lines[lIdx].trim();
            if (!rowTrimmed || !rowTrimmed.includes('|')) {
              lIdx--;
              break;
            }
            // Skip stray separator lines
            if (!isTableSeparatorLine(rowTrimmed)) {
              rows.push(parseTableRow(rowTrimmed));
            }
            lIdx++;
          }

          elements.push(
            <div
              key={`tbl-${keyBase}`}
              className="my-2.5 overflow-x-auto rounded-xl border border-slate-200 bg-white shadow-2xs"
            >
              <table className="w-full border-collapse text-left text-[13.5px]">
                <thead className="border-b border-slate-200 bg-slate-100/90 text-xs font-bold uppercase tracking-wide text-slate-700">
                  <tr>
                    {headers.map((h, hIdx) => (
                      <th
                        key={hIdx}
                        className={`whitespace-nowrap px-3 py-2 ${alignments[hIdx] || 'text-left'}`}
                      >
                        {renderInlineWithMath(h, `th-${keyBase}-${hIdx}`)}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {rows.map((cells, rIdx) => (
                    <tr key={rIdx} className="odd:bg-white even:bg-slate-50/50">
                      {headers.map((_, cIdx) => (
                        <td
                          key={cIdx}
                          className={`px-3 py-2 align-top text-slate-700 ${
                            alignments[cIdx] || 'text-left'
                          }`}
                        >
                          {renderInlineWithMath(cells[cIdx] || '', `td-${keyBase}-${rIdx}-${cIdx}`)}
                        </td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          );
          continue;
        }

        const ulMatch = trimmed.match(/^[-*•]\s+(.*)$/);
        const olMatch = trimmed.match(/^\d+[.)]\s+(.*)$/);
        if (ulMatch) {
          if (listItems.length > 0 && listOrdered) flushList(keyBase);
          listOrdered = false;
          listItems.push(ulMatch[1]);
          continue;
        }
        if (olMatch) {
          if (listItems.length > 0 && !listOrdered) flushList(keyBase);
          listOrdered = true;
          listItems.push(olMatch[1]);
          continue;
        }

        flushList(keyBase);

        if (/^(-{3,}|\*{3,})$/.test(trimmed)) {
          elements.push(<hr key={`hr-${keyBase}`} className="my-2 border-slate-200" />);
          continue;
        }

        if (trimmed.startsWith('>')) {
          const quoteText = trimmed.replace(/^>\s?/, '');
          elements.push(
            <blockquote
              key={`bq-${keyBase}`}
              className="my-1.5 border-l-2 border-[#800020]/50 bg-[#fbf0f2]/40 py-1 pl-3 text-slate-700"
            >
              {renderInlineWithMath(quoteText, `bqi-${keyBase}`)}
            </blockquote>
          );
          continue;
        }

        const hMatch = trimmed.match(/^(#{1,4})\s+(.*)$/);
        if (hMatch) {
          const level = hMatch[1].length;
          const headingCls =
            level <= 2
              ? 'mt-3 mb-1 text-base font-bold text-slate-900 border-b border-slate-100 pb-1'
              : 'mt-2.5 mb-1 text-[15px] font-bold text-[#800020]';
          elements.push(
            <p key={`h-${keyBase}`} className={headingCls}>
              {renderInlineWithMath(hMatch[2], `hi-${keyBase}`)}
            </p>
          );
          continue;
        }

        elements.push(
          <p key={`p-${keyBase}`} className="my-1 leading-relaxed">
            {renderInlineWithMath(trimmed, `pi-${keyBase}`)}
          </p>
        );
      }

      flushList(`${sIdx}-end`);
    });

    return elements;
  }, [content]);

  return <div className="min-w-0 space-y-1.5 text-[15px] leading-relaxed">{rendered}</div>;
}
