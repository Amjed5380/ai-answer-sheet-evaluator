import React, { memo, useMemo, useState } from 'react';
import { AlertCircle, Image as ImageIcon } from 'lucide-react';
import katex from 'katex';

/**
 * Parses and formats verbatim text:
 * - Highlights [struck: ...] as deleted text
 * - Highlights [illegible] as warning text
 * - Formats inline ($...$) and block ($$...$$) LaTeX expressions using KaTeX
 * - Preserves line breaks, incomplete sentences, repeated words, and original spacing
 */
function FormattedVerbatim({ text }) {
  const renderedContent = useMemo(() => {
    if (!text) return null;

    const parts = [];
    let lastIndex = 0;
    
    // Regex matching: LaTeX ($$...$$ or $...$), struck ([struck: ...]), illegible ([illegible])
    const regex = /(\$\$[\s\S]+?\$\$|\$[^\$\n]+?\$|\[struck:\s*[\s\S]*?\]|\[illegible\])/g;
    let match;

    while ((match = regex.exec(text)) !== null) {
      if (match.index > lastIndex) {
        parts.push({
          type: 'text',
          content: text.slice(lastIndex, match.index),
        });
      }

      const matchedStr = match[0];

      if (matchedStr.startsWith('$$') && matchedStr.endsWith('$$')) {
        const math = matchedStr.slice(2, -2).trim();
        parts.push({ type: 'math-block', math });
      } else if (matchedStr.startsWith('$') && matchedStr.endsWith('$')) {
        const math = matchedStr.slice(1, -1).trim();
        parts.push({ type: 'math-inline', math });
      } else if (matchedStr.startsWith('[struck:')) {
        const struckContent = matchedStr.replace(/^\[struck:\s*/, '').replace(/\]$/, '');
        parts.push({ type: 'struck', content: struckContent });
      } else if (matchedStr === '[illegible]') {
        parts.push({ type: 'illegible' });
      }

      lastIndex = regex.lastIndex;
    }

    if (lastIndex < text.length) {
      parts.push({
        type: 'text',
        content: text.slice(lastIndex),
      });
    }

    return parts.map((part, idx) => {
      if (part.type === 'text') {
        return <span key={idx}>{part.content}</span>;
      }
      if (part.type === 'struck') {
        return (
          <span key={idx} className="struck-text" title="Crossed-out text">
            {part.content}
          </span>
        );
      }
      if (part.type === 'illegible') {
        return (
          <span key={idx} className="illegible-text" title="Unreadable handwriting">
            [illegible]
          </span>
        );
      }
      if (part.type === 'math-inline') {
        try {
          const html = katex.renderToString(part.math, { throwOnError: false });
          return <span key={idx} dangerouslySetInnerHTML={{ __html: html }} />;
        } catch (e) {
          return <code key={idx} className="math-fallback">${part.math}$</code>;
        }
      }
      if (part.type === 'math-block') {
        try {
          const html = katex.renderToString(part.math, { displayMode: true, throwOnError: false });
          return <div key={idx} dangerouslySetInnerHTML={{ __html: html }} style={{ margin: '0.5rem 0' }} />;
        } catch (e) {
          return <pre key={idx} className="math-fallback">$${part.math}$$</pre>;
        }
      }
      return null;
    });
  }, [text]);

  return <div className="verbatim-content">{renderedContent}</div>;
}

function renderStructuredCellBody(cell) {
  const segments = cell?.segments || [];
  const lines = cell?.lines || [];
  const rawText = cell?.text || '';

  if (segments.length > 0) {
    return (
      <div className="space-y-1">
        {segments.map((seg, idx) =>
          seg.segment_type === 'heading' ? (
            <div key={idx} className="font-semibold text-slate-900">
              {seg.text}
            </div>
          ) : (
            <div key={idx} className="whitespace-pre-line text-slate-800">
              {seg.text}
            </div>
          )
        )}
      </div>
    );
  }

  const display = lines.length > 0 ? lines.join('\n') : rawText;
  if (!display) {
    return <span className="italic text-slate-400">(empty)</span>;
  }
  return <div className="whitespace-pre-line text-slate-800">{display}</div>;
}

function renderLogicalCellBody(cell) {
  const lines = cell?.lines || [];
  const rawText = cell?.text || '';
  const display = lines.length > 0 ? lines.join('\n') : rawText;
  if (!display) {
    return <span className="italic text-slate-400">(empty)</span>;
  }
  return <div className="whitespace-pre-line text-slate-800">{display}</div>;
}

/**
 * Renders an in-line visual content block positioned at its actual chronological reading position.
 */
function VisualContentBlock({ block, index }) {
  const {
    visual_type,
    exact_labels_written,
    detailed_description,
    table_headers = [],
    table_rows = [],
    structured_table = null,
    structured_diagram = null,
  } = block;

  const hasDeepTable =
    structured_table &&
    ((structured_table.columns && structured_table.columns.length > 0) ||
      (structured_table.logical_points && structured_table.logical_points.length > 0) ||
      (structured_table.rows && structured_table.rows.length > 0));

  const hasLegacyTable =
    !hasDeepTable &&
    ((table_headers && table_headers.length > 0) || (table_rows && table_rows.length > 0));

  const hasStructuredTable = hasDeepTable || hasLegacyTable;

  const logicalPoints = structured_table?.logical_points || [];
  const physicalRows = structured_table?.rows || [];
  const hasSeparateLogicalPoints =
    logicalPoints.length > 0 && physicalRows.length > 0 && logicalPoints.length !== physicalRows.length;

  const [tableViewMode, setTableViewMode] = useState('logical'); // 'logical' | 'physical'
  const [showDiagnostics, setShowDiagnostics] = useState(false);

  const hasStructuredDiagram =
    structured_diagram &&
    ((structured_diagram.components && structured_diagram.components.length > 0) ||
      (structured_diagram.connections && structured_diagram.connections.length > 0) ||
      structured_diagram.visual_description);

  const diagComponents = structured_diagram?.components || [];
  const diagConnections = structured_diagram?.connections || [];
  const compById = useMemo(() => {
    const map = {};
    diagComponents.forEach((c) => {
      if (c.id) map[c.id] = c.label || c.id;
    });
    return map;
  }, [diagComponents]);

  return (
    <div className="visual-block-item" key={index}>
      <div className="visual-block-header">
        <span className="visual-type-badge">
          <ImageIcon size={12} style={{ display: 'inline', marginRight: '4px', verticalAlign: 'middle' }} />
          {structured_diagram?.visual_type || structured_table?.visual_type || visual_type || 'Visual Element'}
        </span>
        <span className="visual-position-tag">Figure in reading flow</span>
      </div>

      {hasDeepTable && (
        <div style={{ marginTop: '0.55rem', overflowX: 'auto' }}>
          <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
            <div className="flex flex-wrap items-center gap-2">
              <span className="visual-label-heading" style={{ marginBottom: 0 }}>
                EXTRACTED TABLE STRUCTURE:
              </span>
              {structured_table.table_title && (
                <span className="rounded bg-orange-100 px-2 py-0.5 text-[11px] font-semibold text-orange-900">
                  {structured_table.table_title}
                </span>
              )}
              <span className="rounded bg-slate-100 px-2 py-0.5 font-mono text-[10px] text-slate-600">
                {structured_table.column_count} cols &bull;{' '}
                {logicalPoints.length > 0
                  ? `${logicalPoints.length} comparison points`
                  : `${structured_table.row_count} rows`}
                {hasSeparateLogicalPoints ? ` (${physicalRows.length} physical rows)` : ''}
              </span>
            </div>

            <div className="flex items-center gap-1.5">
              {hasSeparateLogicalPoints && (
                <div className="inline-flex rounded border border-orange-200 bg-white p-0.5 text-[10px]">
                  <button
                    type="button"
                    onClick={() => setTableViewMode('logical')}
                    className={`rounded px-2 py-0.5 font-semibold ${
                      tableViewMode === 'logical' ? 'bg-orange-100 text-orange-950' : 'text-slate-600'
                    }`}
                  >
                    Points ({logicalPoints.length})
                  </button>
                  <button
                    type="button"
                    onClick={() => setTableViewMode('physical')}
                    className={`rounded px-2 py-0.5 font-semibold ${
                      tableViewMode === 'physical' ? 'bg-orange-100 text-orange-950' : 'text-slate-600'
                    }`}
                  >
                    Physical Grid ({physicalRows.length})
                  </button>
                </div>
              )}
              <button
                type="button"
                onClick={() => setShowDiagnostics((v) => !v)}
                className="rounded border border-slate-200 bg-white px-2 py-0.5 text-[10px] font-medium text-slate-500 hover:text-slate-800"
              >
                {showDiagnostics ? 'Hide Diagnostics' : 'Diagnostics'}
              </button>
            </div>
          </div>

          <table className="w-full border-collapse rounded-lg border border-orange-200 bg-white text-left text-xs">
            {structured_table.columns && structured_table.columns.length > 0 && (
              <thead className="bg-orange-100/80 text-orange-950">
                <tr>
                  {logicalPoints.length > 0 && tableViewMode === 'logical' && (
                    <th className="w-10 border border-orange-200 px-2 py-2 text-center font-bold">#</th>
                  )}
                  {structured_table.columns.map((col, hIdx) => (
                    <th key={col.column_id || hIdx} className="border border-orange-200 px-3 py-2 font-bold">
                      {col.header || <span className="italic text-orange-700/70">({col.column_id || `col_${hIdx + 1}`})</span>}
                    </th>
                  ))}
                </tr>
              </thead>
            )}
            <tbody>
              {logicalPoints.length > 0 && tableViewMode === 'logical'
                ? logicalPoints.map((pt, pIdx) => (
                    <tr key={pt.point_id ?? pIdx} className={pIdx % 2 === 1 ? 'bg-orange-50/40' : 'bg-white'}>
                      <td className="border border-orange-200 px-2 py-2 text-center font-mono text-[11px] font-semibold text-orange-800">
                        {pt.point_id ?? pIdx + 1}
                      </td>
                      {(pt.cells || []).map((cell, cIdx) => (
                        <td
                          key={`${pt.point_id ?? pIdx}_${cell.column_id || cIdx}`}
                          className={`border border-orange-200 px-3 py-2 align-top ${
                            cell.uncertain ? 'bg-amber-50/80' : ''
                          }`}
                        >
                          {renderLogicalCellBody(cell)}
                          {cell.uncertain && (
                            <span className="mt-1 inline-block rounded bg-amber-200 px-1.5 py-0.5 text-[10px] font-semibold text-amber-900">
                              uncertain
                            </span>
                          )}
                        </td>
                      ))}
                    </tr>
                  ))
                : physicalRows.map((row, rIdx) => (
                    <tr key={row.row_index ?? rIdx} className={rIdx % 2 === 1 ? 'bg-orange-50/40' : 'bg-white'}>
                      {(row.cells || []).map((cell, cIdx) => (
                        <td
                          key={`${row.row_index ?? rIdx}_${cell.column_id || cIdx}`}
                          rowSpan={cell.row_span || 1}
                          colSpan={cell.col_span || 1}
                          className={`border border-orange-200 px-3 py-2 align-top ${
                            cell.uncertain ? 'bg-amber-50/80' : ''
                          }`}
                        >
                          {renderStructuredCellBody(cell)}
                          {cell.uncertain && (
                            <span className="mt-1 inline-block rounded bg-amber-200 px-1.5 py-0.5 text-[10px] font-semibold text-amber-900">
                              uncertain
                            </span>
                          )}
                          {showDiagnostics && (cell.bounding_box || cell.ocr_confidence != null) && (
                            <div className="mt-1 font-mono text-[10px] text-slate-400">
                              {cell.bounding_box ? `bbox:[${cell.bounding_box.join(',')}] ` : ''}
                              {cell.ocr_confidence != null ? `conf:${Math.round(cell.ocr_confidence * 100)}%` : ''}
                            </div>
                          )}
                        </td>
                      ))}
                    </tr>
                  ))}
            </tbody>
          </table>

          {showDiagnostics && (
            <div className="mt-1.5 rounded border border-slate-200 bg-slate-50 px-2.5 py-1.5 font-mono text-[10px] text-slate-600">
              table_id={structured_table.table_id} | page={structured_table.page_number} | physical_rows=
              {physicalRows.length} | logical_points={logicalPoints.length}
              {structured_table.extraction_confidence != null
                ? ` | confidence=${Math.round(structured_table.extraction_confidence * 100)}%`
                : ''}
            </div>
          )}
        </div>
      )}

      {hasLegacyTable && (
        <div style={{ marginTop: '0.55rem', overflowX: 'auto' }}>
          <div className="visual-label-heading" style={{ marginBottom: '0.35rem' }}>
            EXTRACTED TABLE STRUCTURE:
          </div>
          <table className="w-full border-collapse rounded-lg border border-orange-200 bg-white text-left text-xs">
            {table_headers && table_headers.length > 0 && (
              <thead className="bg-orange-100/80 text-orange-950">
                <tr>
                  {table_headers.map((hdr, hIdx) => (
                    <th key={hIdx} className="border border-orange-200 px-3 py-2 font-bold">
                      {hdr}
                    </th>
                  ))}
                </tr>
              </thead>
            )}
            <tbody>
              {table_rows.map((row, rIdx) => {
                const cells = Array.isArray(row) ? row : row?.cells || [];
                return (
                  <tr key={rIdx} className={rIdx % 2 === 1 ? 'bg-orange-50/40' : 'bg-white'}>
                    {cells.map((cell, cIdx) => (
                      <td key={cIdx} className="border border-orange-200 px-3 py-2 align-top whitespace-pre-line text-slate-800">
                        {cell || <span className="italic text-slate-400">(empty)</span>}
                      </td>
                    ))}
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}

      {hasStructuredDiagram && (
        <div className="mt-2.5 space-y-2.5">
          {structured_diagram.visual_description && (
            <div>
              <div className="visual-label-heading">VISUAL DESCRIPTION:</div>
              <div className="visual-desc-text">{structured_diagram.visual_description}</div>
            </div>
          )}

          {diagComponents.length > 0 && (
            <div>
              <div className="visual-label-heading">COMPONENTS EXTRACTED ({diagComponents.length}):</div>
              <div className="labels-tags">
                {diagComponents.map((comp, cIdx) => (
                  <span key={comp.id || cIdx} className="label-pill">
                    {comp.label}
                    {comp.container_id && compById[comp.container_id]
                      ? ` (in ${compById[comp.container_id]})`
                      : comp.position
                      ? ` (${comp.position})`
                      : ''}
                  </span>
                ))}
              </div>
            </div>
          )}

          {diagConnections.length > 0 && (
            <div>
              <div className="visual-label-heading">ARROWS &amp; CONNECTIONS ({diagConnections.length}):</div>
              <ul className="space-y-1 rounded-lg border border-orange-200 bg-white p-2.5 text-xs text-slate-800">
                {diagConnections.map((conn, cIdx) => {
                  const src = compById[conn.source] || conn.source;
                  const tgt = compById[conn.target] || conn.target;
                  const arrow =
                    conn.direction === 'bidirectional' ? '⇄' : conn.direction === 'undirected' ? '—' : '→';
                  return (
                    <li key={cIdx} className="flex flex-wrap items-center gap-1.5">
                      <span className="font-semibold text-slate-900">{src}</span>
                      <span className="font-bold text-orange-700">{arrow}</span>
                      <span className="font-semibold text-slate-900">{tgt}</span>
                      <span className="text-[11px] text-slate-500">
                        ({conn.direction}
                        {conn.orientation ? `, ${conn.orientation}` : ''}
                        {conn.label ? `, "${conn.label}"` : ''})
                      </span>
                      {conn.uncertain && (
                        <span className="rounded bg-amber-100 px-1.5 py-0.5 text-[10px] font-semibold text-amber-800">
                          uncertain
                        </span>
                      )}
                    </li>
                  );
                })}
              </ul>
            </div>
          )}

          {structured_diagram.uncertain_elements && structured_diagram.uncertain_elements.length > 0 && (
            <div className="rounded-lg border border-amber-200 bg-amber-50 px-3 py-2 text-xs text-amber-900">
              <strong>Uncertain elements:</strong> {structured_diagram.uncertain_elements.join('; ')}
            </div>
          )}
        </div>
      )}

      {!hasStructuredTable && !hasStructuredDiagram && exact_labels_written && exact_labels_written.length > 0 && (
        <div style={{ marginTop: '0.4rem' }}>
          <div className="visual-label-heading">EXACT LABELS WRITTEN:</div>
          <div className="labels-tags">
            {exact_labels_written.map((lbl, lIdx) => (
              <span key={lIdx} className="label-pill">
                {lbl}
              </span>
            ))}
          </div>
        </div>
      )}

      {!hasStructuredDiagram && detailed_description && (
        <div style={{ marginTop: '0.45rem' }}>
          <div className="visual-label-heading">DETAILED OBJECTIVE DESCRIPTION:</div>
          <div className="visual-desc-text">
            {detailed_description}
          </div>
        </div>
      )}
    </div>
  );
}

const QuestionCard = memo(function QuestionCard({ answer }) {
  const {
    question_number,
    page_numbers,
    content_blocks = [],
    verbatim_text,
    has_visuals: legacyHasVisuals,
    visual_descriptions: legacyVisuals,
    legibility_notes,
  } = answer;

  // Compute blocks if legacy structure is received
  const blocks = useMemo(() => {
    if (content_blocks && content_blocks.length > 0) {
      return content_blocks;
    }
    // Fallback migration for legacy responses
    const migrated = [];
    if (verbatim_text) {
      migrated.push({ type: 'text', text: verbatim_text });
    }
    if (legacyVisuals && legacyVisuals.length > 0) {
      legacyVisuals.forEach((v) => {
        migrated.push({
          type: 'visual',
          visual_type: v.visual_type,
          exact_labels_written: v.exact_labels_written || [],
          detailed_description: v.detailed_description,
        });
      });
    }
    return migrated;
  }, [content_blocks, verbatim_text, legacyVisuals]);

  const visualCount = blocks.filter((b) => b.type === 'visual').length;
  const textCount = blocks.filter((b) => b.type === 'text').length;

  return (
    <div className="question-card">
      <div className="question-card-header">
        <div className="question-title-area">
          <span className="question-badge">Question {question_number}</span>
          <span className="pages-badge">
            {page_numbers?.length > 1
              ? `Pages: ${page_numbers.join(', ')} (Continued)`
              : `Page: ${page_numbers?.[0] ?? 'N/A'}`}
          </span>
          {blocks.length > 0 && (
            <span className="blocks-count-badge" title="Number of sequential content blocks">
              {blocks.length} {blocks.length === 1 ? 'block' : 'blocks'}
            </span>
          )}
        </div>
        {visualCount > 0 && (
          <span className="model-badge" style={{ backgroundColor: '#fff7ed', color: '#c2410c', borderColor: '#fed7aa' }}>
            <ImageIcon size={12} /> {visualCount} {visualCount === 1 ? 'Visual' : 'Visuals'}
          </span>
        )}
      </div>

      {/* Sequential ordered content blocks */}
      <div className="content-blocks-flow">
        {blocks.length === 0 ? (
          <div className="empty-response-notice">
            [Empty answer / no content provided for this question]
          </div>
        ) : (
          blocks.map((block, idx) => {
            if (block.type === 'visual') {
              return <VisualContentBlock key={idx} block={block} index={idx} />;
            }

            // Text block
            return (
              <div key={idx} className="text-block-item">
                {blocks.length > 1 && (
                  <div className="section-label" style={{ fontSize: '0.7rem', marginBottom: '0.2rem' }}>
                    {idx === 0 ? 'Answer Text' : 'Continued Answer Text'}
                  </div>
                )}
                {block.text ? (
                  <FormattedVerbatim text={block.text} />
                ) : (
                  <div className="empty-response-notice">[Empty text block]</div>
                )}
              </div>
            );
          })
        )}
      </div>

      {/* Legibility notes */}
      {legibility_notes && (
        <div className="legibility-box">
          <AlertCircle size={14} />
          <span><strong>Legibility Note:</strong> {legibility_notes}</span>
        </div>
      )}

      <div className="forensic-notice">
        Forensic extraction &bull; Sequential reading order preserved &bull; No marks assigned
      </div>
    </div>
  );
});

export default QuestionCard;
