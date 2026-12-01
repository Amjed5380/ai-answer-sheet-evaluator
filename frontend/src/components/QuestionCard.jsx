import React, { useMemo } from 'react';
import { Layers, AlertCircle, Image as ImageIcon, Tag, Hash, FileText } from 'lucide-react';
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

/**
 * Renders an in-line visual content block positioned at its actual chronological reading position.
 */
function VisualContentBlock({ block, index }) {
  const { visual_type, exact_labels_written, detailed_description } = block;

  return (
    <div className="visual-block-item" key={index}>
      <div className="visual-block-header">
        <span className="visual-type-badge">
          <ImageIcon size={12} style={{ display: 'inline', marginRight: '4px', verticalAlign: 'middle' }} />
          {visual_type || 'Visual Element'}
        </span>
        <span className="visual-position-tag">Figure in reading flow</span>
      </div>

      {exact_labels_written && exact_labels_written.length > 0 && (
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

      {detailed_description && (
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

export default function QuestionCard({ answer }) {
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
}
