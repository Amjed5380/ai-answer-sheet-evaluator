import React, { useState } from 'react';
import { Layers, Code, Search, AlertCircle } from 'lucide-react';
import QuestionCard from './QuestionCard';
import JSONViewer from './JSONViewer';

export default function ExtractionResults({ extractionResult, filename }) {
  const [activeTab, setActiveTab] = useState('questions'); // 'questions' | 'json'
  const [searchQuery, setSearchQuery] = useState('');

  if (!extractionResult) {
    return (
      <div style={{ textAlign: 'center', padding: '3rem 1rem', color: 'var(--text-muted)' }}>
        <Layers size={36} style={{ marginBottom: '0.5rem', opacity: 0.5 }} />
        <p>No extraction results available yet.</p>
      </div>
    );
  }

  const { student_metadata, answers } = extractionResult;

  const filteredAnswers = (answers || []).filter((ans) => {
    if (!searchQuery) return true;
    const q = searchQuery.toLowerCase();
    const inQNum = ans.question_number?.toLowerCase().includes(q);
    const inBlocks = ans.content_blocks?.some((b) =>
      b.text?.toLowerCase().includes(q) ||
      b.detailed_description?.toLowerCase().includes(q) ||
      b.exact_labels_written?.some((lbl) => lbl.toLowerCase().includes(q))
    );
    const inLegacy =
      ans.verbatim_text?.toLowerCase().includes(q) ||
      ans.visual_descriptions?.some((v) =>
        v.detailed_description?.toLowerCase().includes(q) ||
        v.exact_labels_written?.some((lbl) => lbl.toLowerCase().includes(q))
      );
    return inQNum || inBlocks || inLegacy;
  });

  return (
    <div style={{ display: 'flex', flexDirection: 'column', height: '100%' }}>
      {/* Result Tabs & Filter Header */}
      <div style={{
        display: 'flex',
        alignItems: 'center',
        justifyContent: 'space-between',
        padding: '0.65rem 1rem',
        backgroundColor: 'var(--bg-primary)',
        borderBottom: '1px solid var(--border-color)',
        gap: '0.75rem',
        flexWrap: 'wrap'
      }}>
        <div className="tab-group">
          <button
            type="button"
            className={`tab-btn ${activeTab === 'questions' ? 'active' : ''}`}
            onClick={() => setActiveTab('questions')}
          >
            <span style={{ display: 'flex', alignItems: 'center', gap: '0.35rem' }}>
              <Layers size={13} />
              Questions ({answers?.length || 0})
            </span>
          </button>

          <button
            type="button"
            className={`tab-btn ${activeTab === 'json' ? 'active' : ''}`}
            onClick={() => setActiveTab('json')}
          >
            <span style={{ display: 'flex', alignItems: 'center', gap: '0.35rem' }}>
              <Code size={13} />
              Structured JSON
            </span>
          </button>
        </div>

        {activeTab === 'questions' && (
          <div style={{ position: 'relative', minWidth: '180px' }}>
            <Search size={14} style={{ position: 'absolute', left: '8px', top: '50%', transform: 'translateY(-50%)', color: 'var(--text-muted)' }} />
            <input
              type="text"
              placeholder="Filter questions..."
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              style={{
                width: '100%',
                padding: '0.3rem 0.5rem 0.3rem 1.8rem',
                fontSize: '0.8rem',
                borderRadius: 'var(--radius-sm)',
                border: '1px solid var(--border-color)',
                outline: 'none',
                fontFamily: 'var(--font-sans)'
              }}
            />
          </div>
        )}
      </div>

      {/* Main Content Area */}
      <div style={{ flex: 1, overflowY: 'auto', padding: '1rem', backgroundColor: 'var(--bg-secondary)' }}>
        {activeTab === 'questions' ? (
          <div>
            {filteredAnswers.length === 0 ? (
              <div style={{ textAlign: 'center', padding: '2.5rem 1rem', color: 'var(--text-muted)' }}>
                <AlertCircle size={28} style={{ marginBottom: '0.5rem' }} />
                <p>No questions matched your filter.</p>
              </div>
            ) : (
              <div className="questions-list">
                {filteredAnswers.map((answer, index) => (
                  <QuestionCard key={index} answer={answer} />
                ))}
              </div>
            )}
          </div>
        ) : (
          <JSONViewer data={extractionResult} filename={filename || 'extracted_result.json'} />
        )}
      </div>
    </div>
  );
}
