import React from 'react';
import { Clock, Cpu, FileText, User, Hash } from 'lucide-react';

export default function TokenUsage({ usage, duration, model, studentMetadata }) {
  return (
    <div className="metrics-strip">
      <div className="metric-item">
        <Cpu size={14} className="text-muted" />
        <span>Model:</span>
        <span className="metric-value">{model || 'N/A'}</span>
      </div>

      <div className="metric-item">
        <Clock size={14} className="text-muted" />
        <span>Time:</span>
        <span className="metric-value">{duration ? `${duration}s` : 'N/A'}</span>
      </div>

      {usage && (
        <>
          <div className="metric-item">
            <span>Input Tokens:</span>
            <span className="metric-value">{usage.input_tokens ?? 'N/A'}</span>
          </div>
          <div className="metric-item">
            <span>Output Tokens:</span>
            <span className="metric-value">{usage.output_tokens ?? 'N/A'}</span>
          </div>
          <div className="metric-item">
            <span>Total Tokens:</span>
            <span className="metric-value">{usage.total_tokens ?? 'N/A'}</span>
          </div>
        </>
      )}

      {studentMetadata && (
        <>
          <div className="metric-item">
            <FileText size={14} className="text-muted" />
            <span>Pages:</span>
            <span className="metric-value">{studentMetadata.total_pages_processed}</span>
          </div>

          {studentMetadata.name && (
            <div className="metric-item">
              <User size={14} className="text-muted" />
              <span>Student:</span>
              <span className="metric-value">{studentMetadata.name}</span>
            </div>
          )}

          {studentMetadata.roll_number && (
            <div className="metric-item">
              <Hash size={14} className="text-muted" />
              <span>Roll:</span>
              <span className="metric-value">{studentMetadata.roll_number}</span>
            </div>
          )}
        </>
      )}
    </div>
  );
}
