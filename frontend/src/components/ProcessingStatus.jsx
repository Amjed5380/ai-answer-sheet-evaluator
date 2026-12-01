import React from 'react';
import { Loader2 } from 'lucide-react';

export default function ProcessingStatus({ model, step }) {
  return (
    <div className="processing-box">
      <div className="spinner"></div>
      <div className="processing-title">Digitizing Answer Sheet</div>
      <div className="processing-desc">
        {step || 'Processing entire document in a single Gemini pass...'}
      </div>
      <span className="model-badge">
        Engine: {model || 'Gemini'}
      </span>
    </div>
  );
}
