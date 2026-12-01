import React, { useState } from 'react';
import { Copy, Download, Check } from 'lucide-react';

export default function JSONViewer({ data, filename = 'extraction_result.json' }) {
  const [copied, setCopied] = useState(false);

  const jsonString = JSON.stringify(data, null, 2);

  const handleCopy = () => {
    navigator.clipboard.writeText(jsonString);
    setCopied(true);
    setTimeout(() => setCopied(false), 2000);
  };

  const handleDownload = () => {
    const blob = new Blob([jsonString], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = filename.endsWith('.json') ? filename : `${filename}.json`;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
  };

  return (
    <div className="json-viewer-container">
      <div className="json-toolbar">
        <button
          type="button"
          onClick={handleCopy}
          className="btn btn-outline btn-sm"
          style={{ color: '#e2e8f0', borderColor: '#475569' }}
          title="Copy JSON to Clipboard"
        >
          {copied ? <Check size={14} className="text-green-400" /> : <Copy size={14} />}
          <span>{copied ? 'Copied!' : 'Copy JSON'}</span>
        </button>

        <button
          type="button"
          onClick={handleDownload}
          className="btn btn-primary btn-sm"
          title="Download JSON File"
        >
          <Download size={14} />
          <span>Download JSON</span>
        </button>
      </div>

      <pre className="json-code">
        <code>{jsonString}</code>
      </pre>
    </div>
  );
}
