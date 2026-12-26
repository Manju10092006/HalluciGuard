import React, { useState } from 'react'
import { BrandMark } from '../common/BrandMark'
import { VerificationStatus } from './VerificationStatus'
import { EvidenceTrace } from './EvidenceTrace'
import { ClaimList } from './ClaimList'
import { CorrectionView } from './CorrectionView'
import { AgentActivity } from './AgentActivity'
import { isReleasedResult, requestVerificationReportDownload } from '../../lib/verification-report.mjs'

export function HalluciGuardMessage({ message, onOpenSource }) {
  const [downloadNotice, setDownloadNotice] = useState('')
  const canDownload = isReleasedResult(message)
  const handleDownload = () => {
    setDownloadNotice(requestVerificationReportDownload(message)
      ? 'Report download requested. Review the displayed text before sharing.'
      : 'Could not request this report download.')
  }
  return (
    <article className="halluciguard-message-row" aria-label="Verification result">
      <div className="message-header-row">
        <BrandMark size={18} />
        <span className="agent-name-tag">HalluciGuard</span>
        {message.timestamp && (
          <span className="message-time-tag">· {message.timestamp}</span>
        )}
      </div>

      <div className="message-body">
        <header className="case-file-heading">
          <span className="case-file-index">CASE FILE / VERIFICATION</span>
          <div className="case-file-actions">
            <span className="case-file-tally">{message.claims?.length || 0} claims / {message.sources?.length || 0} passages</span>
            {canDownload && (
              <button type="button" className="case-file-download"
                aria-label="Download this released verification report (JSON)" onClick={handleDownload}>
                Download report (JSON)
              </button>
            )}
          </div>
        </header>
        {downloadNotice && <p className="case-file-diagnostic" role="status">{downloadNotice}</p>}
        {/* Priority 1: Answer text */}
        <div className="answer-text">
          <p className="case-file-answer">{message.text}</p>
        </div>

        {/* Priority 2: Verification status */}
        {message.status && (
          <VerificationStatus
            status={message.status}
            title={message.statusTitle}
            description={message.statusDescription}
          />
        )}

        {/* Correction before/after if present */}
        {message.correction && (
          <CorrectionView correction={message.correction} />
        )}

        {message.claimTraceIsDiagnostic && !!message.claims?.length && (
          <p className="case-file-diagnostic">These reports describe individual claims. The answer remains withheld.</p>
        )}

        {/* Priority 3: Evidence Trace */}
        {message.sources && message.sources.length > 0 && (
          <EvidenceTrace
            summary={message.evidenceSummary}
            sources={message.sources}
            onOpenSource={onOpenSource}
          />
        )}

        {/* Priority 4: Claim-level verification */}
        {message.claims && message.claims.length > 0 && (
          <ClaimList claims={message.claims} />
        )}

        {/* Priority 5: Agent activity pipeline disclosure */}
        <AgentActivity stages={message.stages} />
      </div>

      <style>{`
        .halluciguard-message-row {
          display: flex;
          flex-direction: column;
          width: 100%;
          margin: 20px 0;
          animation: message-fade 220ms ease-out;
        }

        .message-header-row {
          display: flex;
          align-items: center;
          gap: 8px;
          margin-bottom: 8px;
        }

        .agent-name-tag {
          font-size: 12px;
          font-weight: 600;
          color: var(--text-muted);
          letter-spacing: 0.02em;
        }

        .message-time-tag {
          font-size: 11px;
          color: var(--text-muted);
        }

        .message-body {
          padding: clamp(14px, 4vw, 28px);
          border: 1px solid var(--border);
          border-radius: 18px;
          background: var(--surface);
          min-width: 0;
          overflow-wrap: anywhere;
          color: var(--text-primary);
        }

        .case-file-heading {
          display: flex;
          justify-content: space-between;
          align-items: center;
          gap: 8px 16px;
          flex-wrap: wrap;
          border-bottom: 1px solid var(--border);
          padding-bottom: 12px;
          margin-bottom: 16px;
          font: 11px/1.4 var(--font-mono, monospace);
        }
        .case-file-index {
          color: var(--text-primary);
          letter-spacing: .10em;
          font-weight: 700;
        }
        .case-file-actions {
          display: flex;
          align-items: center;
          flex-wrap: wrap;
          gap: 6px 12px;
        }
        .case-file-download {
          padding: 4px 8px;
          border: 1px solid var(--border);
          border-radius: 6px;
          color: var(--accent);
          font: inherit;
          cursor: pointer;
        }
        .case-file-download:hover { background: var(--surface-sunken); }
        .case-file-tally, .case-file-diagnostic { color: var(--text-secondary); }
        .case-file-diagnostic {
          font-size: 12px;
          margin: 12px 0;
        }
        .case-file-answer { max-width: 64ch; }
        .message-body :is(button, summary, a):focus-visible {
          outline: 2px solid var(--accent, currentColor);
          outline-offset: -3px;
        }
        @media (prefers-reduced-motion: reduce) {
          .halluciguard-message-row { animation: none; }
        }

        .answer-text {
          font-size: 15px;
          line-height: 1.6;
          color: var(--text-primary);
        }

        .answer-text p {
          margin: 0 0 10px;
        }

        @keyframes message-fade {
          from {
            opacity: 0;
            transform: translateY(6px);
          }
          to {
            opacity: 1;
            transform: translateY(0);
          }
        }
      `}</style>
    </article>
  )
}
