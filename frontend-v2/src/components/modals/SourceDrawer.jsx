import React from 'react'
import { ExternalLink, Globe, BookOpenCheck } from 'lucide-react'
import {
  Sheet,
  SheetContent,
  SheetHeader,
  SheetTitle,
  SheetDescription,
} from '@/components/ui/sheet'
import { evidenceCitation } from '../../lib/verify-chat.mjs'

/**
 * Evidence slide-over — shadcn Sheet pattern (Radix Dialog primitive,
 * zero new deps). Flat right-side panel: header (source title), body
 * (excerpt + verdict + lineage), footer (actions). MIT (shadcn).
 */
export function SourceDrawer({ source, isOpen, onClose, onCloseAutoFocus }) {
  // Re-check the link at the actual navigation surface; map metadata is not
  // a trust decision, and a malformed/unreported source has no link.
  const target = source?.citationStatus === 'reported_http_url'
    ? evidenceCitation(source.url).parsed
    : null
  return (
    <Sheet
      open={!!isOpen}
      modal={true}
      onOpenChange={(open) => {
        if (!open) onClose?.()
      }}
    >
      <SheetContent
        side="right"
        className="flex w-full max-w-[420px] flex-col gap-0 bg-hg-surface p-0 sm:max-w-[420px]"
        aria-label="Evidence passage"
        data-evidence-drawer=""
        onCloseAutoFocus={onCloseAutoFocus}
      >
        {source && (
          <>
            <SheetHeader className="flex-row items-center justify-between space-y-0 border-b border-hg-line px-5 py-4 pr-12 text-left">
              <div>
                <SheetTitle className="flex items-center gap-2 text-[14px] font-semibold text-hg-text">
                  <BookOpenCheck size={16} className="text-hg-accent" />
                  Evidence Passage
                </SheetTitle>
                <SheetDescription className="mt-0.5 text-[12px] text-hg-muted">
                  Reported passage and claim relationship
                </SheetDescription>
              </div>
            </SheetHeader>

            <div className="flex min-w-0 flex-1 flex-col gap-4 overflow-y-auto px-5 py-5" style={{ overflowWrap: 'anywhere' }}>
              {/* Source domain & relationship */}
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex min-w-0 items-center gap-1.5">
                  <Globe size={14} className="text-hg-muted" />
                  <span className="text-[12.5px] font-semibold text-hg-text2">
                    {target ? target.hostname : 'URL unavailable'}
                  </span>
                </div>
                <span className={`relationship-badge tone-${source.relationshipTone}`}>
                  {source.relationship}
                </span>
              </div>

              <h2 className="text-[18px] font-semibold leading-[1.35] text-hg-text">
                {source.title}
              </h2>

              <div className="h-px bg-hg-line" />

              {/* Full passage citation */}
              <div>
                <span className="mb-2 block text-[11.5px] font-bold uppercase tracking-[0.04em] text-hg-muted">
                  Reported passage
                </span>
                <blockquote className="rounded-md border-l-[3px] border-hg-accent bg-hg-sunken px-3.5 py-3 text-[13.5px] italic leading-[1.55] text-hg-text">
                  “{source.excerpt}”
                </blockquote>
              </div>

              {/* Provenance details */}
              <div>
                <span className="mb-2 block text-[11.5px] font-bold uppercase tracking-[0.04em] text-hg-muted">
                  Evidence Lineage
                </span>
                <dl className="flex flex-col gap-2.5 rounded-[10px] border border-hg-line bg-hg-sunken px-3.5 py-3">
                  <div className="flex justify-between text-[12.5px]">
                    <dt className="text-hg-text2">Entailment Status</dt>
                    <dd className="font-semibold text-hg-text">
                      {source.relationship || 'Not reported'}
                    </dd>
                  </div>
                  {source.reportedSource && <div className="flex flex-col gap-1 text-[12.5px]">
                    <dt className="text-hg-text2">Source name reported by verifier</dt>
                    <dd className="font-semibold text-hg-text"><bdi>{source.reportedSource}</bdi></dd>
                  </div>}
                  <div className="flex flex-col gap-1 text-[12.5px]">
                    <dt className="text-hg-text2">Citation destination (normalized from reported URL)</dt>
                    <dd className="text-hg-text">
                      {target ? <bdi>{target.href}</bdi> : source.citationStatus === 'not_reported'
                        ? 'No URL was reported.'
                        : 'Unsupported or malformed URL; navigation disabled.'}
                    </dd>
                  </div>
                  {source.claimNumber && <div className="flex justify-between text-[12.5px]">
                    <dt className="text-hg-text2">Claim</dt>
                    <dd className="font-semibold text-hg-text">{source.claimNumber}</dd>
                  </div>}
                </dl>
                <p className="mt-2 text-[12px] text-hg-muted">
                  This workspace does not independently check the reported source URL or passage.
                  An available link is not a guarantee of authenticity or destination safety.
                </p>
              </div>
            </div>

            <div className="flex justify-end border-t border-hg-line px-5 py-4">
              {target ? (
                <a
                  href={target.href}
                  target="_blank"
                  rel="noopener noreferrer"
                  aria-label={`Open reported URL on ${target.hostname} (opens in new tab)`}
                  className="inline-flex items-center gap-1.5 rounded-full bg-hg-accent px-4 py-2 text-[13px] font-semibold text-white transition-opacity hover:opacity-90"
                >
                  <span>Visit reported URL</span>
                  <ExternalLink size={14} />
                </a>
              ) : (
                <button
                  type="button"
                  onClick={onClose}
                  aria-label="Close evidence passage"
                  className="rounded-full border border-hg-line px-4 py-2 text-[13px] font-semibold text-hg-text transition-colors hover:bg-hg-sunken"
                >
                  Close
                </button>
              )}
            </div>
          </>
        )}
      </SheetContent>

      <style>{`
        [data-evidence-drawer] :is(button, a):focus-visible {
          outline: 2px solid var(--accent, currentColor);
          outline-offset: 2px;
        }
        .relationship-badge {
          display: inline-flex;
          align-items: center;
          padding: 3px 8px;
          border-radius: var(--radius-pill);
          font-size: 11px;
          font-weight: 600;
        }
        .tone-supported {
          background: var(--supported-bg);
          color: var(--supported);
          border: 1px solid var(--supported-border);
        }
        .tone-contradicted {
          background: var(--contradicted-bg);
          color: var(--contradicted);
          border: 1px solid var(--contradicted-border);
        }
        .tone-context {
          background: var(--uncertain-bg);
          color: var(--uncertain);
          border: 1px solid var(--uncertain-border);
        }
        @media (prefers-reduced-motion: reduce) {
          [data-state="open"], [data-state="closed"] {
            animation: none !important;
            transition: none !important;
          }
        }
      `}</style>
    </Sheet>
  )
}
