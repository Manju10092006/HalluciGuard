export function VerificationProgress() {
  return (
    <p className="waiting-for-verifier" role="status">
      Waiting for the verification service… Stage results will appear when it replies.
      <style>{`
        .waiting-for-verifier {
          margin: 16px 0;
          padding: 12px 16px;
          border: 1px solid var(--border);
          border-radius: var(--radius-inline);
          color: var(--text-secondary);
          background: var(--surface);
        }
      `}</style>
    </p>
  )
}
