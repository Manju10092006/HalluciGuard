export function AgentActivity({ stages = [] }) {
  if (!stages.length) return <p className="agent-trace-empty">No agent trace was returned for this run.</p>

  return (
    <details className="agent-trace">
      <summary>Verification pipeline details</summary>
      <ul>
        {stages.map(({ id, name, label, reason }) => (
          <li key={id}>
            <strong>{name}</strong> · {label}
            {reason && <div className="stage-reason">{reason}</div>}
          </li>
        ))}
      </ul>
      <style>{`
        .agent-trace, .agent-trace-empty {
          margin: 14px 0;
          font-size: 13px;
          color: var(--text-secondary);
        }
        .agent-trace summary { cursor: pointer; }
        .agent-trace ul { margin: 8px 0 0; padding: 0; list-style: none; }
        .agent-trace li { padding: 8px 0; border-top: 1px solid var(--border); }
        .agent-trace .stage-reason { color: var(--text-muted); overflow-wrap: anywhere; }
      `}</style>
    </details>
  )
}
