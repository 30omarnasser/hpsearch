export function fmtNum(v, digits = 4) {
  if (v == null) return '—'
  if (typeof v === 'number') return v.toFixed(digits)
  return String(v)
}

export function stateColor(state) {
  switch (state) {
    case 'COMPLETE':  return '#22c55e'
    case 'PRUNED':    return '#f59e0b'
    case 'FAIL':      return '#ef4444'
    default:          return '#6b7280'
  }
}

export function paramKeys(trials) {
  const keys = new Set()
  for (const t of trials) {
    if (t.params) Object.keys(t.params).forEach(k => keys.add(k))
  }
  return [...keys]
}

export function completedTrials(trials) {
  return trials.filter(t => t.state === 'COMPLETE' && t.value != null)
}
