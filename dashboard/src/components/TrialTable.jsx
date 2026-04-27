import React, { useState, useMemo } from 'react'
import { fmtNum, stateColor, paramKeys } from '../lib/utils'

export default function TrialTable({ trials, bestTrialNumber }) {
  const [sort, setSort] = useState({ key: 'value', dir: 1 })
  const [filter, setFilter] = useState('ALL')

  const keys = useMemo(() => paramKeys(trials), [trials])

  const filtered = useMemo(() => {
    return trials.filter(t => filter === 'ALL' || t.state === filter)
  }, [trials, filter])

  const sorted = useMemo(() => {
    return [...filtered].sort((a, b) => {
      let av = sort.key === 'value' ? a.value : a.params?.[sort.key]
      let bv = sort.key === 'value' ? b.value : b.params?.[sort.key]
      if (av == null) return 1
      if (bv == null) return -1
      return (av < bv ? -1 : av > bv ? 1 : 0) * sort.dir
    })
  }, [filtered, sort])

  const toggleSort = (key) => {
    setSort(s => s.key === key ? { key, dir: -s.dir } : { key, dir: 1 })
  }

  const states = ['ALL', 'COMPLETE', 'PRUNED', 'FAIL']

  const Th = ({ col }) => (
    <th
      onClick={() => toggleSort(col)}
      style={{
        padding: '10px 14px', textAlign: 'left', cursor: 'pointer',
        color: sort.key === col ? '#38bdf8' : '#64748b',
        fontSize: 11, letterSpacing: 1, textTransform: 'uppercase',
        fontFamily: 'JetBrains Mono', fontWeight: 600,
        whiteSpace: 'nowrap', userSelect: 'none',
        borderBottom: '1px solid #1e293b',
      }}
    >
      {col} {sort.key === col ? (sort.dir === 1 ? '↑' : '↓') : ''}
    </th>
  )

  return (
    <div style={{ background: '#0f172a', border: '1px solid #1e293b', borderRadius: 12, overflow: 'hidden' }}>
      {/* Header row */}
      <div style={{ padding: '16px 20px', borderBottom: '1px solid #1e293b', display: 'flex', gap: 8, alignItems: 'center', flexWrap: 'wrap' }}>
        <span style={{ color: '#94a3b8', fontSize: 12, letterSpacing: 2, textTransform: 'uppercase', fontFamily: 'JetBrains Mono', flex: 1 }}>
          All Trials
        </span>
        {states.map(s => (
          <button key={s} onClick={() => setFilter(s)} style={{
            padding: '4px 12px', borderRadius: 6, border: '1px solid',
            borderColor: filter === s ? '#38bdf8' : '#1e293b',
            background: filter === s ? '#0c2d47' : 'transparent',
            color: filter === s ? '#38bdf8' : '#475569',
            fontFamily: 'JetBrains Mono', fontSize: 11, cursor: 'pointer',
          }}>{s}</button>
        ))}
      </div>

      {/* Table */}
      <div style={{ overflowX: 'auto' }}>
        <table style={{ width: '100%', borderCollapse: 'collapse' }}>
          <thead>
            <tr>
              <Th col="trial_number" />
              <th style={{ padding: '10px 14px', textAlign: 'left', color: '#64748b', fontSize: 11, letterSpacing: 1, textTransform: 'uppercase', fontFamily: 'JetBrains Mono', borderBottom: '1px solid #1e293b' }}>State</th>
              <Th col="value" />
              {keys.map(k => <Th key={k} col={k} />)}
              <th style={{ padding: '10px 14px', color: '#64748b', fontSize: 11, borderBottom: '1px solid #1e293b', fontFamily: 'JetBrains Mono', textTransform: 'uppercase' }}>Duration</th>
            </tr>
          </thead>
          <tbody>
            {sorted.map((t, i) => {
              const isBest = t.trial_number === bestTrialNumber
              return (
                <tr key={t.trial_number} style={{
                  background: isBest ? '#0f2a1a' : i % 2 === 0 ? '#0a1628' : 'transparent',
                  borderLeft: isBest ? '3px solid #22c55e' : '3px solid transparent',
                }}>
                  <td style={{ padding: '10px 14px', fontFamily: 'JetBrains Mono', fontSize: 13, color: isBest ? '#22c55e' : '#94a3b8' }}>
                    {isBest ? '★ ' : ''}{t.trial_number}
                  </td>
                  <td style={{ padding: '10px 14px' }}>
                    <span style={{
                      background: stateColor(t.state) + '22',
                      color: stateColor(t.state),
                      border: `1px solid ${stateColor(t.state)}44`,
                      borderRadius: 4, padding: '2px 8px',
                      fontSize: 10, fontFamily: 'JetBrains Mono', letterSpacing: 1,
                    }}>{t.state}</span>
                  </td>
                  <td style={{ padding: '10px 14px', fontFamily: 'JetBrains Mono', fontSize: 13, color: isBest ? '#22c55e' : '#e2e8f0', fontWeight: isBest ? 700 : 400 }}>
                    {fmtNum(t.value)}
                  </td>
                  {keys.map(k => (
                    <td key={k} style={{ padding: '10px 14px', fontFamily: 'JetBrains Mono', fontSize: 12, color: '#94a3b8', whiteSpace: 'nowrap' }}>
                      {t.params?.[k] != null ? String(t.params[k]) : '—'}
                    </td>
                  ))}
                  <td style={{ padding: '10px 14px', fontFamily: 'JetBrains Mono', fontSize: 12, color: '#475569' }}>
                    {t.duration_seconds ? `${t.duration_seconds.toFixed(0)}s` : '—'}
                  </td>
                </tr>
              )
            })}
          </tbody>
        </table>
      </div>
    </div>
  )
}
