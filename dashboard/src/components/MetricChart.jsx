import React from 'react'
import {
  LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip,
  ReferenceLine, ResponsiveContainer, Scatter, ScatterChart
} from 'recharts'
import { completedTrials, fmtNum } from '../lib/utils'

const COLORS = {
  COMPLETE: '#38bdf8',
  PRUNED:   '#f59e0b',
  FAIL:     '#ef4444',
}

export default function MetricChart({ trials, bestTrialNumber }) {
  const data = trials.map(t => ({
    trial: t.trial_number,
    value: t.value,
    state: t.state,
    isBest: t.trial_number === bestTrialNumber,
  }))

  // Running best line
  let runningBest = null
  const withBest = data.map(d => {
    if (d.value != null) {
      runningBest = runningBest == null ? d.value : Math.min(runningBest, d.value)
    }
    return { ...d, runningBest }
  })

  const CustomDot = (props) => {
    const { cx, cy, payload } = props
    if (payload.value == null) return null
    const color = payload.isBest ? '#22c55e' : COLORS[payload.state] || '#6b7280'
    const r = payload.isBest ? 7 : 4
    return <circle cx={cx} cy={cy} r={r} fill={color} stroke={payload.isBest ? '#fff' : 'transparent'} strokeWidth={2} />
  }

  return (
    <div style={{ background: '#0f172a', border: '1px solid #1e293b', borderRadius: 12, padding: '24px 16px 8px' }}>
      <div style={{ color: '#94a3b8', fontSize: 12, letterSpacing: 2, textTransform: 'uppercase', fontFamily: 'JetBrains Mono', marginBottom: 16, paddingLeft: 8 }}>
        Metric per Trial
      </div>
      <ResponsiveContainer width="100%" height={260}>
        <LineChart data={withBest} margin={{ top: 4, right: 24, bottom: 4, left: 0 }}>
          <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
          <XAxis dataKey="trial" stroke="#334155" tick={{ fill: '#64748b', fontSize: 11, fontFamily: 'JetBrains Mono' }} label={{ value: 'Trial #', position: 'insideBottomRight', offset: -4, fill: '#475569', fontSize: 11 }} />
          <YAxis stroke="#334155" tick={{ fill: '#64748b', fontSize: 11, fontFamily: 'JetBrains Mono' }} width={64} tickFormatter={v => fmtNum(v, 3)} />
          <Tooltip
            contentStyle={{ background: '#1e293b', border: '1px solid #334155', borderRadius: 8, fontFamily: 'JetBrains Mono', fontSize: 12 }}
            labelStyle={{ color: '#94a3b8' }}
            formatter={(v, name) => [fmtNum(v, 5), name === 'value' ? 'metric' : 'running best']}
          />
          <Line type="monotone" dataKey="value" stroke="#38bdf8" strokeWidth={0} dot={<CustomDot />} connectNulls={false} />
          <Line type="monotone" dataKey="runningBest" stroke="#22c55e" strokeWidth={1.5} strokeDasharray="4 2" dot={false} connectNulls />
        </LineChart>
      </ResponsiveContainer>

      {/* Legend */}
      <div style={{ display: 'flex', gap: 20, paddingLeft: 8, marginTop: 8, flexWrap: 'wrap' }}>
        {[['#38bdf8', 'COMPLETE'], ['#f59e0b', 'PRUNED'], ['#ef4444', 'FAIL'], ['#22c55e', 'Best']].map(([c, l]) => (
          <div key={l} style={{ display: 'flex', alignItems: 'center', gap: 6, fontSize: 11, color: '#64748b', fontFamily: 'JetBrains Mono' }}>
            <div style={{ width: 8, height: 8, borderRadius: '50%', background: c }} />
            {l}
          </div>
        ))}
      </div>
    </div>
  )
}
