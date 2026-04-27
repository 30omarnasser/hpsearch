import React from 'react'
import { fmtNum } from '../lib/utils'

export default function BestTrialCard({ best, direction }) {
  if (!best) return null
  const label = direction === 'MINIMIZE' ? '↓ minimize' : '↑ maximize'

  return (
    <div style={{
      background: 'linear-gradient(135deg, #0f172a 60%, #1e3a2f)',
      border: '1px solid #22c55e44',
      borderRadius: 16,
      padding: '28px 32px',
      display: 'flex',
      gap: 48,
      alignItems: 'flex-start',
      flexWrap: 'wrap',
    }}>
      {/* Left: headline */}
      <div style={{ minWidth: 200 }}>
        <div style={{ color: '#22c55e', fontSize: 11, letterSpacing: 3, textTransform: 'uppercase', fontFamily: 'JetBrains Mono', marginBottom: 4 }}>
          Best Trial #{best.number}
        </div>
        <div style={{ fontSize: 52, fontWeight: 700, color: '#22c55e', fontFamily: 'JetBrains Mono', lineHeight: 1 }}>
          {fmtNum(best.value, 5)}
        </div>
        <div style={{ color: '#64748b', fontSize: 12, marginTop: 6, fontFamily: 'JetBrains Mono' }}>
          {label}
        </div>
      </div>

      {/* Right: params grid */}
      <div style={{ flex: 1, display: 'grid', gridTemplateColumns: 'repeat(auto-fill, minmax(200px, 1fr))', gap: '10px 24px' }}>
        {Object.entries(best.params).map(([k, v]) => (
          <div key={k} style={{ borderLeft: '2px solid #22c55e33', paddingLeft: 12 }}>
            <div style={{ color: '#64748b', fontSize: 10, textTransform: 'uppercase', letterSpacing: 1, fontFamily: 'JetBrains Mono' }}>{k}</div>
            <div style={{ color: '#e2e8f0', fontSize: 14, fontFamily: 'JetBrains Mono', fontWeight: 600, marginTop: 2 }}>{String(v)}</div>
          </div>
        ))}
      </div>
    </div>
  )
}
