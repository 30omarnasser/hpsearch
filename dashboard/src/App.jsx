import React, { useState } from 'react'
import { useResults } from './hooks/useResults'
import BestTrialCard from './components/BestTrialCard'
import MetricChart from './components/MetricChart'
import TrialTable from './components/TrialTable'
import ParallelCoords from './components/ParallelCoords'

const DEMO_DATA = {
  study_name: "demo_lora_search",
  direction: "MINIMIZE",
  n_trials: 15,
  best_trial: {
    number: 7,
    value: 1.2341,
    params: {
      learning_rate: 0.0002341,
      lora_r: 32,
      lora_alpha: 64,
      lora_dropout: 0.05,
      gradient_accumulation_steps: 4,
      quantize: true,
      bnb_4bit_quant_type: "nf4",
    }
  },
  trials: Array.from({ length: 15 }, (_, i) => ({
    trial_number: i,
    state: i === 3 ? 'PRUNED' : i === 9 ? 'FAIL' : 'COMPLETE',
    value: i === 3 || i === 9 ? null : 1.8 - (i * 0.04) + (Math.random() - 0.5) * 0.3,
    duration_seconds: 120 + Math.random() * 60,
    params: {
      learning_rate: Math.exp(Math.log(1e-5) + Math.random() * Math.log(50)),
      lora_r: [8, 16, 32, 64][Math.floor(Math.random() * 4)],
      lora_alpha: [16, 32, 64][Math.floor(Math.random() * 3)],
      lora_dropout: +(Math.random() * 0.2).toFixed(2),
      gradient_accumulation_steps: [1, 2, 4, 8][Math.floor(Math.random() * 4)],
    }
  })).map(t => ({ ...t, value: t.value != null ? +t.value.toFixed(4) : null }))
}
// Patch best trial
DEMO_DATA.trials[7].value = 1.2341

const styles = {
  body: {
    background: '#060e1f',
    minHeight: '100vh',
    fontFamily: "'DM Sans', sans-serif",
    color: '#e2e8f0',
    padding: 0,
    margin: 0,
  },
  header: {
    borderBottom: '1px solid #1e293b',
    padding: '20px 40px',
    display: 'flex',
    alignItems: 'center',
    gap: 20,
    background: '#080f1f',
  },
  logo: {
    fontFamily: 'JetBrains Mono',
    fontWeight: 700,
    fontSize: 22,
    color: '#38bdf8',
    letterSpacing: -0.5,
  },
  badge: {
    background: '#0c2d47',
    color: '#38bdf8',
    border: '1px solid #1e4a6e',
    borderRadius: 6,
    padding: '3px 10px',
    fontSize: 11,
    fontFamily: 'JetBrains Mono',
    letterSpacing: 1,
  },
  main: {
    maxWidth: 1280,
    margin: '0 auto',
    padding: '36px 40px',
    display: 'flex',
    flexDirection: 'column',
    gap: 28,
  },
  statRow: {
    display: 'flex',
    gap: 16,
    flexWrap: 'wrap',
  },
  stat: {
    background: '#0f172a',
    border: '1px solid #1e293b',
    borderRadius: 10,
    padding: '16px 24px',
    flex: '1 1 140px',
  },
  statLabel: {
    color: '#475569',
    fontSize: 10,
    textTransform: 'uppercase',
    letterSpacing: 2,
    fontFamily: 'JetBrains Mono',
    marginBottom: 6,
  },
  statValue: {
    color: '#e2e8f0',
    fontSize: 26,
    fontWeight: 600,
    fontFamily: 'JetBrains Mono',
  },
  grid2: {
    display: 'grid',
    gridTemplateColumns: '1fr 1fr',
    gap: 20,
  },
  sectionTitle: {
    color: '#475569',
    fontSize: 10,
    letterSpacing: 3,
    textTransform: 'uppercase',
    fontFamily: 'JetBrains Mono',
    marginBottom: 10,
  },
  demoNote: {
    background: '#1a1200',
    border: '1px solid #f59e0b33',
    color: '#f59e0b',
    borderRadius: 8,
    padding: '10px 16px',
    fontSize: 12,
    fontFamily: 'JetBrains Mono',
  }
}

function StatCard({ label, value, color }) {
  return (
    <div style={styles.stat}>
      <div style={styles.statLabel}>{label}</div>
      <div style={{ ...styles.statValue, color: color || '#e2e8f0' }}>{value}</div>
    </div>
  )
}

export default function App() {
  const { data: realData, loading, error } = useResults()
  const [useDemo, setUseDemo] = useState(false)
  const data = (realData && !useDemo) ? realData : DEMO_DATA
  const isDemo = !realData || useDemo

  const completed = data.trials.filter(t => t.state === 'COMPLETE')
  const pruned    = data.trials.filter(t => t.state === 'PRUNED')
  const failed    = data.trials.filter(t => t.state === 'FAIL')
  const successRate = data.n_trials > 0 ? ((completed.length / data.n_trials) * 100).toFixed(0) : 0

  return (
    <div style={styles.body}>
      {/* Header */}
      <div style={styles.header}>
        <div style={styles.logo}>⬡ HPSearch</div>
        <div style={styles.badge}>{data.study_name}</div>
        <div style={styles.badge}>{data.direction}</div>
        <div style={{ flex: 1 }} />
        {realData && (
          <button
            onClick={() => setUseDemo(d => !d)}
            style={{
              background: 'transparent', border: '1px solid #334155',
              color: '#64748b', padding: '5px 14px', borderRadius: 6,
              fontFamily: 'JetBrains Mono', fontSize: 11, cursor: 'pointer',
            }}
          >
            {useDemo ? 'Show Real Data' : 'Show Demo'}
          </button>
        )}
      </div>

      <div style={styles.main}>
        {isDemo && (
          <div style={styles.demoNote}>
            ⚡ Demo mode — run the search and place <code>results.json</code> in <code>dashboard/public/</code> to see real data.
          </div>
        )}

        {/* Stat row */}
        <div style={styles.statRow}>
          <StatCard label="Total Trials" value={data.n_trials} />
          <StatCard label="Completed" value={completed.length} color="#22c55e" />
          <StatCard label="Pruned" value={pruned.length} color="#f59e0b" />
          <StatCard label="Failed" value={failed.length} color="#ef4444" />
          <StatCard label="Success Rate" value={`${successRate}%`} />
          <StatCard label="Best Value" value={data.best_trial?.value?.toFixed(4)} color="#22c55e" />
        </div>

        {/* Best trial */}
        <div>
          <div style={styles.sectionTitle}>Best Configuration</div>
          <BestTrialCard best={data.best_trial} direction={data.direction} />
        </div>

        {/* Charts row */}
        <div style={styles.grid2}>
          <div>
            <div style={styles.sectionTitle}>Metric Over Trials</div>
            <MetricChart trials={data.trials} bestTrialNumber={data.best_trial?.number} />
          </div>
          <div>
            <div style={styles.sectionTitle}>Hyperparameter Correlations</div>
            <ParallelCoords trials={data.trials} />
          </div>
        </div>

        {/* Trial table */}
        <div>
          <div style={styles.sectionTitle}>Trial Log</div>
          <TrialTable trials={data.trials} bestTrialNumber={data.best_trial?.number} />
        </div>

        <div style={{ color: '#1e293b', fontSize: 11, fontFamily: 'JetBrains Mono', textAlign: 'center', paddingBottom: 8 }}>
          HPSearch · {new Date().getFullYear()}
        </div>
      </div>
    </div>
  )
}
