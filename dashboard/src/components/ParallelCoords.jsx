import React, { useEffect, useRef } from 'react'
import * as d3 from 'd3'
import { completedTrials, paramKeys } from '../lib/utils'

export default function ParallelCoords({ trials }) {
  const ref = useRef(null)
  const completed = completedTrials(trials)

  useEffect(() => {
    if (!ref.current || completed.length === 0) return
    const el = ref.current
    el.innerHTML = ''

    const margin = { top: 30, right: 40, bottom: 20, left: 40 }
    const width = el.clientWidth - margin.left - margin.right
    const height = 320 - margin.top - margin.bottom

    const svg = d3.select(el)
      .append('svg')
      .attr('width', width + margin.left + margin.right)
      .attr('height', height + margin.top + margin.bottom)
      .append('g')
      .attr('transform', `translate(${margin.left},${margin.top})`)

    // Build dimensions: numeric params + value
    const numericParams = paramKeys(trials).filter(k => {
      return completed.some(t => typeof t.params?.[k] === 'number')
    })
    const dimensions = [...numericParams, '__value__']

    // Build scales
    const yScales = {}
    for (const dim of dimensions) {
      const vals = completed.map(t => dim === '__value__' ? t.value : +t.params?.[dim]).filter(v => v != null && !isNaN(v))
      if (vals.length === 0) continue
      yScales[dim] = d3.scaleLinear()
        .domain([d3.min(vals), d3.max(vals)])
        .range([height, 0])
        .nice()
    }

    const activeDims = dimensions.filter(d => yScales[d])
    if (activeDims.length < 2) return

    const x = d3.scalePoint().range([0, width]).domain(activeDims).padding(0.2)

    // Color scale: green (low loss) → red (high loss)
    const valueExtent = d3.extent(completed, t => t.value)
    const colorScale = d3.scaleSequential()
      .domain([valueExtent[1], valueExtent[0]])  // reversed: low = green
      .interpolator(d3.interpolateRgb('#ef4444', '#22c55e'))

    // Draw lines
    const line = d3.line()
    const path = (t) => line(activeDims.map(d => {
      const v = d === '__value__' ? t.value : +t.params?.[d]
      return [x(d), yScales[d](v != null && !isNaN(v) ? v : yScales[d].domain()[0])]
    }))

    svg.append('g').selectAll('path')
      .data(completed)
      .join('path')
      .attr('d', path)
      .attr('fill', 'none')
      .attr('stroke', t => colorScale(t.value))
      .attr('stroke-width', 1.5)
      .attr('stroke-opacity', 0.5)

    // Axes
    for (const dim of activeDims) {
      const g = svg.append('g').attr('transform', `translate(${x(dim)},0)`)
      g.call(d3.axisLeft(yScales[dim]).ticks(5).tickFormat(d3.format('.3~g')))
      g.selectAll('text').style('fill', '#64748b').style('font-size', '10px').style('font-family', 'JetBrains Mono')
      g.selectAll('line,path').style('stroke', '#334155')
      g.append('text')
        .attr('y', -12)
        .attr('text-anchor', 'middle')
        .style('fill', '#94a3b8')
        .style('font-size', '11px')
        .style('font-family', 'JetBrains Mono')
        .text(dim === '__value__' ? 'metric' : dim)
    }

  }, [trials])

  if (completed.length === 0) {
    return (
      <div style={{ background: '#0f172a', border: '1px solid #1e293b', borderRadius: 12, padding: 24, color: '#475569', fontFamily: 'JetBrains Mono', fontSize: 13, textAlign: 'center' }}>
        No completed trials to display.
      </div>
    )
  }

  return (
    <div style={{ background: '#0f172a', border: '1px solid #1e293b', borderRadius: 12, padding: '24px 16px 12px' }}>
      <div style={{ color: '#94a3b8', fontSize: 12, letterSpacing: 2, textTransform: 'uppercase', fontFamily: 'JetBrains Mono', marginBottom: 16 }}>
        Parallel Coordinates — Hyperparameter Correlations
      </div>
      <div ref={ref} style={{ width: '100%' }} />
      <div style={{ display: 'flex', gap: 12, alignItems: 'center', marginTop: 8, fontSize: 11, color: '#64748b', fontFamily: 'JetBrains Mono' }}>
        <div style={{ width: 60, height: 3, background: 'linear-gradient(to right, #ef4444, #22c55e)', borderRadius: 2 }} />
        High loss → Low loss
      </div>
    </div>
  )
}
