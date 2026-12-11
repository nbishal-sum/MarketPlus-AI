// Hand-made SVG charts, so the app needs no chart library.
import { useRef, useState } from 'react'
import { money, monthDay, change } from './ui.jsx'

// Tiny trend line for list rows. Colour follows the period's direction.
export function Sparkline({ values, width = 96, height = 32 }) {
  if (!values?.length) return null
  const lo = Math.min(...values), hi = Math.max(...values)
  const x = (i) => (i / (values.length - 1)) * width
  const y = (v) => 2 + (1 - (v - lo) / (hi - lo || 1)) * (height - 4)
  const d = values.map((v, i) => `${i ? 'L' : 'M'}${x(i).toFixed(1)},${y(v).toFixed(1)}`).join('')
  const up = values.at(-1) >= values[0]
  return (
    <svg className={`spark ${up ? 'up' : 'down'}`} width={width} height={height} viewBox={`0 0 ${width} ${height}`} aria-hidden="true">
      <path d={d} />
    </svg>
  )
}

const RANGES = [['1M', 21], ['3M', 63], ['6M', 126], ['1Y', 252]]

// Price chart with range tabs and a hover/touch crosshair.
export function PriceChart({ points }) {
  const [range, setRange] = useState('3M')
  const [hover, setHover] = useState(null)
  const svg = useRef(null)
  if (!points?.length) return null
  const days = RANGES.find(([k]) => k === range)[1]
  const pts = points.slice(-days)
  const W = 760, H = 240, pad = { l: 4, r: 52, t: 16, b: 24 }
  const ys = pts.map((p) => p.price)
  const lo = Math.min(...ys), hi = Math.max(...ys)
  const span = hi - lo || 1
  const x = (i) => pad.l + (i / (pts.length - 1)) * (W - pad.l - pad.r)
  const y = (v) => pad.t + (1 - (v - lo) / span) * (H - pad.t - pad.b)
  const up = ys.at(-1) >= ys[0]
  const line = pts.map((p, i) => `${i ? 'L' : 'M'}${x(i).toFixed(1)},${y(p.price).toFixed(1)}`).join('')
  const area = `${line}L${x(pts.length - 1)},${H - pad.b}L${x(0)},${H - pad.b}Z`
  const first = pts[0], h = hover == null ? null : pts[hover]
  const shown = h || pts.at(-1)

  function onMove(e) {
    const box = svg.current.getBoundingClientRect()
    const px = ((e.clientX - box.left) / box.width) * W
    const i = Math.round(((px - pad.l) / (W - pad.l - pad.r)) * (pts.length - 1))
    setHover(Math.max(0, Math.min(pts.length - 1, i)))
  }

  return (
    <div className="pchart">
      <div className="pchart-head">
        <div className="pchart-read">
          <span className="pchart-price tabular">{money(shown.price)}</span>
          <span className={`tabular ${shown.price >= first.price ? 'pos' : 'neg'}`}>{change(shown.price / first.price - 1)}</span>
          <span className="muted">{h ? monthDay(h.date) : `past ${range === '1Y' ? 'year' : range.replace('M', ' months').replace('1 months', '1 month')}`}</span>
        </div>
        <div className="seg-tabs" role="group" aria-label="Chart range">
          {RANGES.map(([k]) => (
            <button key={k} aria-pressed={range === k} className={range === k ? 'on' : ''} onClick={() => { setRange(k); setHover(null) }}>{k}</button>
          ))}
        </div>
      </div>
      <svg ref={svg} viewBox={`0 0 ${W} ${H}`} className={`chart price ${up ? 'up' : 'down'}`} role="img"
        aria-label={`Price over the past ${range}`} onPointerMove={onMove} onPointerLeave={() => setHover(null)}>
        <defs>
          <linearGradient id="pfill" x1="0" x2="0" y1="0" y2="1">
            <stop offset="0%" className="fill-top" />
            <stop offset="100%" className="fill-bottom" />
          </linearGradient>
        </defs>
        {[lo, lo + span / 2, hi].map((v, i) => (
          <g key={i}>
            <line x1={pad.l} x2={W - pad.r} y1={y(v)} y2={y(v)} className="grid" />
            <text x={W} y={y(v) + 4} className="tick" textAnchor="end">${v.toFixed(0)}</text>
          </g>
        ))}
        <line x1={pad.l} x2={W - pad.r} y1={y(first.price)} y2={y(first.price)} className="baseline" />
        <path d={area} fill="url(#pfill)" />
        <path d={line} className="line" />
        {h && (
          <g className="cross">
            <line x1={x(hover)} x2={x(hover)} y1={pad.t - 6} y2={H - pad.b} />
            <circle cx={x(hover)} cy={y(h.price)} r="4.5" />
          </g>
        )}
        {[0, pts.length - 1].map((i) => (
          <text key={i} x={x(i)} y={H - 6} className="tick" textAnchor={i === 0 ? 'start' : 'end'}>{monthDay(pts[i].date)}</text>
        ))}
      </svg>
    </div>
  )
}

// Horizontal bars comparing big-move rates; the "typical day" bar is the reference.
export function RateBars({ items }) {
  const max = Math.max(...items.map((d) => d.value), 0.01)
  return (
    <div className="ratebars">
      {items.map((d) => (
        <div key={d.label} className={`rb-row ${d.tone || ''}`}>
          <span className="rb-label">{d.label}<span className="muted small">{d.note}</span></span>
          <span className="rb-track"><span className="rb-fill" style={{ width: `${(d.value / max) * 100}%` }} /></span>
          <span className="rb-value tabular">{Math.round(d.value * 100)}%</span>
        </div>
      ))}
    </div>
  )
}

// Growth of $1 for several strategies over the test period.
const LINE_COLORS = ['var(--ink)', 'var(--c1)', 'var(--c2)', 'var(--c3)', 'var(--c4)', 'var(--c5)']

export function LineChart({ rows, keys }) {
  const W = 760, H = 240
  const pad = { left: 44, right: 12, top: 10, bottom: 22 }
  const data = rows.filter((r) => keys.some((k) => r[k] != null))
  if (!data.length) return null
  const values = data.flatMap((r) => keys.map((k) => r[k]).filter((v) => v != null))
  const lo = Math.min(...values, 1)
  const hi = Math.max(...values)
  const innerW = W - pad.left - pad.right
  const x = (i) => pad.left + (i / (data.length - 1)) * innerW
  const y = (v) => pad.top + (1 - (v - lo) / (hi - lo || 1)) * (H - pad.top - pad.bottom)
  const ticks = [0, Math.floor(data.length / 2), data.length - 1]
  return (
    <>
      <svg viewBox={`0 0 ${W} ${H}`} className="chart" role="img" aria-label="Growth of one dollar">
        {[lo, (lo + hi) / 2, hi].map((v, i) => (
          <g key={i}>
            <line x1={pad.left} x2={W - pad.right} y1={y(v)} y2={y(v)} className="grid" />
            <text x={pad.left - 6} y={y(v) + 4} className="tick" textAnchor="end">${v.toFixed(1)}</text>
          </g>
        ))}
        {keys.map((k, j) => {
          const d = data.map((r, i) => (r[k] == null ? null : `${x(i).toFixed(1)},${y(r[k]).toFixed(1)}`)).filter(Boolean)
          return <polyline key={k} points={d.join(' ')} fill="none" stroke={LINE_COLORS[j % LINE_COLORS.length]} strokeWidth={j === 0 ? 2.2 : 1.5} />
        })}
        {ticks.map((i, n) => <text key={i} x={x(i)} y={H - 6} className="tick" textAnchor={['start', 'middle', 'end'][n]}>{String(data[i].trading_day).slice(0, 10)}</text>)}
      </svg>
      <div className="legend">
        {keys.map((k, j) => (
          <span key={k}><i style={{ background: LINE_COLORS[j % LINE_COLORS.length] }} />{k.split(':')[1].replace('_2bp', '').replace('_', ' ')}</span>
        ))}
      </div>
    </>
  )
}
