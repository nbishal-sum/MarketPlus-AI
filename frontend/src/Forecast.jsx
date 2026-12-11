// The command-center chart: price history that draws itself, a beacon on the
// latest close, and a cone for the next session.
//
// The cone is NOT a price target. Its inner band is the stock's typical daily
// move (average absolute return over the last 60 sessions) and its outer edges
// are the "big move" line the volatility model uses. Both come from /api/stock.
import { AnimatePresence, motion } from 'framer-motion'
import { useMemo, useRef, useState } from 'react'
import { EASE, Rolling, Switcher } from './fx.jsx'
import { change, money, monthDay, shortDate } from './ui.jsx'

const RANGES = [['1M', '1M', 21], ['3M', '3M', 63], ['6M', '6M', 126], ['1Y', '1Y', 252]]
const N = 120 // every range is resampled to N points so the line can morph between ranges
const W = 800, H = 330
const PAD = { l: 8, r: 66, t: 26, b: 28 }
const CONE_W = 96 // width of the next-session zone, right of the latest close
const SENT_H = 54 // height of the sentiment strip when the overlay is on

function resample(values, n) {
  if (values.length === 1) return Array(n).fill(values[0])
  return Array.from({ length: n }, (_, k) => {
    const t = (k / (n - 1)) * (values.length - 1)
    const i = Math.floor(t), f = t - i
    return i + 1 < values.length ? values[i] * (1 - f) + values[i + 1] * f : values[i]
  })
}

// Where the live price sits inside today's session: 0 at the open, 1 at the close.
function sessionProgress(market) {
  if (!market?.open_today || !market?.close_today) return null
  const open = new Date(market.open_today).getTime(), close = new Date(market.close_today).getTime()
  return Math.max(0, Math.min(1, (Date.now() - open) / (close - open)))
}

export function ForecastChart({ ticker, points, sentiment, move, session, quote, market }) {
  const [range, setRange] = useState('3M')
  const [overlay, setOverlay] = useState(true)
  const [hover, setHover] = useState(null)
  const svg = useRef(null)

  const days = RANGES.find(([k]) => k === range)[2]
  const pts = points.slice(-days)
  const anchor = pts.at(-1)
  const typ = move.typical_move, big = move.big_threshold

  // A live marker only when the live price belongs to the session the cone is about.
  let live = null
  if (quote && market && quote.session === session) {
    const p = market.state === 'open' ? sessionProgress(market) : 1
    if (p != null) live = { price: quote.price, p }
  }

  const geo = useMemo(() => {
    const plotR = W - PAD.r
    const ax = plotR - CONE_W
    const bottom = H - PAD.b - (overlay ? SENT_H + 10 : 0)
    const values = pts.map((p) => p.price)
    const bounds = [...values, anchor.price * (1 + big * 1.15), anchor.price * (1 - big * 1.15)]
    if (live) bounds.push(live.price)
    const lo0 = Math.min(...bounds), hi0 = Math.max(...bounds)
    const padY = (hi0 - lo0) * 0.06
    const lo = lo0 - padY, hi = hi0 + padY
    const y = (v) => PAD.t + (1 - (v - lo) / (hi - lo || 1)) * (bottom - PAD.t)
    const xi = (i, n) => PAD.l + (i / (n - 1)) * (ax - PAD.l)
    const rs = resample(values, N)
    const line = rs.map((v, i) => `${i ? 'L' : 'M'}${xi(i, N).toFixed(1)},${y(v).toFixed(1)}`).join('')
    const area = `${line}L${ax.toFixed(1)},${bottom}L${PAD.l},${bottom}Z`
    const ay = y(anchor.price)
    const fan = (m) => `M${ax},${ay} Q${ax + CONE_W * 0.45},${ay} ${plotR},${y(anchor.price * (1 + m))} L${plotR},${y(anchor.price * (1 - m))} Q${ax + CONE_W * 0.45},${ay} ${ax},${ay} Z`
    const collapsed = `M${ax},${ay} Q${ax},${ay} ${ax},${ay} L${ax},${ay} Q${ax},${ay} ${ax},${ay} Z`
    return { ax, ay, plotR, bottom, lo, hi, y, xi, line, area, typFan: fan(typ), bigFan: fan(big), collapsed }
  }, [pts, anchor.price, typ, big, overlay, live])

  const first = pts[0]
  const h = hover != null && hover >= 0 ? pts[hover] : null
  const inCone = hover === -1
  const shown = h || anchor
  const sentByDate = sentiment || {}

  function onMove(e) {
    const box = svg.current.getBoundingClientRect()
    const px = ((e.clientX - box.left) / box.width) * W
    if (px > geo.ax + 4) return setHover(-1)
    const i = Math.round(((px - PAD.l) / (geo.ax - PAD.l)) * (pts.length - 1))
    setHover(Math.max(0, Math.min(pts.length - 1, i)))
  }

  const up = anchor.price >= first.price
  const hx = h ? geo.xi(hover, pts.length) : null
  const tipLeft = inCone ? (geo.ax + CONE_W / 2) / W : hx / W
  const lowT = anchor.price * (1 - typ), highT = anchor.price * (1 + typ)

  return (
    <div className="fchart">
      <div className="fchart-head">
        <div className="fchart-read">
          {/* The headline price sits above the chart; the readout only shows a price while scrubbing. */}
          {h && <Rolling text={money(h.price)} className="fchart-price mono" />}
          <span className={`mono ${shown.price >= first.price ? 'pos' : 'neg'}`}>{change(shown.price / first.price - 1)}</span>
          <span className="muted small">{h ? `since ${monthDay(first.date)} · ${shortDate(h.date)}` : `over ${range}`}</span>
        </div>
        <div className="fchart-tools">
          <button type="button" className={`toggle ${overlay ? 'on' : ''}`} aria-pressed={overlay} onClick={() => setOverlay((o) => !o)}>
            <span className="toggle-knob" />News mood
          </button>
          <Switcher id={`range-${ticker}`} label="Chart range" options={RANGES} value={range} onChange={(k) => { setRange(k); setHover(null) }} />
        </div>
      </div>

      <div className="fchart-stage">
        <svg ref={svg} viewBox={`0 0 ${W} ${H}`} className={`fsvg ${up ? 'up' : 'down'}`} role="img"
          aria-label={`${ticker} price over ${range}, with the typical range for ${shortDate(session)}`}
          onPointerMove={onMove} onPointerLeave={() => setHover(null)}>
          <defs>
            <linearGradient id="farea" x1="0" x2="0" y1="0" y2="1">
              <stop offset="0%" className="area-top" />
              <stop offset="100%" className="area-bottom" />
            </linearGradient>
            <linearGradient id="fcone" x1="0" x2="1" y1="0" y2="0">
              <stop offset="0%" stopColor="#10B981" stopOpacity=".55" />
              <stop offset="100%" stopColor="#10B981" stopOpacity=".12" />
            </linearGradient>
          </defs>

          {[geo.lo + (geo.hi - geo.lo) * 0.1, (geo.lo + geo.hi) / 2, geo.hi - (geo.hi - geo.lo) * 0.1].map((v, i) => (
            <g key={i}>
              <line x1={PAD.l} x2={geo.plotR} y1={geo.y(v)} y2={geo.y(v)} className="grid" />
              <text x={W - 4} y={geo.y(v) + 4} className="tick" textAnchor="end">${v.toFixed(0)}</text>
            </g>
          ))}

          {/* next-session zone */}
          <rect x={geo.ax} y={PAD.t - 18} width={CONE_W} height={geo.bottom - PAD.t + 18} className="zone" />
          <text x={geo.ax + CONE_W / 2} y={PAD.t - 6} className="tick zone-label" textAnchor="middle">{monthDay(session)}</text>

          <motion.path className="area" fill="url(#farea)" initial={{ opacity: 0 }} animate={{ d: geo.area, opacity: 1 }}
            transition={{ d: { duration: 0.7, ease: EASE }, opacity: { delay: 0.9, duration: 0.8 } }} />
          <motion.path className="line" initial={{ pathLength: 0 }} animate={{ pathLength: 1, d: geo.line }}
            transition={{ pathLength: { duration: 1.4, ease: EASE }, d: { duration: 0.7, ease: EASE } }} />

          {/* cone: big-move edges, then the typical band, expanding out of the latest close */}
          <motion.path className="cone-big" initial={{ d: geo.collapsed, opacity: 0 }} animate={{ d: geo.bigFan, opacity: 1 }}
            transition={{ delay: 1.3, duration: 1, ease: EASE }} />
          <motion.path className="cone-typ" fill="url(#fcone)" initial={{ d: geo.collapsed }} animate={{ d: geo.typFan }}
            transition={{ delay: 1.45, duration: 1, ease: EASE }} />

          {/* beacon on the latest close */}
          <g className="beacon" transform={`translate(${geo.ax},${geo.ay})`}>
            <circle r="5" className="beacon-ring r1" />
            <circle r="5" className="beacon-ring r2" />
            <circle r="4.5" className="beacon-core" />
          </g>

          {live && (
            <motion.g className="live-mark" initial={{ opacity: 0 }} animate={{ opacity: 1, x: geo.ax + live.p * CONE_W, y: geo.y(live.price) }}
              transition={{ type: 'spring', stiffness: 120, damping: 20 }}>
              <circle r="4" />
            </motion.g>
          )}

          {overlay && (
            <g className="sent">
              <line x1={PAD.l} x2={geo.ax} y1={H - PAD.b - SENT_H / 2} y2={H - PAD.b - SENT_H / 2} className="grid" />
              <text x={W - 4} y={H - PAD.b - SENT_H / 2 + 4} className="tick" textAnchor="end">news</text>
              {pts.map((p, i) => {
                const s = sentByDate[p.date]
                if (s == null || s.count === 0) return null
                const bw = Math.max(1.5, ((geo.ax - PAD.l) / pts.length) * 0.62)
                const hgt = Math.max(1, Math.abs(s.mean) * (SENT_H / 2 - 2))
                const mid = H - PAD.b - SENT_H / 2
                return (
                  <motion.rect key={`${range}-${p.date}`} x={geo.xi(i, pts.length) - bw / 2} width={bw}
                    y={s.mean >= 0 ? mid - hgt : mid} height={hgt} rx="1"
                    className={s.mean >= 0 ? 'bar-pos' : 'bar-neg'}
                    style={{ originY: s.mean >= 0 ? 1 : 0 }}
                    initial={{ scaleY: 0 }} animate={{ scaleY: 1 }} transition={{ delay: 0.3 + i * 0.004, duration: 0.5, ease: EASE }} />
                )
              })}
            </g>
          )}

          {h && (
            <g className="cross">
              <line x1={hx} x2={hx} y1={PAD.t - 8} y2={geo.bottom} />
              <circle cx={hx} cy={geo.y(h.price)} r="4.5" />
            </g>
          )}

          {[0, pts.length - 1].map((i) => (
            <text key={i} x={geo.xi(i, pts.length)} y={H - 8} className="tick" textAnchor={i === 0 ? 'start' : 'end'}>{monthDay(pts[i].date)}</text>
          ))}
        </svg>

        <AnimatePresence>
          {(h || inCone) && (
            <motion.div className="glass-tip" style={{ left: `${Math.min(0.82, Math.max(0.1, tipLeft)) * 100}%` }}
              initial={{ opacity: 0, y: 6 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0 }} transition={{ duration: 0.15 }}>
              {inCone ? (
                <>
                  <p className="tip-title">{shortDate(session)} · next trading day</p>
                  <p className="mono">Normal range {money(lowT)} – {money(highT)}</p>
                  <p className="mono amber">Big swing: beyond ±{(big * 100).toFixed(1)}%</p>
                  <p className="tip-note">Based on how much it has moved lately. Not a price prediction.</p>
                </>
              ) : (
                <>
                  <p className="tip-title">{shortDate(h.date)}</p>
                  <p className="mono tip-price">{money(h.price)}
                    {hover > 0 && <span className={h.price >= pts[hover - 1].price ? 'pos' : 'neg'}> {change(h.price / pts[hover - 1].price - 1)}</span>}
                  </p>
                  {sentByDate[h.date]?.count > 0 ? (
                    <p className="tip-note">News mood <span className={sentByDate[h.date].mean > 0.1 ? 'pos' : sentByDate[h.date].mean < -0.1 ? 'neg' : ''}>
                      {sentByDate[h.date].mean > 0.1 ? 'good' : sentByDate[h.date].mean < -0.1 ? 'bad' : 'neutral'}</span> · {sentByDate[h.date].count} headline{sentByDate[h.date].count === 1 ? '' : 's'}</p>
                  ) : <p className="tip-note">No headlines</p>}
                </>
              )}
            </motion.div>
          )}
        </AnimatePresence>
      </div>
      <p className="fchart-key small muted">
        <span className="key-swatch typ" /> Normal daily range ±{(typ * 100).toFixed(1)}%
        <span className="key-swatch big" /> Big swing beyond ±{(big * 100).toFixed(1)}%
        {overlay && <><span className="key-swatch tone" /> Daily news mood (green good, red bad)</>}
        {live && <><span className="key-swatch live" /> Live price</>}
      </p>
    </div>
  )
}
