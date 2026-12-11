// The home page as a command center for one active stock, plus the
// ten-stock matrix and the ticker tape. Every number on this page comes from
// the API (models, live prices, FinBERT scores); nothing is invented for show.
import { AnimatePresence, motion, useInView } from 'framer-motion'
import { useEffect, useMemo, useRef, useState } from 'react'
import { Bento, EASE, Rolling, rise, stagger, Switcher } from './fx.jsx'
import { ForecastChart } from './Forecast.jsx'
import { explainReason, featureLabel, MOOD } from './plain.js'
import { change, clock, longDate, MOVE, MoveIcon, money, pct0, pctMove, shortDate, stamp, useFlash, useQuote, useQuotes, withShown } from './ui.jsx'


// Fetch that keeps showing the previous answer while a new one loads, so
// switching stocks morphs the page instead of flashing skeletons.
function useData(url, { body, poll } = {}) {
  const [state, setState] = useState({ data: null, error: null })
  const key = body ? `${url}|${JSON.stringify(body)}` : url
  useEffect(() => {
    let live = true
    let timer = null
    async function load() {
      try {
        const r = await fetch(url, body ? { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify(body) } : undefined)
        const d = await r.json()
        if (!r.ok) throw new Error(d.detail || r.status)
        if (live) setState({ data: d, error: null })
      } catch (e) {
        if (live) setState((s) => ({ data: s.data, error: e.message }))
      }
      if (live && poll) timer = setTimeout(load, poll)
    }
    load()
    return () => { live = false; clearTimeout(timer) }
    // key already captures url and body
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key, poll])
  return state
}

// ---------------------------------------------------------------- page

export default function Command({ ticker, overview, version, onRefreshed }) {
  const rows = overview.stocks
  const active = rows.some((r) => r.ticker === ticker) ? ticker : 'NVDA'
  const row = rows.find((r) => r.ticker === active)
  const stock = useData(`/api/stock/${active}?days=260&v=${version}`)
  const series = useData(`/api/stocks/${active}/series?days=260&v=${version}`)
  const heads = useData(`/api/stocks/${active}/headlines?limit=8&v=${version}`, { poll: 120000 })
  const pred = useData(`/api/predict?v=${version}`, { body: { ticker: active, setup: 'preopen' } })
  const model = 'B' // customers see one forecast: the prices + news model
  const { data: quotes } = useQuotes()
  const quote = useQuote(active)

  const sentiment = useMemo(() => {
    const out = {}
    for (const r of series.data || []) out[String(r.trading_day).slice(0, 10)] = { mean: r.sent_mean ?? 0, count: r.headline_count ?? 0 }
    return out
  }, [series.data])

  const d = stock.data?.ticker === active ? stock.data : null
  const big = rows.filter((r) => r.move.level === 'big')
  const pick = (t) => { window.location.hash = `#/stock/${t}` }

  return (
    <motion.main variants={stagger} initial="hidden" animate="show">
      <motion.section className="cc-hero" variants={rise}>
        <div className="hero-top">
          <p className="eyebrow">Outlook for {longDate(rows[0]?.session)}{overview.status?.refreshed_at && <span className="updated"> · updated {stamp(overview.status.refreshed_at)}</span>}</p>
          <RefreshButton onRefreshed={onRefreshed} />
        </div>
        <h1 className="display">
          {big.length ? <>{big.length} {big.length === 1 ? 'stock' : 'stocks'} may <span className="amber">move big</span></> : 'A normal day expected'}
        </h1>
        <p className="lede">
          {big.length ? `Watch ${big.map((r) => r.ticker).join(', ')} for bigger-than-usual swings.` : 'No stock is expected to swing more than usual.'}
        </p>
      </motion.section>

      <div className="bento-grid">
        <Bento className="span-8 chart-card">
          <div className="active-row">
            <Switcher id="active-ticker" label="Active stock" size="chips" value={active} onChange={pick}
              options={rows.map((r) => [r.ticker, r.ticker, r.name])} />
          </div>
          <div className="active-head">
            <div>
              <h2 className="active-name">{row.name} <span className="mono muted">{active}</span></h2>
              <LiveLine quote={quote} fallback={row} />
            </div>
            <span className={`chip-move ${row.move.level}`}><MoveIcon level={row.move.level} /> {MOVE[row.move.level].label}</span>
          </div>
          {d?.prices?.length ? (
            <ForecastChart key={active} ticker={active} points={d.prices} sentiment={sentiment} move={d.move} session={d.session}
              quote={quote} market={quotes?.market} />
          ) : <div className="sk-chart" />}
        </Bento>

        <Bento className="span-4 conviction">
          <Conviction active={active} row={row} d={d} pred={pred.data} model={model} />
        </Bento>

        <Bento className="span-6">
          <Factors pred={pred.data} model={model} active={active} />
        </Bento>

        <Bento className="span-6">
          <Catalysts heads={heads.data} active={active} />
        </Bento>

        <Bento className="span-12 matrix-card">
          <Matrix rows={rows} active={active} onPick={(t) => { pick(t); window.scrollTo({ top: 0, behavior: 'smooth' }) }} />
        </Bento>
      </div>
    </motion.main>
  )
}

// Downloads the latest prices and news and re-runs the forecasts (the same job as
// `python -m marketplus.refresh`), then reloads the page data. About a minute.
function RefreshButton({ onRefreshed }) {
  const [state, setState] = useState('idle') // idle | running | done | failed
  const timer = useRef(null)
  useEffect(() => () => clearInterval(timer.current), [])
  async function start() {
    setState('running')
    const ok = await fetch('/api/refresh', { method: 'POST' }).then((r) => r.ok).catch(() => false)
    if (!ok) return setState('failed')
    clearInterval(timer.current)
    timer.current = setInterval(async () => {
      const job = await fetch('/api/refresh').then((r) => r.json()).catch(() => null)
      if (!job || job.running) return
      clearInterval(timer.current)
      if (job.error) return setState('failed')
      setState('done')
      onRefreshed()
    }, 2000)
  }
  const label = { idle: 'Get latest data', running: 'Updating… about a minute', done: 'Up to date', failed: 'Couldn’t update · try again' }[state]
  return (
    <button type="button" className={`refresh-btn ${state}`} onClick={start} disabled={state === 'running'}>
      <svg width="14" height="14" viewBox="0 0 14 14" aria-hidden="true" className={state === 'running' ? 'spin' : ''}>
        <path d="M12 7a5 5 0 1 1-1.5-3.6M12 1.5V4H9.5" />
      </svg>
      {label}
    </button>
  )
}

function LiveLine({ quote, fallback }) {
  const flash = useFlash(quote?.price)
  const price = quote?.shown ?? fallback.price
  const chg = quote?.change ?? fallback.change
  const open = quote?.market === 'open'
  const ext = !open && quote?.extended_change != null && Math.abs(quote.extended_change) >= 0.00005
  return (
    <div className="live-block">
      <p className="live-line">
        <span className={`mono big-num ${open ? flash : ""}`}><Rolling text={money(price)} /></span>
        <span className={`mono ${chg >= 0 ? 'pos' : 'neg'}`}>{change(chg)}</span>
        <span className="muted small">
          {quote ? (open ? <><span className="live-dot" />Live · {clock(quote.trade_time)} ET</> : `at close ${shortDate(quote.session)}`) : `close ${shortDate(fallback.price_date)}`}
        </span>
      </p>
      {ext && (
        <p className="ext-line small">
          <span className={`mono ${flash}`}>{money(quote.price)}</span>{' '}
          <span className={`mono ${quote.extended_change >= 0 ? 'pos' : 'neg'}`}>{change(quote.extended_change)}</span>{' '}
          <span className="muted">latest trade, outside market hours · {shortDate(quote.trade_time)}, {clock(quote.trade_time)} ET</span>
        </p>
      )}
    </div>
  )
}

// ---------------------------------------------------------------- conviction

function Gauge({ p }) {
  // 240-degree arc; the tick at the top is 50%, a coin flip.
  const R = 78, C = 100
  const start = 150, sweep = 240
  const pt = (deg) => [C + R * Math.cos((deg * Math.PI) / 180), C + R * Math.sin((deg * Math.PI) / 180)]
  const [sx, sy] = pt(start), [ex, ey] = pt(start + sweep)
  const arc = `M${sx},${sy} A${R},${R} 0 1 1 ${ex},${ey}`
  const [mx, my] = pt(start + sweep / 2)
  const [ix, iy] = [C + (R - 14) * Math.cos((270 * Math.PI) / 180), C + (R - 14) * Math.sin((270 * Math.PI) / 180)]
  const up = p >= 0.5
  return (
    <svg viewBox="0 -4 200 174" className="gauge" aria-hidden="true">
      <path d={arc} className="g-track" />
      {/* pathLength=1 normalises the arc; dash 1 + gap 1 shifted by (1 - p) shows exactly the first p of it */}
      <motion.path d={arc} pathLength={1} strokeDasharray="1 1" className={`g-fill ${up ? 'up' : 'down'}`}
        initial={{ strokeDashoffset: 1 }} animate={{ strokeDashoffset: 1 - p }} transition={{ type: 'spring', stiffness: 60, damping: 16 }} />
      <line x1={mx} y1={my - 8} x2={ix} y2={iy + 5} className="g-mid" />
      <text x={C} y={9} className="g-mid-label" textAnchor="middle">50%</text>
    </svg>
  )
}

function Conviction({ active, row, d, pred, model }) {
  const m = pred?.ticker === active ? pred.models?.[model] : null
  const p = m?.prob ?? row.prob
  const typ = row.move.typical_move
  const anchor = d?.prices?.at(-1)?.price ?? row.price
  return (
    <>
      <div className="card-top">
        <h3 className="card-title">Our forecast</h3>
        <span className="small muted">for {shortDate(row.session)}</span>
      </div>
      <div className="gauge-wrap">
        <Gauge p={p} />
        <div className="gauge-center">
          <Rolling text={`${(p * 100).toFixed(1)}%`} className={`mono gauge-num ${p >= 0.5 ? 'pos' : 'neg'}`} />
          <span className="small muted">chance {active} closes above its opening price</span>
          <span className="small down-line">{(100 - Number((p * 100).toFixed(1))).toFixed(1)}% chance it closes below</span>
        </div>
      </div>

      <dl className="stats">
        <div>
          <dt>Normal range for the day</dt>
          <dd className="mono">{money(anchor * (1 - typ))} – {money(anchor * (1 + typ))}</dd>
          <span className="small muted">±{(typ * 100).toFixed(1)}%, based on its last 3 months</span>
        </div>
        <div>
          <dt>Chance of a big swing</dt>
          <dd className={`mono ${row.move.level === 'big' ? 'amber' : ''}`}><Rolling text={pct0(row.move.prob)} /></dd>
          <span className="small muted">on a usual day: {pct0(row.move.base_rate)}</span>
        </div>
      </dl>
    </>
  )
}

// ---------------------------------------------------------------- factors

const DAYS = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday']

function showValue(feature, v) {
  if (feature === 'day_of_week') return DAYS[v] ?? v
  if (/count|n_|headlines/.test(feature) && !/surprise/.test(feature)) return Number.isInteger(v) ? String(v) : v.toFixed(1)
  if (/^volume_rel/.test(feature)) return `${v.toFixed(2)}× average`
  if (/rsi/.test(feature)) return v.toFixed(0)
  if (/^(ret|spy_ret|dist|vol|mkt_ret|typical)/.test(feature)) return `${v >= 0 ? '+' : ''}${(v * 100).toFixed(1)}%`
  return v >= 0 ? `+${v.toFixed(2)}` : v.toFixed(2)
}

function Factors({ pred, model, active }) {
  const ref = useRef(null)
  const seen = useInView(ref, { once: true, margin: '-60px' })
  const [tip, setTip] = useState(null)
  const m = pred?.ticker === active ? pred.models?.[model] : null
  const items = m?.explain ?? []
  // SHAP values are in log-odds; p(1-p) turns them into approximate percentage points.
  const scale = m ? m.prob * (1 - m.prob) * 100 : 0
  const max = Math.max(...items.map((e) => Math.abs(e.effect)), 1e-9)
  return (
    <div ref={ref}>
      <div className="card-top">
        <h3 className="card-title">What’s behind the guess</h3>
      </div>
      {!m && <div className="sk-lines" />}
      <ul className="factors">
        {items.map((e, i) => {
          const pts = e.effect * scale
          return (
            <li key={`${model}-${e.feature}`} onPointerEnter={() => setTip(i)} onPointerLeave={() => setTip(null)} onFocus={() => setTip(i)} onBlur={() => setTip(null)} tabIndex={0}>
              <span className="f-label">{featureLabel(e.feature, e.description)}</span>
              <span className="f-track">
                <motion.span className={`f-fill ${e.effect >= 0 ? 'up' : 'down'}`} style={{ width: `${(Math.abs(e.effect) / max) * 100}%`, originX: 0 }}
                  initial={{ scaleX: 0 }} animate={{ scaleX: seen ? 1 : 0 }} transition={{ delay: 0.1 + i * 0.08, duration: 0.9, ease: EASE }} />
              </span>
              <span className={`f-val mono ${e.effect >= 0 ? 'pos' : 'neg'}`}>{pts >= 0 ? '+' : '−'}{Math.abs(pts).toFixed(1)}</span>
              <AnimatePresence>
                {tip === i && (
                  <motion.span className="f-tip" role="tooltip" initial={{ opacity: 0, y: -4 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0 }} transition={{ duration: 0.15 }}>
                    <strong>{featureLabel(e.feature, e.description)}</strong>: <span className="mono">{showValue(e.feature, e.value)}</span>.
                    This {e.effect >= 0 ? 'raised' : 'lowered'} the chance of ending the day higher by about <span className="mono">{Math.abs(pts).toFixed(1)}</span>%.
                  </motion.span>
                )}
              </AnimatePresence>
            </li>
          )
        })}
      </ul>
      <p className="small muted">The six things that mattered most. +1.5 means it nudged the chance of ending higher up by about 1.5% (say, from 50% to 51.5%).</p>
    </div>
  )
}

// ---------------------------------------------------------------- news

function Catalysts({ heads, active }) {
  const list = (heads || []).slice(0, 7)
  return (
    <>
      <div className="card-top">
        <h3 className="card-title">Latest news and its mood</h3>
        <span className="small muted">{active}</span>
      </div>
      {heads && !list.length && <p className="muted">No recent headlines.</p>}
      <ul className="catalysts">
        <AnimatePresence initial={true} mode="popLayout">
          {list.map((h, i) => (
            <motion.li key={`${active}-${h.id}`} layout className={h.label}
              initial={{ opacity: 0, x: 14 }} animate={{ opacity: 1, x: 0 }} exit={{ opacity: 0 }}
              transition={{ delay: i * 0.05, duration: 0.5, ease: EASE }}>
              <span className={`score ${h.label}`} title={`Mood score ${h.score >= 0 ? '+' : '−'}${Math.abs(h.score).toFixed(2)} on a scale from −1 to +1`}>{MOOD[h.label]}</span>
              <span className="c-text">{h.headline}</span>
              <span className="c-time small muted">{stamp(h.available_at)}</span>
            </motion.li>
          ))}
        </AnimatePresence>
      </ul>
    </>
  )
}

// ---------------------------------------------------------------- matrix

function Spark({ values, play }) {
  if (!values?.length) return null
  const w = 96, h = 30
  const lo = Math.min(...values), hi = Math.max(...values)
  const d = values.map((v, i) => `${i ? 'L' : 'M'}${((i / (values.length - 1)) * w).toFixed(1)},${(2 + (1 - (v - lo) / (hi - lo || 1)) * (h - 4)).toFixed(1)}`).join('')
  const up = values.at(-1) >= values[0]
  return (
    <svg className={`spark ${up ? 'up' : 'down'}`} width={w} height={h} viewBox={`0 0 ${w} ${h}`} aria-hidden="true">
      <motion.path key={play ? 'play' : 'rest'} d={d} initial={{ pathLength: play ? 0 : 1 }} animate={{ pathLength: 1 }} transition={{ duration: 0.8, ease: EASE }} />
    </svg>
  )
}

function Matrix({ rows, active, onPick }) {
  const [hover, setHover] = useState(null)
  const [open, setOpen] = useState(null)
  const sorted = [...rows].sort((a, b) => b.move.prob - a.move.prob)
  const example = rows.find((r) => r.ticker === 'NVDA') || rows[0] // worked example in the legend, from live data
  return (
    <>
      <div className="card-top">
        <h3 className="card-title">All ten stocks</h3>
        <span className="small muted">Most likely to swing big at the top · click a row for details</span>
      </div>
      <div className="legend-box">
        <p className="legend-lead">
          <strong>Normal swing</strong> is how much a stock usually moves in a day, up or down (last 3 months).
          A <strong>big move</strong> is a day when the <strong>Day change</strong> is more than <strong>1.5×</strong> the normal swing
          (more than ±{(example.move.big_threshold * 100).toFixed(1)}% for {example.name}). On an average day, <strong>1 stock in 3</strong> makes a big move.
        </p>
        <p className="legend-lead legend-gap"><strong>Big-move chance</strong> says how likely a big move is on the next trading day (close to close):</p>
        <ul className="legend-levels">
          <li className="big"><MoveIcon level="big" size={16} /><span><strong>Big move likely</strong>Clearly more likely than usual.</span></li>
          <li className="normal"><MoveIcon level="normal" size={16} /><span><strong>Normal day</strong>Around the usual chance.</span></li>
          <li className="calm"><MoveIcon level="calm" size={16} /><span><strong>Calm day likely</strong>Less likely than usual.</span></li>
        </ul>
        <p className="legend-foot">
          <strong>Up / down chance</strong> is open to close: will the stock finish above or below where it opened?
        </p>
      </div>
      <div className="mx" onPointerLeave={() => setHover(null)}>
        <div className="mx-row mx-head" aria-hidden="true">
          <span>Stock</span><span className="hide-sm">Last 30 days</span><span className="r">Price</span><span className="r">Day change</span>
          <span className="r hide-sm">Normal swing</span><span className="hide-sm">Big-move chance</span><span className="r">Up / down chance</span>
        </div>
        {sorted.map((r) => (
          <MatrixRow key={r.ticker} r={r} hovered={hover === r.ticker} activeRow={active === r.ticker} open={open === r.ticker}
            onHover={() => setHover(r.ticker)} onToggle={() => setOpen(open === r.ticker ? null : r.ticker)} onPick={onPick} />
        ))}
      </div>
    </>
  )
}

function MatrixRow({ r, hovered, activeRow, open, onHover, onToggle, onPick }) {
  const q = useQuote(r.ticker)
  const flash = useFlash(q?.shown)
  const price = q?.shown ?? r.price
  const chg = q?.change ?? r.change
  return (
    <div className={`mx-wrap ${activeRow ? 'is-active' : ''}`}>
      <button type="button" className="mx-row" aria-expanded={open} onPointerEnter={onHover} onClick={onToggle}>
        {hovered && <motion.span layoutId="mx-hl" className="mx-hl" transition={{ type: 'spring', stiffness: 500, damping: 40 }} />}
        <span className="co"><span className="tk mono">{r.ticker}</span><span className="co-name">{r.name}</span></span>
        <span className="hide-sm"><Spark values={r.spark} play={hovered} /></span>
        <span className={`r mono ${flash}`}>{money(price)}</span>
        <span className={`r mono ${chg >= 0 ? 'pos' : 'neg'}`}>{q?.market === 'open' && <span className="live-dot" />}{change(chg)}</span>
        <span className="r mono hide-sm">{pctMove(r.move.typical_move)}</span>
        <span className={`move-cell hide-sm ${r.move.level}`}>
          <span className="move-pct mono"><MoveIcon level={r.move.level} size={13} />{pct0(r.move.prob)}</span>
          <span className="move-word">{MOVE[r.move.level].label}</span>
        </span>
        <span className="r higher-cell">
          <span className="mono up-side">{pct0(r.prob)} up</span>
          <span className="mono down-side">{100 - Math.round(r.prob * 100)}% down</span>
        </span>
      </button>
      <AnimatePresence initial={false}>
        {open && (
          <motion.div className="drawer" initial={{ height: 0, opacity: 0 }} animate={{ height: 'auto', opacity: 1 }} exit={{ height: 0, opacity: 0 }}
            transition={{ duration: 0.45, ease: EASE }}>
            <div className="drawer-inner">
              <div>
                <p className="eyebrow">How much it may move</p>
                <p><span className={`chip-move ${r.move.level}`}><MoveIcon level={r.move.level} /> {MOVE[r.move.level].label}</span></p>
                <p className="small muted">For {r.name}, a big move means a Day change of more than ±{(r.move.big_threshold * 100).toFixed(1)}% (close to close).</p>
              </div>
              <div>
                <p className="eyebrow">Why {pct0(r.prob)} up · {100 - Math.round(r.prob * 100)}% down</p>
                <ul className="reasons why-list">
                  {r.reasons.map((x, i) => {
                    const e = explainReason(x.text, x.direction)
                    return (
                      <li key={i}>
                        <span className="why-text">
                          <span>{e.fact}</span>
                          {e.why && <span className="small muted">{e.why}</span>}
                        </span>
                        <span className={`push-tag ${x.direction}`}>{x.direction === 'up' ? '▲ more likely up' : '▼ less likely up'}</span>
                      </li>
                    )
                  })}
                </ul>
              </div>
              <div>
                <p className="eyebrow">News behind this forecast</p>
                <p className="small">{r.news.count} headline{r.news.count === 1 ? '' : 's'}: {r.news.positive} good, {r.news.negative} bad, {r.news.neutral} neutral</p>
                <button type="button" className="btn glow" onClick={() => onPick(r.ticker)}>Show this stock above ↑</button>
              </div>
            </div>
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  )
}

// ---------------------------------------------------------------- ticker tape

export function TickerTape({ rows }) {
  const { data } = useQuotes()
  if (!rows?.length) return null
  const state = data?.market?.state
  const spy = withShown(data?.quotes?.SPY, state)
  const items = [
    ...(spy ? [{ ticker: 'SPY', price: spy.shown, change: spy.change, tag: 'Whole market', level: null }] : []),
    ...rows.map((r) => {
      const q = withShown(data?.quotes?.[r.ticker], state)
      return { ticker: r.ticker, price: q?.shown ?? r.price, change: q?.change ?? r.change, level: r.move.level }
    }),
  ]
  const one = (copy) => items.map((it) => (
    <a key={`${copy}-${it.ticker}`} className="tape-item" href={it.level ? `#/stock/${it.ticker}` : undefined} aria-hidden={copy === 1 || undefined} tabIndex={copy === 1 ? -1 : undefined}>
      <span className="mono tape-tk">{it.ticker}</span>
      <span className="mono">{money(it.price)}</span>
      {it.change != null && <span className={`mono ${it.change >= 0 ? 'pos' : 'neg'}`}>{change(it.change)}</span>}
      {it.level === 'big' && <span className="tape-tag big">May swing big</span>}
      {it.level === 'calm' && <span className="tape-tag calm">Quiet day</span>}
      {!it.level && <span className="tape-tag">{it.tag}</span>}
    </a>
  ))
  return (
    <div className="tape" aria-label="Live prices and model signals">
      <div className="tape-track">
        {one(0)}{one(1)}
      </div>
    </div>
  )
}
