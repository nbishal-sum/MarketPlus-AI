// Every live big-move call next to what happened. The point of this page is
// trust: nothing here was seen by the models when they were trained.
import { useMemo, useState } from 'react'
import { RateBars } from './Chart.jsx'
import { ErrorNote, MOVE, MoveChip, Skeleton, pct0, pctMove, shortDate, useJson } from './ui.jsx'

const TICKERS = ['AAPL', 'MSFT', 'GOOGL', 'AMZN', 'TSLA', 'NVDA', 'META', 'WMT', 'XOM', 'JPM']
const PAGE = 50 // five full days of ten stocks

function outcome(r) {
  if (r.level === 'normal') return null
  return (r.level === 'big') === r.was_big
}

export default function Track() {
  const { data, error } = useJson('/api/track')
  const [ticker, setTicker] = useState('all')
  // Start with every call; filters are opt-in, so no day looks incomplete.
  const [level, setLevel] = useState('all')
  const [limit, setLimit] = useState(PAGE)
  const rows = useMemo(
    () => (data?.rows || []).filter((r) => (ticker === 'all' || r.ticker === ticker) && (level === 'all' || r.level === level)),
    [data, ticker, level],
  )
  if (error) return <main><ErrorNote error={error} what="the track record" /></main>
  if (!data) return <main><div className="sk-title" /><Skeleton rows={5} /></main>
  const s = data.summary
  if (!s) return <main><div className="empty"><p className="empty-title">No live record yet</p><p className="muted">Run the refresh to start one.</p></div></main>
  const all = s['all live days']
  const checked = rows.filter((r) => outcome(r) != null)
  const inStock = data.rows.filter((r) => ticker === 'all' || r.ticker === ticker)
  const counts = { all: inStock.length, big: 0, calm: 0, normal: 0 }
  for (const r of inStock) counts[r.level] += 1
  const right = checked.filter((r) => outcome(r)).length

  return (
    <main>
      <section className="hero">
        <span className="eyebrow">Live track record · {shortDate(all.first)} to {shortDate(all.last)}</span>
        <h1 className="display">When we said “big move”, it happened {pct0(all.levels.big.big_rate)} of the time</h1>
        <p className="lede">
          Each morning every stock gets one label. Here is how often a big move followed each one.
        </p>
      </section>

      <section className="card track-summary">
        <h3 className="card-title">How the labels did</h3>
        <p className="small muted">A big move means the stock moved more than 1.5× its normal daily swing, up or down.</p>
        <RateBars items={[
          { label: 'After “Big move likely”', note: `${all.levels.big.n} calls`, value: all.levels.big.big_rate, tone: 'big' },
          { label: 'On an ordinary day', note: `all ${all.n} calls`, value: all.base_rate, tone: 'base' },
          { label: 'After “Calm day likely”', note: `${all.levels.calm.n} calls`, value: all.levels.calm.big_rate, tone: 'calm' },
        ]} />
      </section>

      <section className="card">
        <div className="card-head wrap">
          <h3 className="card-title">Every call</h3>
          <div className="filters">
            <select aria-label="Stock" value={ticker} onChange={(e) => { setTicker(e.target.value); setLimit(PAGE) }}>
              <option value="all">All stocks</option>
              {TICKERS.map((t) => <option key={t}>{t}</option>)}
            </select>
            <div className="seg-tabs" role="group" aria-label="Call type">
              {[['all', 'All calls'], ['big', 'Big move warnings'], ['calm', 'Calm day calls'], ['normal', 'Normal day']].map(([k, label]) => (
                <button key={k} aria-pressed={level === k} className={level === k ? 'on' : ''} onClick={() => { setLevel(k); setLimit(PAGE) }}>
                  {label} <span className="seg-count">{counts[k]}</span>
                </button>
              ))}
            </div>
          </div>
        </div>
        {checked.length > 0 && (
          <p className="record-line">“Big move” and “Calm day” calls were right <strong className="tabular">{right} of {checked.length}</strong> times ({pct0(right / checked.length)}).</p>
        )}
        {rows.length === 0 ? <p className="muted">No calls match.</p> : (
          <table className="calls">
            <thead><tr><th>Day</th><th>Stock</th><th>Our call</th><th className="r">Actual move</th><th className="r">Result</th></tr></thead>
            <tbody>
              {rows.slice(0, limit).map((r) => {
                const ok = outcome(r)
                return (
                  <tr key={r.date + r.ticker}>
                    <td className="tabular">{shortDate(r.date)}</td>
                    <td><a href={`#/stock/${r.ticker}`} className="strong">{r.ticker}</a></td>
                    <td><MoveChip level={r.level} short /></td>
                    <td className="r tabular">{pctMove(r.move)} <span className={`size-tag ${r.was_big ? 'on' : ''}`}>{r.was_big ? 'big' : 'normal'}</span></td>
                    <td className={`r ${ok == null ? 'muted' : ok ? 'good' : 'bad'}`}>{ok == null ? '—' : ok ? 'Right' : 'Wrong'}</td>
                  </tr>
                )
              })}
            </tbody>
          </table>
        )}
        {rows.length > limit && <button className="btn more" onClick={() => setLimit(limit + PAGE)}>Show {Math.min(PAGE, rows.length - limit)} more</button>}
        <p className="small muted">“Big” means the stock moved more than 1.5× its typical daily move.</p>
      </section>
    </main>
  )
}
