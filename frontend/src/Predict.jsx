import { useEffect, useRef, useState } from 'react'

const TICKERS = ['AAPL', 'MSFT', 'GOOGL', 'AMZN', 'TSLA', 'NVDA', 'META', 'WMT', 'XOM', 'JPM']
const MODEL_NAMES = { A: 'A · price only', B: 'B · + stock news', C: 'C · + market & macro news' }
const EXAMPLES = [
  'beats earnings estimates and raises full-year guidance',
  'faces federal investigation over accounting irregularities',
  'Fed signals further rate cuts as inflation cools',
]

const pct = (p) => `${(p * 100).toFixed(1)}%`
const signed = (v, d = 1) => `${v >= 0 ? '+' : ''}${v.toFixed(d)}`

async function post(url, body) {
  const r = await fetch(url, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) })
  const data = await r.json().catch(() => ({}))
  if (!r.ok) throw new Error(data.detail || `HTTP ${r.status}`)
  return data
}

export default function Predict({ onRefreshed }) {
  const [ticker, setTicker] = useState('NVDA')
  const [setup, setSetup] = useState('preopen')
  const [headline, setHeadline] = useState('')
  const [result, setResult] = useState(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState(null)
  const [job, setJob] = useState(null)
  const poll = useRef(null)

  useEffect(() => {
    fetch('/api/refresh').then((r) => r.json()).then((j) => { setJob(j); if (j.running) startPolling() })
    return () => clearInterval(poll.current)
  }, [])

  function startPolling() {
    clearInterval(poll.current)
    poll.current = setInterval(async () => {
      const j = await fetch('/api/refresh').then((r) => r.json())
      setJob(j)
      if (!j.running) {
        clearInterval(poll.current)
        if (!j.error) onRefreshed?.()
      }
    }, 2000)
  }

  async function refresh() {
    setError(null)
    try { setJob(await post('/api/refresh', {})); startPolling() } catch (e) { setError(e.message) }
  }

  async function run(withHeadline) {
    setBusy(true); setError(null)
    try {
      const text = withHeadline ? headline.trim() : null
      setResult(await post('/api/predict', { ticker, setup, headline: text || null }))
    } catch (e) { setError(e.message) } finally { setBusy(false) }
  }

  const running = job?.running
  return (
    <div className="stack">
      <section className="card">
        <h2>Make a prediction</h2>
        <div className="form-row">
          <label>Stock
            <select value={ticker} onChange={(e) => { setTicker(e.target.value); setResult(null) }}>
              {TICKERS.map((t) => <option key={t}>{t}</option>)}
            </select>
          </label>
          <label>Question
            <select value={setup} onChange={(e) => { setSetup(e.target.value); setResult(null) }}>
              <option value="preopen">Pre-open: will it close above its open today? (practical)</option>
              <option value="close">Close: will tomorrow's close beat today's? (research)</option>
            </select>
          </label>
        </div>
        <div className="form-row">
          <button className="primary" disabled={busy || running} onClick={() => run(false)}>{busy ? 'Predicting…' : 'Predict'}</button>
          <button disabled={running} onClick={refresh}>{running ? 'Getting latest data…' : 'Get latest data'}</button>
          <span className="muted small">
            {running && 'Downloading prices and news, scoring new headlines with FinBERT (about a minute)…'}
            {!running && job?.finished_at && !job.error && `Data refreshed ${job.finished_at.slice(0, 16).replace('T', ' ')} ET.`}
            {!running && job?.error && <span className="bad">Refresh failed: {job.error}</span>}
          </span>
        </div>
        {error && <p className="bad">{error}</p>}
      </section>

      {result && <PredictionResult r={result} />}

      <section className="card">
        <h2>What if this headline came out?</h2>
        <p className="muted small">
          Type a headline. FinBERT scores it, it is placed inside the news window just before the cutoff, every feature is rebuilt, and the models predict again.
        </p>
        <textarea rows={2} value={headline} maxLength={300} placeholder={`${ticker} ${EXAMPLES[0]}`} onChange={(e) => setHeadline(e.target.value)} />
        <div className="form-row">
          <button className="primary" disabled={busy || running || !headline.trim()} onClick={() => run(true)}>Predict with this headline</button>
          {EXAMPLES.map((ex) => (
            <button key={ex} className="chip" onClick={() => setHeadline(ex.startsWith('Fed') ? ex : `${ticker} ${ex}`)}>{ex.startsWith('Fed') ? ex : `${ticker} ${ex}`}</button>
          ))}
        </div>
        {result?.what_if && <WhatIf r={result} />}
      </section>
    </div>
  )
}

function PredictionResult({ r }) {
  return (
    <section className="card">
      <h2>{r.question}</h2>
      <p className="muted small">News up to {r.news_window_end} ET · data refreshed {r.refreshed_at.slice(0, 16).replace('T', ' ')} ET</p>
      <div className="probs">
        {Object.entries(r.models).map(([m, v]) => (
          <div key={m} className="prob">
            <div className="muted small">{MODEL_NAMES[m]}</div>
            <div className="prob-value">{pct(v.prob)}</div>
            <div className="meter"><div style={{ width: pct(v.prob) }} /><span className="half" /></div>
          </div>
        ))}
      </div>
      <p className="muted small">About 52% of days are up days. In testing, these models ranked days only slightly better than chance and did not beat buy-and-hold after costs. Not investment advice.</p>

      <div className="two">
        <div>
          <h3>Why Model C says this</h3>
          <p className="muted small">Exact contributions from the model (SHAP values). Right pushes toward “up”, left toward “down”.</p>
          <Explain items={r.models.C.explain} />
        </div>
        <div>
          <h3>Headlines in the news window ({r.headlines.length})</h3>
          {r.headlines.length ? (
            <ul className="headlines compact">
              {r.headlines.map((h, i) => (
                <li key={i} className={`hl ${h.label}`}>
                  <span className={`pill ${h.label}`}>{signed(h.score, 2)}</span>
                  <span className="hl-text">{h.headline}<span className="muted small"> · {h.available_at}</span></span>
                </li>
              ))}
            </ul>
          ) : <p className="muted">No headlines for this stock in the window.</p>}
        </div>
      </div>
    </section>
  )
}

function Explain({ items }) {
  const max = Math.max(...items.map((d) => Math.abs(d.effect)), 1e-9)
  return (
    <div className="explain">
      {items.map((d) => (
        <div key={d.feature} className="ex-row" title={d.feature}>
          <span className="ex-name">{d.description}<span className="muted"> = {Math.abs(d.value) < 10 ? d.value.toFixed(3) : d.value.toFixed(0)}</span></span>
          <span className="ex-bar">
            <span className="ex-mid" />
            <span className={d.effect >= 0 ? 'ex-pos' : 'ex-neg'}
              style={{ width: `${(Math.abs(d.effect) / max) * 50}%`, [d.effect >= 0 ? 'left' : 'right']: '50%' }} />
          </span>
        </div>
      ))}
    </div>
  )
}

function WhatIf({ r }) {
  const w = r.what_if
  return (
    <div className="whatif">
      <p>
        FinBERT reads <em>“{w.headline}”</em> as <span className={`pill ${w.label}`}>{w.label} {signed(w.score, 2)}</span>
      </p>
      <table>
        <thead><tr><th>Model</th><th>Before</th><th>With headline</th><th>Change</th></tr></thead>
        <tbody>
          {Object.entries(w.models).map(([m, v]) => (
            <tr key={m}><td>{MODEL_NAMES[m]}</td><td>{pct(r.models[m].prob)}</td><td>{pct(v.prob)}</td><td>{signed(v.change * 100, 2)} pts</td></tr>
          ))}
        </tbody>
      </table>
      <p className="muted small">
        Model A ignores news, so it never moves. Small changes for B and C are the honest finding of this project: the models learned that one headline carries very little information about the next move.
      </p>
    </div>
  )
}
