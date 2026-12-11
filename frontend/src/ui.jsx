// Shared building blocks: data loading, number formats, and the small visual
// vocabulary (move level, direction lean) used on every page.
import { createContext, useContext, useEffect, useRef, useState } from 'react'

export function useJson(url) {
  const [state, setState] = useState({ data: null, error: null })
  useEffect(() => {
    let live = true
    setState({ data: null, error: null })
    fetch(url)
      .then((r) => (r.ok ? r.json() : r.json().then((d) => Promise.reject(new Error(d.detail || r.status)))))
      .then((d) => live && setState({ data: d, error: null }))
      .catch((e) => live && setState({ data: null, error: e.message }))
    return () => { live = false }
  }, [url])
  return state
}

// ---------------------------------------------------------------- formats

export const money = (v) => `$${v.toLocaleString('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`
export const change = (v) => `${v >= 0 ? '+' : '−'}${Math.abs(v * 100).toFixed(2)}%`
export const pctMove = (v) => `±${(v * 100).toFixed(1)}%`
export const pct0 = (v) => `${Math.round(v * 100)}%`

const asDate = (d) => new Date(`${String(d).slice(0, 10)}T12:00:00`)
export const longDate = (d) => asDate(d).toLocaleDateString('en-US', { weekday: 'long', month: 'long', day: 'numeric' })
export const shortDate = (d) => asDate(d).toLocaleDateString('en-US', { weekday: 'short', month: 'short', day: 'numeric' })
export const monthDay = (d) => asDate(d).toLocaleDateString('en-US', { month: 'short', day: 'numeric' })

// "2026-12-07 16:32" (New York time) -> "Dec 7, 4:32 PM"
export function stamp(s) {
  if (!s) return ''
  const [d, t = '00:00'] = String(s).replace('T', ' ').slice(0, 16).split(' ')
  const [h, m] = t.split(':').map(Number)
  const time = `${((h + 11) % 12) + 1}:${String(m).padStart(2, '0')} ${h < 12 ? 'AM' : 'PM'}`
  return `${monthDay(d)}, ${time}`
}

// ---------------------------------------------------------------- move level

export const MOVE = {
  big: { label: 'Big move likely', short: 'Big move', bars: 3 },
  normal: { label: 'Normal day', short: 'Normal', bars: 2 },
  calm: { label: 'Calm day likely', short: 'Calm', bars: 1 },
}

// Three rising bars, filled up to the level: reads like a signal meter.
export function MoveIcon({ level, size = 14 }) {
  const n = MOVE[level].bars
  return (
    <svg className={`move-icon ${level}`} width={size} height={size} viewBox="0 0 14 14" aria-hidden="true">
      {[0, 1, 2].map((i) => (
        <rect key={i} x={1 + i * 4.5} y={9 - i * 3.5} width="3" height={4 + i * 3.5} rx="1" className={i < n ? 'on' : 'off'} />
      ))}
    </svg>
  )
}

export function MoveChip({ level, short }) {
  return (
    <span className={`chip-move ${level}`}>
      <MoveIcon level={level} /> {short ? MOVE[level].short : MOVE[level].label}
    </span>
  )
}

// Direction is close to a coin flip, so it is shown quietly, with its probability.
export function Lean({ call, prob, confidence }) {
  return (
    <span className={`lean ${call} ${confidence}`}>
      <span className="lean-arrow" aria-hidden="true">{call === 'up' ? '↑' : '↓'}</span>
      {call === 'up' ? 'Up' : 'Down'} <span className="lean-prob">{pct0(call === 'up' ? prob : 1 - prob)}</span>
    </span>
  )
}

export function Skeleton({ rows = 4, height = 56 }) {
  return (
    <div className="skeleton" aria-busy="true" aria-label="Loading">
      {Array.from({ length: rows }, (_, i) => <div key={i} className="sk-line" style={{ height }} />)}
    </div>
  )
}

export function ErrorNote({ error, what }) {
  return (
    <div className="empty">
      <p className="empty-title">Couldn’t load {what}</p>
      <p className="muted">{error}. Is the API running? Start it with <code>python -m marketplus.api</code>.</p>
    </div>
  )
}

// ---------------------------------------------------------------- data freshness

function nyNow() {
  // Wall-clock date and minutes in New York, whatever the viewer's time zone.
  const parts = Object.fromEntries(new Intl.DateTimeFormat('en-CA', {
    timeZone: 'America/New_York', year: 'numeric', month: '2-digit', day: '2-digit', hour: '2-digit', minute: '2-digit', hourCycle: 'h23',
  }).formatToParts(new Date()).map((p) => [p.type, p.value]))
  return { date: `${parts.year}-${parts.month}-${parts.day}`, minutes: Number(parts.hour) * 60 + Number(parts.minute) }
}

// Why the outlook on screen should not be trusted as-is, or null if it is current.
export function staleness(status) {
  if (!status?.refreshed_at) return { kind: 'none', text: 'No live data yet.' }
  const now = nyNow()
  const hours = (Date.now() - new Date(status.refreshed_at).getTime()) / 3.6e6
  // After that session's 4:00 PM close, its outlook is history too.
  if (now.date > status.next_session || (now.date === status.next_session && now.minutes >= 16 * 60)) {
    return { kind: 'passed', text: `This outlook was for ${shortDate(status.next_session)}, which has passed.` }
  }
  if (now.date === status.next_session && now.minutes >= 9 * 60 && !status.preopen_final) {
    return { kind: 'due', text: 'It’s past 9:00 AM ET. Get the latest data so this morning’s news is included.' }
  }
  if (hours > 30) return { kind: 'old', text: `Data is ${Math.round(hours / 24)} day${hours >= 36 ? 's' : ''} old.` }
  if (status.warnings?.length) return { kind: 'partial', text: `Some data could not be updated: ${status.warnings.join('; ')}.` }
  return null
}

// ---------------------------------------------------------------- live prices

// One poller for the whole app, shared through context, so ten rows on the home
// page cost one request, not ten. Display only: the models never see these prices.
const QuotesContext = createContext({ data: null, error: null })
const OPEN_MS = 15000 // while the market is open
const CLOSED_MS = 60000 // pre-market, after hours and closed days still see the odd trade

export function QuotesProvider({ children }) {
  const [state, setState] = useState({ data: null, error: null })
  useEffect(() => {
    let timer = null
    let alive = true
    async function poll() {
      clearTimeout(timer)
      let next = CLOSED_MS
      if (document.visibilityState === 'visible') {
        try {
          const r = await fetch('/api/quotes')
          const d = await r.json()
          if (!r.ok) throw new Error(d.detail || r.status)
          if (alive) setState({ data: d, error: d.stale ? d.error : null })
          if (d.market?.state === 'open') next = OPEN_MS
        } catch (e) {
          // Keep showing the last prices we had, flagged as not updating.
          if (alive) setState((s) => ({ data: s.data, error: e.message }))
        }
      }
      if (alive) timer = setTimeout(poll, next)
    }
    poll()
    // Coming back to the tab refreshes at once instead of waiting for the timer.
    const onVisible = () => document.visibilityState === 'visible' && poll()
    document.addEventListener('visibilitychange', onVisible)
    return () => { alive = false; clearTimeout(timer); document.removeEventListener('visibilitychange', onVisible) }
  }, [])
  return <QuotesContext.Provider value={state}>{children}</QuotesContext.Provider>
}

export const useQuotes = () => useContext(QuotesContext)

// Adds `shown`: the live price while the market is open, otherwise the last
// session's close, so the price always matches the change printed beside it.
export function withShown(q, state) {
  if (!q) return null
  return { ...q, market: state, shown: state === 'open' ? q.price : (q.session_close ?? q.price) }
}

export function useQuote(ticker) {
  const { data } = useQuotes()
  return withShown(data?.quotes?.[ticker], data?.market?.state)
}

// "2026-12-11T09:31:05-05:00" -> "9:31:05 AM" in New York time
export const clock = (iso) => new Date(iso).toLocaleTimeString('en-US', { timeZone: 'America/New_York', hour: 'numeric', minute: '2-digit', second: '2-digit' })
const opensAt = (iso) => new Date(iso).toLocaleString('en-US', { timeZone: 'America/New_York', weekday: 'short', hour: 'numeric', minute: '2-digit' })

// Briefly tints a number green or red when it changes, like a ticker board.
export function useFlash(value) {
  const prev = useRef(value)
  const [flash, setFlash] = useState('')
  useEffect(() => {
    if (prev.current != null && value != null && value !== prev.current) {
      setFlash(value > prev.current ? 'flash-up' : 'flash-down')
      const t = setTimeout(() => setFlash(''), 900)
      prev.current = value
      return () => clearTimeout(t)
    }
    prev.current = value
  }, [value])
  return flash
}

const STATE_TEXT = { open: 'Market open', 'pre-market': 'Pre-market', 'after hours': 'After hours', closed: 'Market closed' }

export function MarketPill() {
  const { data, error } = useQuotes()
  if (!data) return error ? <span className="mkt off" title={error}><span className="mkt-dot" />Live prices unavailable</span> : null
  const m = data.market
  const spy = data.quotes.SPY
  return (
    <span className={`mkt ${m.state === 'open' ? 'open' : ''} ${error ? 'off' : ''}`} title={error ? `Not updating: ${error}` : `Prices from ${data.source}, checked ${clock(data.fetched_at)} ET`}>
      <span className="mkt-dot" />
      {STATE_TEXT[m.state]}
      {m.state !== 'open' && m.next_open && <span className="muted"> · opens {opensAt(m.next_open)}</span>}
      {spy?.change != null && <span className={`tabular ${spy.change >= 0 ? 'pos' : 'neg'}`}> · S&amp;P 500 {change(spy.change)}</span>}
    </span>
  )
}
