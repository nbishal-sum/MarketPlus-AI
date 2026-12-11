import { AnimatePresence, MotionConfig, motion } from 'framer-motion'
import { useEffect, useMemo, useRef, useState } from 'react'
import Command, { TickerTape } from './Command.jsx'
import { Results } from './Details.jsx'
import { Ambient, EASE } from './fx.jsx'
import Predict from './Predict.jsx'
import Track from './Track.jsx'
import { change, ErrorNote, money, QuotesProvider, Skeleton, stamp, useJson, useQuotes, withShown } from './ui.jsx'

// ---------------------------------------------------------------- routing

function readHash() {
  const [, name, ticker] = window.location.hash.split('/')
  if (name === 'stock' && ticker) return { name: 'home', ticker: ticker.toUpperCase() }
  if (name === 'track' || name === 'research') return { name }
  return { name: 'home', ticker: null }
}

// The research page stays reachable from the footer (the course needs a results page) but is not a customer menu item.
const NAV = [['home', 'Today', '/'], ['track', 'Track record', '/track']]

export default function App() {
  const [page, setPage] = useState(readHash)
  const [version, setVersion] = useState(0)
  const [palette, setPalette] = useState(false)
  // Pages live in the URL hash (#/stock/NVDA, #/track) so links and the back button work.
  useEffect(() => {
    const onHash = () => {
      const next = readHash()
      setPage((prev) => {
        if (next.name !== prev.name) window.scrollTo(0, 0)
        return next
      })
    }
    window.addEventListener('hashchange', onHash)
    return () => window.removeEventListener('hashchange', onHash)
  }, [])
  // Cmd+K / Ctrl+K anywhere opens the stock search.
  useEffect(() => {
    const onKey = (e) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k') { e.preventDefault(); setPalette((o) => !o) }
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [])
  const { data: overview, error } = useJson(`/api/overview?v=${version}`)
  const refreshed = () => setVersion((v) => v + 1)

  return (
    <MotionConfig reducedMotion="user">
      <QuotesProvider>
        <Ambient />
        <a className="skip" href="#content" onClick={(e) => { e.preventDefault(); document.getElementById('content')?.focus() }}>Skip to content</a>
        <Header active={page.name} status={overview?.status} onSearch={() => setPalette(true)} />
        <TickerTape rows={overview?.stocks} />
        <div className="page" id="content" tabIndex={-1}>
          {page.name === 'home' && (
            error ? <main><ErrorNote error={error} what="today’s outlook" /></main>
              : overview ? <Command ticker={page.ticker} overview={overview} version={version} onRefreshed={refreshed} />
                : <main><div className="sk-title" /><Skeleton rows={4} height={120} /></main>
          )}
          {page.name === 'track' && <Track key={version} />}
          {page.name === 'research' && <Research onRefreshed={refreshed} />}
          <footer>
            <span>Forecasts are estimates, not investment advice.</span>
            <a className="foot-link" href="#/research">Research</a>
          </footer>
        </div>
        <AnimatePresence>{palette && <Palette rows={overview?.stocks || []} onClose={() => setPalette(false)} />}</AnimatePresence>
      </QuotesProvider>
    </MotionConfig>
  )
}

// ---------------------------------------------------------------- header

function Logo() {
  // An "M" drawn as a rising pulse line, with a plus at its peak.
  return (
    <svg width="28" height="28" viewBox="0 0 28 28" aria-hidden="true" className="logo">
      <rect width="28" height="28" rx="8" className="logo-bg" />
      <motion.path d="M5 19 L9 19 L11.5 10 L14 17 L16.5 8 L18.5 14 L21 14" className="logo-line"
        initial={{ pathLength: 0 }} animate={{ pathLength: 1 }} transition={{ duration: 1.2, ease: EASE }} />
      <path d="M21 5.5 v5 M18.5 8 h5" className="logo-plus" />
    </svg>
  )
}

const STATE_TEXT = { open: 'Market open', 'pre-market': 'Opens 9:30 AM ET', 'after hours': 'Market closed', closed: 'Market closed' }

function StatusPill({ status }) {
  const { data, error } = useQuotes()
  const ok = data && !error
  const state = data?.market?.state
  return (
    <span className={`status ${ok ? 'ok' : 'off'} ${state === 'open' ? 'open' : ''}`}
      title={[status?.refreshed_at && `Forecasts updated ${stamp(status.refreshed_at)} ET`, error].filter(Boolean).join('\n')}>
      <span className="status-dot" />
      <span>{ok ? (STATE_TEXT[state] || 'Live') : 'Prices offline'}</span>
      {ok && state === 'open' && <span className="muted hide-sm">· prices live</span>}
    </span>
  )
}

function ThemeToggle() {
  const [theme, setTheme] = useState(() => document.documentElement.dataset.theme || 'dark')
  const flip = () => {
    const next = theme === 'dark' ? 'light' : 'dark'
    if (next === 'light') document.documentElement.dataset.theme = 'light'
    else delete document.documentElement.dataset.theme
    document.querySelector('meta[name=theme-color]')?.setAttribute('content', next === 'light' ? '#F5F7F6' : '#080B0A')
    try { localStorage.setItem('theme', next) } catch { /* private mode: still switches for this visit */ }
    setTheme(next)
  }
  const label = theme === 'dark' ? 'Switch to light mode' : 'Switch to dark mode'
  return (
    <button type="button" className="theme-btn" onClick={flip} aria-label={label} title={label}>
      <AnimatePresence mode="wait" initial={false}>
        <motion.svg key={theme} width="16" height="16" viewBox="0 0 16 16" aria-hidden="true"
          initial={{ rotate: -90, opacity: 0 }} animate={{ rotate: 0, opacity: 1 }} exit={{ rotate: 90, opacity: 0 }} transition={{ duration: 0.25 }}>
          {theme === 'dark'
            ? <><circle cx="8" cy="8" r="3" /><path d="M8 1.5v1.5M8 13v1.5M1.5 8H3M13 8h1.5M3.4 3.4l1 1M11.6 11.6l1 1M3.4 12.6l1-1M11.6 4.4l1-1" /></>
            : <path d="M13.5 9.5A5.5 5.5 0 0 1 6.5 2.5a5.5 5.5 0 1 0 7 7z" />}
        </motion.svg>
      </AnimatePresence>
    </button>
  )
}

function Header({ active, status, onSearch }) {
  return (
    <header className="topbar">
      <div className="topbar-inner">
        <a className="brand" href="#/" aria-label="MarketPlus home">
          <Logo />
          <span className="brand-text">MarketPlus<span className="brand-ai">AI</span></span>
        </a>
        <nav className="topnav" aria-label="Main">
          {NAV.map(([key, label, path]) => (
            <a key={key} href={`#${path}`} className={active === key ? 'on' : ''} aria-current={active === key ? 'page' : undefined}>
              {active === key && <motion.span layoutId="nav-pill" className="nav-pill" transition={{ type: 'spring', stiffness: 420, damping: 34 }} />}
              <span className="nav-text">{label}</span>
            </a>
          ))}
        </nav>
        <div className="top-right">
          <button type="button" className="search-btn" onClick={onSearch} aria-label="Search stocks (Command K)">
            <svg width="14" height="14" viewBox="0 0 14 14" aria-hidden="true"><circle cx="6" cy="6" r="4.5" /><path d="M9.5 9.5 L13 13" /></svg>
            <span className="hide-sm">Search stocks</span>
            <kbd className="hide-sm">⌘K</kbd>
          </button>
          <ThemeToggle />
          <StatusPill status={status} />
        </div>
      </div>
    </header>
  )
}

// ---------------------------------------------------------------- command palette

function Palette({ rows, onClose }) {
  const [q, setQ] = useState('')
  const [i, setI] = useState(0)
  const input = useRef(null)
  const { data } = useQuotes()
  const items = useMemo(() => {
    const all = [
      ...rows.map((r) => ({ key: r.ticker, label: r.name, ticker: r.ticker, href: `#/stock/${r.ticker}` })),
      { key: 'track', label: 'Track record', href: '#/track' },
    ]
    const s = q.trim().toLowerCase()
    return s ? all.filter((x) => x.label.toLowerCase().includes(s) || x.key.toLowerCase().includes(s)) : all
  }, [rows, q])
  useEffect(() => { input.current?.focus() }, [])
  const go = (x) => { if (x) { window.location.hash = x.href; onClose() } }
  function onKey(e) {
    if (e.key === 'Escape') onClose()
    else if (e.key === 'ArrowDown') { e.preventDefault(); setI((n) => Math.min(items.length - 1, n + 1)) }
    else if (e.key === 'ArrowUp') { e.preventDefault(); setI((n) => Math.max(0, n - 1)) }
    else if (e.key === 'Enter') go(items[i])
  }
  return (
    <motion.div className="palette-back" onClick={onClose} initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }}>
      <motion.div className="palette" role="dialog" aria-modal="true" aria-label="Search stocks" onClick={(e) => e.stopPropagation()}
        initial={{ opacity: 0, y: -12, scale: 0.98 }} animate={{ opacity: 1, y: 0, scale: 1 }} exit={{ opacity: 0, y: -8, scale: 0.98 }}
        transition={{ duration: 0.25, ease: EASE }}>
        <input ref={input} value={q} onChange={(e) => { setQ(e.target.value); setI(0) }} onKeyDown={onKey}
          placeholder="Search a stock or page…" aria-label="Search" />
        <ul>
          {items.map((x, n) => {
            const quote = x.ticker && withShown(data?.quotes?.[x.ticker], data?.market?.state)
            return (
              <li key={x.key}>
                <button type="button" className={n === i ? 'on' : ''} onPointerEnter={() => setI(n)} onClick={() => go(x)}>
                  {n === i && <motion.span layoutId="pal-hl" className="pal-hl" transition={{ type: 'spring', stiffness: 500, damping: 40 }} />}
                  <span className="mono pal-tk">{x.ticker || '→'}</span>
                  <span className="pal-label">{x.label}</span>
                  {quote && <span className="mono small">{money(quote.shown)} <span className={quote.change >= 0 ? 'pos' : 'neg'}>{change(quote.change)}</span></span>}
                </button>
              </li>
            )
          })}
          {!items.length && <li className="muted pal-empty">No match. The app covers ten stocks.</li>}
        </ul>
      </motion.div>
    </motion.div>
  )
}

// ---------------------------------------------------------------- research

function Research({ onRefreshed }) {
  return (
    <main className="research">
      <section className="hero">
        <span className="eyebrow">The research behind MarketPlus</span>
        <h1 className="display">Does the news help predict stocks?</h1>
        <p className="lede">
          We tested the same machine-learning model with and without financial news on ten large US stocks, 2016 to September 2026.
          Every year from 2021 on was predicted by a model trained only on the years before it.
        </p>
      </section>

      <section className="findings">
        <div className="finding">
          <span className="finding-num tabular">0.51</span>
          <p><strong>Direction is a coin flip.</strong> Whether a stock closes up or down is barely better than chance, with or without news.</p>
        </div>
        <div className="finding good">
          <span className="finding-num tabular">0.61</span>
          <p><strong>Big moves are predictable.</strong> Whether a stock will swing more than usual shows clear skill, mostly from recent volatility.</p>
        </div>
        <div className="finding">
          <span className="finding-num tabular">+0.005</span>
          <p><strong>News adds very little.</strong> The gain from news is too small to rule out luck, in every comparison we ran.</p>
        </div>
      </section>
      <p className="fineprint">Scores are ROC-AUC on 2021–2026 test data: 0.50 is a coin flip, 1.00 is perfect.</p>

      <h2 className="section-title">How a prediction is made</h2>
      <ol className="steps">
        <li><strong>Collect</strong><span>Daily prices and about 143,000 headlines for ten stocks.</span></li>
        <li><strong>Read</strong><span>FinBERT scores every headline from −1 (negative) to +1 (positive).</span></li>
        <li><strong>Cut off at 9:00 AM</strong><span>Only news published before 9:00 AM New York time counts, so nothing from the future leaks in.</span></li>
        <li><strong>Predict</strong><span>A LightGBM model turns price and news features into a probability for each stock.</span></li>
      </ol>

      <h2 className="section-title">Try it yourself</h2>
      <Predict onRefreshed={onRefreshed} />

      <h2 className="section-title">Full evaluation</h2>
      <Results />
    </main>
  )
}
