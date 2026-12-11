import { useState } from 'react'
import { LineChart } from './Chart.jsx'
import { useJson } from './ui.jsx'

const MODEL_NAMES = { A: 'A · price only', B: 'B · + stock news', C: 'C · + market & macro news' }
const SETUP_NAMES = {
  preopen: 'Pre-open (practical): decide 9:00 am, buy at open, sell at close',
  close: 'Close (research): decide at close, predict next close',
}
const NEWS_COLS = ['sent_mean', 'headline_count', 'neg_share', 'sent_std', 'sent_roll3', 'sent_roll5', 'no_news', 'on_sent_mean', 'on_count']
const CONTEXT_COLS = ['mkt_sent', 'mkt_count', 'sector_sent', 'macro_sent', 'macro_count', 'sent_surprise', 'count_surprise']

const pct = (p, d = 1) => (p == null ? '–' : `${(p * 100).toFixed(d)}%`)
const num = (v, d = 4) => (v == null ? '–' : v.toFixed(d))
const signed = (v, d = 4) => (v == null ? '–' : `${v >= 0 ? '+' : ''}${v.toFixed(d)}`)

function Loading({ error }) {
  return <p className="muted">{error ? `Could not load (${error}).` : 'Loading…'}</p>
}

function Verdict({ ci }) {
  const zero = ci.low <= 0 && ci.high >= 0
  return <span className={zero ? 'muted' : ci.low > 0 ? 'good' : 'bad'}>{zero ? 'no measurable difference' : ci.low > 0 ? 'better' : 'worse'}</span>
}

export function Results() {
  const { data, error } = useJson('/api/results')
  const [setup, setSetup] = useState('preopen')
  if (!data) return <section className="card"><Loading error={error} /></section>
  const r = data.setups[setup]
  const sim = data.simulation?.[setup]
  const imp = Object.entries(r.importance.C)
  const maxImp = Math.max(...imp.map(([, v]) => v))
  const curveKeys = ['buy_and_hold', 'threshold_A_2bp', 'threshold_B_2bp', 'threshold_C_2bp', 'top3_B_2bp', 'top3_C_2bp'].map((k) => `${setup}:${k}`)
  const track = data.live?.track_record

  const bm = data.bigmove
  return (
    <div className="results">
      {bm && (
        <section className="card">
          <h2>Big-move model: will today move more than 1.5× the stock’s typical day?</h2>
          <p className="muted small">Decided at 9:00 am; up or down both count. Typical = median absolute daily move over the previous 60 sessions. About 33% of days qualify. Same walk-forward test, 2021–2026.</p>
          <table>
            <thead><tr><th>Model</th><th>ROC-AUC</th><th>Log loss</th><th>Big-move rate on top-20% warning days</th></tr></thead>
            <tbody>{Object.entries(bm.overall).map(([m, o]) => (
              <tr key={m}><td>{MODEL_NAMES[m]}</td><td>{num(o.roc_auc)}</td><td>{num(o.log_loss)}</td><td>{pct(bm.alerts[m].overall.alert_rate)} <span className="muted">vs {pct(bm.alerts[m].overall.base_rate)} overall</span></td></tr>
            ))}</tbody>
          </table>
          <p className="small">{Object.entries(bm.comparisons).map(([k, ci]) => `${k.replace('-', ' − ')}: ${signed(ci.diff)} [${signed(ci.low)}, ${signed(ci.high)}]`).join(' · ')}</p>
          <p className="small">Move size is far more predictable than direction (ROC-AUC about 0.61 against 0.51). Most of the skill comes from recent volatility; news adds a little, but the interval still includes zero.</p>
        </section>
      )}
      <div className="seg">
        {Object.entries(SETUP_NAMES).map(([k, v]) => (
          <button key={k} className={setup === k ? 'active' : ''} onClick={() => setSetup(k)}>{v}</button>
        ))}
      </div>

      <section className="card">
        <h2>Main result: does news improve ROC-AUC?</h2>
        <p className="muted small">Walk-forward test {r.test_years[0]}–{r.test_years.at(-1)} (2026 to Sep 30). Each year is predicted by models trained only on earlier years. 95% intervals resample whole trading days.</p>
        <table>
          <thead><tr><th>Comparison</th><th>ROC-AUC difference</th><th>95% interval</th><th>Verdict</th></tr></thead>
          <tbody>
            {Object.entries(r.comparisons).map(([k, ci]) => (
              <tr key={k}><td>{k.replace('-', ' − ')}</td><td>{signed(ci.diff)}</td><td>[{signed(ci.low)}, {signed(ci.high)}]</td><td><Verdict ci={ci} /></td></tr>
            ))}
          </tbody>
        </table>
        <p className="small">
          <strong>Robustness</strong> (LightGBM default settings, no tuning):{' '}
          {Object.entries(r.robustness_default_params.comparisons).map(([k, ci]) => `${k.replace('-', '−')} ${signed(ci.diff)} [${signed(ci.low)}, ${signed(ci.high)}]`).join(' · ')}
        </p>
      </section>

      <section className="card">
        <h2>Pooled test metrics</h2>
        <table>
          <thead><tr><th>Model</th><th>Rows</th><th>ROC-AUC</th><th>Log loss</th><th>Brier</th><th>Accuracy</th><th>“Always up” accuracy</th></tr></thead>
          <tbody>
            {Object.entries(r.overall).map(([m, o]) => (
              <tr key={m}><td>{MODEL_NAMES[m]}</td><td>{o.n}</td><td>{num(o.roc_auc)}</td><td>{num(o.log_loss)}</td><td>{num(o.brier)}</td><td>{num(o.accuracy)}</td><td>{num(o.always_up_accuracy)}</td></tr>
            ))}
          </tbody>
        </table>
        {r.leak_check && (
          <p className="small"><strong>Leak check</strong> (news deliberately shifted one day into the future should raise ROC-AUC):{' '}
            B {num(r.leak_check.B_correct)} → {num(r.leak_check.B_shifted)}, C {num(r.leak_check.C_correct)} → {num(r.leak_check.C_shifted)}</p>
        )}
      </section>

      {sim && (
        <section className="card">
          <h2>Trading simulation, test years only, 2 bp cost per side</h2>
          <p className="muted small">
            {setup === 'preopen' ? 'Buy picked stocks at the open, sell at the close; cash otherwise.' : 'Hold picked stocks close to close. Idealized: assumes trading at the same close the model just used.'}{' '}
            “threshold” buys every stock above 50%; “top3” buys the three highest each day. Excess return is against buy-and-hold, with a 95% bootstrap interval.
          </p>
          {data.curves && <LineChart rows={data.curves} keys={curveKeys} />}
          <table>
            <thead><tr><th>Strategy</th><th>Total return</th><th>Per year</th><th>Sharpe</th><th>Max drawdown</th><th>Excess / yr vs buy-and-hold</th></tr></thead>
            <tbody>
              {Object.entries(sim).filter(([k]) => k === 'buy_and_hold' || k.endsWith('_2bp')).map(([k, v]) => (
                <tr key={k}><td>{k.replace('_2bp', '')}</td><td>{pct(v.total_return, 0)}</td><td>{pct(v.annual_return)}</td><td>{num(v.sharpe, 2)}</td><td>{pct(v.max_drawdown, 0)}</td>
                  <td>{v.excess_annual == null ? '–' : `${signed(v.excess_annual * 100, 1)}% [${signed(v.excess_low * 100, 0)}, ${signed(v.excess_high * 100, 0)}]`}</td></tr>
              ))}
            </tbody>
          </table>
        </section>
      )}

      <div className="two">
        <section className="card">
          <h2>ROC-AUC by test year</h2>
          <AucTable rows={r.by_year} />
          <h2 style={{ marginTop: 20 }}>Days with news versus without</h2>
          <AucTable rows={r.by_news} />
        </section>
        <section className="card">
          <h2>ROC-AUC by stock</h2>
          <AucTable rows={r.by_stock} />
        </section>
      </div>

      <div className="two">
        <section className="card">
          <h2>Model C feature importance</h2>
          <p className="muted small">Share of total gain, mean over the six folds. <span className="sent">Stock news</span> · <span className="ctx">market & macro news</span> · price</p>
          <div className="imp">
            {imp.map(([k, v]) => {
              const cls = NEWS_COLS.includes(k) ? 'sent' : CONTEXT_COLS.includes(k) ? 'ctx' : ''
              return (
                <div key={k} className="imp-row">
                  <span className={`imp-name ${cls}`}>{k}</span>
                  <span className="imp-bar"><span className={cls} style={{ width: `${(v / maxImp) * 100}%` }} /></span>
                  <span className="small">{pct(v)}</span>
                </div>
              )
            })}
          </div>
        </section>
        <section className="card">
          <h2>Live track record, direction (ROC-AUC)</h2>
          {track ? (
            <>
              <p className="muted small">Days after the study, predicted by models trained only on 2016–Sep 2026. Samples are small (about 22–25 trading days each), so ROC-AUC can swing by ±0.08 from chance alone.</p>
              <table>
                <thead><tr><th>Setup · news</th><th>Rows</th><th>A</th><th>B</th><th>C</th></tr></thead>
                <tbody>{Object.entries(track).map(([k, v]) => (
                  <tr key={k}><td>{k}</td><td>{v.n}</td><td>{num(v.auc.A, 3)}</td><td>{num(v.auc.B, 3)}</td><td>{num(v.auc.C, 3)}</td></tr>
                ))}</tbody>
              </table>
            </>
          ) : <p className="muted">Run the refresh to build a live track record.</p>}
        </section>
      </div>
    </div>
  )
}

function AucTable({ rows }) {
  return (
    <table>
      <thead><tr><th></th><th>A</th><th>B</th><th>C</th><th>C − A</th></tr></thead>
      <tbody>{Object.entries(rows).map(([k, v]) => (
        <tr key={k}><td>{k}</td><td>{num(v.auc_A)}</td><td>{num(v.auc_B)}</td><td>{num(v.auc_C)}</td><td>{signed(v.auc_C - v.auc_A)}</td></tr>
      ))}</tbody>
    </table>
  )
}
