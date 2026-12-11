// Plain-English wording for everything a visitor sees on the Today page.
// The model's own names (ret_1, dist_ma20, ...) stay in the code and in the
// report; this file only decides how they are described to users.

export const FEATURE_LABELS = {
  ret_1: 'Yesterday’s price move',
  ret_2: 'Price move over 2 days',
  ret_5: 'Price move over the past week',
  ret_10: 'Price move over 2 weeks',
  ret_20: 'Price move over the past month',
  vol_20: 'How jumpy the price has been',
  volume_rel_20: 'Trading activity vs. normal',
  rsi_14: 'Recent gains vs. losses',
  dist_ma20: 'Price vs. its 1-month average',
  dist_ma50: 'Price vs. its 2½-month average',
  spy_ret_1: 'Whole market’s move yesterday',
  day_of_week: 'Day of the week',
  sent_mean: 'Mood of today’s news',
  headline_count: 'Number of headlines',
  neg_share: 'Share of bad news',
  sent_std: 'How much the headlines disagree',
  sent_roll3: 'News mood over 3 days',
  sent_roll5: 'News mood over 5 days',
  no_news: 'No news at all',
  on_sent_mean: 'Mood of overnight news',
  on_count: 'Number of overnight headlines',
  mkt_sent: 'Mood of market-wide news',
  mkt_count: 'Amount of market-wide news',
  sector_sent: 'Mood of news about similar companies',
  macro_sent: 'Mood of economy news (rates, tariffs…)',
  macro_count: 'Amount of economy news',
  sent_surprise: 'News mood vs. usual for this stock',
  count_surprise: 'Amount of news vs. usual for this stock',
}

export const featureLabel = (feature, fallback) => FEATURE_LABELS[feature] || fallback

// The three models, as a visitor would describe them.
export const MODEL_LABELS = {
  A: ['Prices only', 'Uses only price history'],
  B: ['Prices + news', 'Adds the mood of news about this stock'],
  C: ['Prices + all news', 'Also adds news about the whole market and the economy'],
}

// Reasons come from the API as bare facts ("The session is a Friday"). This
// turns each into a plain sentence plus the "because", worded to agree with
// the direction the model actually pushed (up = raises the chance of closing
// higher). The "because" lines describe what the model learned from past data.
const pct = (x) => `${Math.abs(parseFloat(x)).toFixed(1)}%`

export function explainReason(text, direction) {
  const up = direction === 'up'
  let m
  if ((m = text.match(/^The stock moved ([+-][\d.]+)% over the last (day|\d+ days)/))) {
    const fell = parseFloat(m[1]) < 0
    const when = m[2] === 'day' ? 'yesterday' : m[2] === '10 days' ? 'over the past 2 weeks' : `over the last ${m[2]}`
    const fact = `The stock ${fell ? 'fell' : 'rose'} ${pct(m[1])} ${when}.`
    const why = fell
      ? (up ? 'After a drop, stocks have often bounced back a little.' : 'The model expects some of that weakness to continue.')
      : (up ? 'The model expects some of that strength to continue.' : 'After a rise, stocks have often given a little back.')
    return { fact, why }
  }
  if ((m = text.match(/^The price is ([+-][\d.]+)% away from its (20|50)-day average/))) {
    const below = parseFloat(m[1]) < 0
    const span = m[2] === '20' ? '1-month' : '2½-month'
    const fact = `The price is ${pct(m[1])} ${below ? 'below' : 'above'} its ${span} average.`
    const why = below
      ? (up ? 'Prices well below their average have often recovered a little.' : 'The model expects the weakness to continue.')
      : (up ? 'The model expects the upward trend to continue.' : 'Prices well above their average have often cooled off a little.')
    return { fact, why }
  }
  if ((m = text.match(/^The overall market moved ([+-][\d.]+)% in the last session/))) {
    const fell = parseFloat(m[1]) < 0
    const fact = `The whole market ${fell ? 'fell' : 'rose'} ${pct(m[1])} yesterday.`
    const why = fell
      ? (up ? 'After a market-wide drop, stocks have often rebounded a little.' : 'Market weakness often spills into the next day.')
      : (up ? 'Market strength often carries into the next day.' : 'After a market-wide rise, stocks have often paused.')
    return { fact, why }
  }
  if ((m = text.match(/^The session is a (\w+)/))) {
    return {
      fact: `The forecast is for a ${m[1]}.`,
      why: `In past years, stocks closed above their opening price a little ${up ? 'more' : 'less'} often on ${m[1]}s.`,
    }
  }
  if ((m = text.match(/^Momentum \(RSI\) is (\d+)/))) {
    return { fact: `Recent gains vs. losses score ${m[1]} out of 100.`, why: '' }
  }
  return { fact: text.endsWith('.') ? text : `${text}.`, why: '' }
}

export const MOOD = { positive: 'Good news', negative: 'Bad news', neutral: 'Neutral' }
