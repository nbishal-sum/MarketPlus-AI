// Motion building blocks shared by every page: entrance stagger, spotlight
// cards, rolling digits and the ambient background. Purely visual: nothing
// here changes a number, it only animates numbers the API already returned.
import { motion } from 'framer-motion'
import { useEffect, useRef } from 'react'

// The brief's spring-like curve: fast start, long soft landing.
export const EASE = [0.16, 1, 0.3, 1]

export const stagger = {
  hidden: {},
  show: { transition: { staggerChildren: 0.15, delayChildren: 0.05 } },
}

export const rise = {
  hidden: { opacity: 0, y: 16 },
  show: { opacity: 1, y: 0, transition: { duration: 0.9, ease: EASE } },
}

// A bento surface whose border lights up under the cursor (the "flashlight").
// The cursor position goes into CSS variables; the glow itself is pure CSS.
export function Bento({ as = 'section', className = '', children, ...rest }) {
  const ref = useRef(null)
  const Tag = motion[as]
  function onMove(e) {
    const box = ref.current.getBoundingClientRect()
    ref.current.style.setProperty('--x', `${e.clientX - box.left}px`)
    ref.current.style.setProperty('--y', `${e.clientY - box.top}px`)
  }
  return (
    <Tag ref={ref} variants={rise} onPointerMove={onMove} className={`bento ${className}`} {...rest}>
      {children}
    </Tag>
  )
}

// Odometer: each digit is a column 0-9 that springs to its value, so a change
// from 52.2% to 58.5% rolls instead of jumping. Keys count from the right so
// the units digit stays the same element when the number gets longer.
export function Rolling({ text, className = '' }) {
  const chars = String(text).split('')
  return (
    <span className={`rolling ${className}`} role="img" aria-label={String(text)}>
      {chars.map((c, i) => {
        const key = chars.length - i
        if (!/\d/.test(c)) return <span key={`s${key}`} aria-hidden="true">{c}</span>
        return (
          <span key={`d${key}`} className="roll-col" aria-hidden="true">
            <motion.span className="roll-strip" initial={false} animate={{ y: `${-Number(c)}em` }}
              transition={{ type: 'spring', stiffness: 140, damping: 20 }}>
              {'0123456789'.split('').map((d) => <span key={d}>{d}</span>)}
            </motion.span>
          </span>
        )
      })}
    </span>
  )
}

// Drifting emerald light plus a dot grid that brightens around the cursor.
// One listener on the window writes the cursor into two CSS variables.
export function Ambient() {
  useEffect(() => {
    let frame = 0
    const root = document.documentElement
    function onMove(e) {
      cancelAnimationFrame(frame)
      frame = requestAnimationFrame(() => {
        root.style.setProperty('--cx', `${e.clientX}px`)
        root.style.setProperty('--cy', `${e.clientY}px`)
      })
    }
    window.addEventListener('pointermove', onMove)
    return () => { window.removeEventListener('pointermove', onMove); cancelAnimationFrame(frame) }
  }, [])
  return (
    <div className="ambient" aria-hidden="true">
      <div className="glow g1" />
      <div className="glow g2" />
      <div className="dots" />
      <div className="dots lit" />
    </div>
  )
}

// Sliding pill switcher: the highlight is one shared element (layoutId) that
// glides to the chosen option instead of jumping.
export function Switcher({ id, options, value, onChange, label, size = '' }) {
  return (
    <div className={`switcher ${size}`} role="group" aria-label={label}>
      {options.map(([key, text, title]) => (
        <button key={key} type="button" aria-pressed={value === key} className={value === key ? 'on' : ''} title={title}
          onClick={() => onChange(key)}>
          {value === key && <motion.span layoutId={id} className="switcher-pill" transition={{ type: 'spring', stiffness: 420, damping: 34 }} />}
          <span className="switcher-text">{text}</span>
        </button>
      ))}
    </div>
  )
}
