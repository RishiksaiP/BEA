import { useEffect, useLayoutEffect, useRef, useState } from 'react'
import { ArrowLeft, ArrowRight, ExternalLink, Globe2, LockKeyhole, MessageSquare, PanelLeftClose, PanelLeftOpen, RotateCw, Search, Star, X } from 'lucide-react'
import type { BrowserState, Layout, Tab } from '../shared'
import { message, request } from './api'

export default function BrowserPane({ tab, state, engine, privateMode, findSignal, refreshHistory, share, sidebar }: {
  tab: Tab; state?: BrowserState; engine: Layout['engine']; privateMode: boolean;
  sidebar?: { visible: boolean; toggle: () => void }
  findSignal: number; refreshHistory: () => void; share: (text: string) => void
}) {
  const [value, setValue] = useState(state?.url ?? tab.url ?? '')
  const [error, setError] = useState('')
  const [showFind, setShowFind] = useState(false)
  const pane = useRef<HTMLDivElement>(null)
  const address = useRef<HTMLInputElement>(null)
  const lastFind = useRef(findSignal)
  const loaded = useRef(false)

  useEffect(() => {
    if (document.activeElement !== address.current && state?.url) setValue(state.url)
  }, [state?.url])
  useEffect(() => {
    if (findSignal !== lastFind.current) { lastFind.current = findSignal; setShowFind(true) }
  }, [findSignal])

  async function navigate(input: string) {
    setError('')
    try {
      await request('browser:navigate', { id: tab.id, input, engine, private: privateMode })
      address.current?.blur()
    } catch (err) { setError(message(err)) }
  }

  useEffect(() => {
    if (loaded.current) return
    loaded.current = true
    if (tab.url && !state) void navigate(tab.url)
  }, [tab.id])
  useLayoutEffect(() => {
    const element = pane.current
    if (!element || !state || state.error) {
      void request('browser:place', null).catch(err => setError(message(err)))
      return
    }
    const update = () => {
      const bounds = element.getBoundingClientRect()
      const x = Math.round(bounds.left)
      const y = Math.round(bounds.top)
      void request('browser:place', { id: tab.id, bounds: {
        x: Math.max(0, x), y: Math.max(0, y),
        width: Math.max(0, Math.round(bounds.right) - x), height: Math.max(0, Math.round(bounds.bottom) - y),
      } }).catch(err => setError(message(err)))
    }
    const observer = new ResizeObserver(update)
    observer.observe(element)
    observer.observe(document.body)
    update()
    window.addEventListener('resize', update)
    return () => {
      observer.disconnect()
      window.removeEventListener('resize', update)
      void request('browser:place', null).catch(() => undefined)
    }
  }, [tab.id, Boolean(state), state?.error])

  function action(value: 'back' | 'forward' | 'reload' | 'stop' | 'external' | 'stopFind' | 'zoomIn' | 'zoomOut') {
    void request('browser:act', { id: tab.id, action: value }).catch(err => setError(message(err)))
  }

  return <div className="browser-pane">
    <div className="pane-bar omnibox-bar">
      {sidebar && <button className="icon" id="browser-sidebar-toggle" aria-expanded={sidebar.visible}
        aria-controls={sidebar.visible ? 'browser-library' : undefined}
        title={`${sidebar.visible ? 'Hide' : 'Show'} browser sidebar (Ctrl+Alt+Shift+B)`}
        aria-label={sidebar.visible ? 'Hide browser sidebar' : 'Show browser sidebar'}
        aria-keyshortcuts="Control+Alt+Shift+B" onClick={() => sidebar.toggle()}>
        {sidebar.visible ? <PanelLeftClose size={16} /> : <PanelLeftOpen size={16} />}
      </button>}
      <button className="icon" title="Back" aria-label="Back" disabled={!state?.back} onClick={() => action('back')}><ArrowLeft size={16} /></button>
      <button className="icon" title="Forward" aria-label="Forward" disabled={!state?.forward} onClick={() => action('forward')}><ArrowRight size={16} /></button>
      <button className="icon" title={state?.loading ? 'Stop loading' : 'Reload page'} aria-label={state?.loading ? 'Stop loading' : 'Reload page'}
        disabled={!state} onClick={() => action(state?.loading ? 'stop' : 'reload')}>{state?.loading ? <X size={16} /> : <RotateCw size={15} />}</button>
      <form onSubmit={event => { event.preventDefault(); if (value.trim()) void navigate(value) }}>
        {state?.url.startsWith('https:') ? <LockKeyhole size={14} /> : <Search size={15} />}
        <input id="browser-address" aria-label="Browser address and search" placeholder="Search or enter a web address"
          ref={address} value={value} onChange={event => setValue(event.target.value)} onFocus={event => event.target.select()} />
      </form>
      <button className="icon" title="Bookmark page" aria-label="Bookmark page" disabled={!state?.url || privateMode}
        onClick={() => { if (state) void request('browser:bookmark', { url: state.url, title: state.title }).then(refreshHistory).catch(err => setError(message(err))) }}><Star size={16} /></button>
      <button className="icon" title="Find in page" aria-label="Find in page" disabled={!state} onClick={() => setShowFind(!showFind)}><Search size={15} /></button>
      <button className="icon" title="Attach selected page text to BEA chat" aria-label="Attach selected page text to BEA chat"
        disabled={!state?.url} onClick={() => void request('browser:selection', tab.id)
          .then(result => share(`${result.url}\n\n${result.text}`)).catch(err => setError(message(err)))}><MessageSquare size={15} /></button>
      <button className="icon external-web" title="Open in external browser" aria-label="Open in external browser" disabled={!state} onClick={() => action('external')}><ExternalLink size={15} /></button>
    </div>
    {showFind && <form className="pane-bar find-bar" onSubmit={event => {
      event.preventDefault()
      const query = String(new FormData(event.currentTarget).get('find') ?? '').trim()
      if (query) void request('browser:find', { id: tab.id, query }).catch(err => setError(message(err)))
    }}>
      <input autoFocus name="find" placeholder="Find in page" aria-label="Find text" maxLength={256} />
      <button className="button">Find</button>
      <button className="icon" type="button" aria-label="Close find" onClick={() => { setShowFind(false); action('stopFind') }}><X size={15} /></button>
      <div className="spacer" />
      <button className="button" type="button" aria-label="Zoom out" onClick={() => action('zoomOut')}>−</button>
      <button className="button" type="button" aria-label="Zoom in" onClick={() => action('zoomIn')}>+</button>
    </form>}
    {error && <div className="inline-error" role="alert">{error}</div>}
    <div className="web-surface" ref={pane}>
      {(!state || state.error) && <div className="browser-empty">
        <Globe2 size={32} />
        <h2>{state?.error ? 'Page unavailable' : privateMode ? 'Private tab' : 'Browse the web'}</h2>
        <p>{state?.error ?? 'Use the address bar to open a website or search.'}</p>
        {state?.error && <button className="button" onClick={() => void navigate(state.url || value)}>Try again</button>}
      </div>}
    </div>
  </div>
}
