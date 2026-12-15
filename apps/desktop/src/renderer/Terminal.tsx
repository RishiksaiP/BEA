import { useEffect, useRef, useState } from 'react'
import { Terminal as Xterm } from '@xterm/xterm'
import { FitAddon } from '@xterm/addon-fit'
import { CircleStop, Plus, Terminal as TerminalIcon, X } from 'lucide-react'
import '@xterm/xterm/css/xterm.css'
import { api, message, request } from './api'

export default function Terminal({ visible, onHide }: { visible: boolean; onHide: () => void }) {
  const surface = useRef<HTMLDivElement>(null)
  const terminal = useRef<Xterm | null>(null)
  const fit = useRef<FitAddon | null>(null)
  const [open, setOpen] = useState(false)
  const [error, setError] = useState('')

  useEffect(() => {
    if (!surface.current) return
    const widget = new Xterm({
      fontFamily: '"Cascadia Mono", Consolas, monospace', fontSize: 13, cursorBlink: true,
      scrollback: 3000, allowTransparency: true,
      theme: { background: '#07111d00', foreground: '#e3eafb', cursor: '#adbcff' },
    })
    const addon = new FitAddon()
    widget.loadAddon(addon)
    widget.open(surface.current)
    terminal.current = widget
    fit.current = addon
    const input = widget.onData(data => { void request('terminal:input', data).catch(err => setError(message(err))) })
    const output = api.on('terminal:output', data => widget.write(data))
    const exit = api.on('terminal:exit', code => {
      widget.writeln(`\r\nPowerShell exited (${code}).`)
      setOpen(false)
    })
    const observer = new ResizeObserver(() => {
      if (!surface.current?.clientWidth || !surface.current.clientHeight) return
      addon.fit()
      void request('terminal:resize', { cols: widget.cols, rows: widget.rows }).catch(err => setError(message(err)))
    })
    observer.observe(surface.current)
    return () => { observer.disconnect(); input.dispose(); output(); exit(); widget.dispose() }
  }, [])

  async function start() {
    if (open || !terminal.current) return
    const widget = terminal.current
    fit.current?.fit()
    setError('')
    setOpen(true)
    try {
      await request('terminal:open', { cols: widget.cols, rows: widget.rows })
      widget.focus()
    } catch (err) { setOpen(false); setError(message(err)) }
  }

  return <section className="terminal pane" hidden={!visible} aria-label="Terminal">
    <div className="pane-bar terminal-bar">
      <span className="terminal-tab"><TerminalIcon size={15} />Terminal</span>
      {open && <span className="muted shell-name">PowerShell</span>}
      <div className="spacer" />
      <button className="icon" title="Open PowerShell" aria-label="Open PowerShell" disabled={open} onClick={() => void start()}><Plus size={17} /></button>
      <button className="icon" title="End PowerShell" aria-label="End PowerShell" disabled={!open}
        onClick={() => void request('terminal:close', null).catch(err => setError(message(err)))}><CircleStop size={15} /></button>
      <button className="icon" title="Hide terminal" aria-label="Hide terminal" onClick={onHide}><X size={16} /></button>
    </div>
    {error && <p className="inline-error" role="alert">{error}</p>}
    <div className="terminal-body">
      {!open && <div className="terminal-start">
        <button className="button" onClick={() => void start()}><TerminalIcon size={15} /> Open PowerShell</button>
        <span className="muted">Runs in the open project.</span>
      </div>}
      <div className="terminal-screen" ref={surface} />
    </div>
  </section>
}
