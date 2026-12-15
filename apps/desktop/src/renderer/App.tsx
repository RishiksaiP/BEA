import { lazy, Suspense, useEffect, useRef, useState } from 'react'
import { Activity, Bookmark, Box, ChevronRight, Code2, Database, Folder, FolderOpen, Globe2,
  History, LayoutPanelLeft, ListTree, MessageSquare, PanelLeftClose,
  Plus, Search, Settings, ShieldCheck, SplitSquareHorizontal, Wrench, X } from 'lucide-react'
import { TITLEBAR_HEIGHT, ADDRESS_BAR_HEIGHT, type BrowserState, type Conversation, type DesktopEvents,
  type EngagementSummary, type Layout, type Rail, type Replies, type Section, type Tab } from '../shared'
import Assistant, { Brand, TaskEvents } from './Assistant'
import BrowserPane from './BrowserPane'
import ProjectTree from './ProjectTree'
import { api, basename, message, request } from './api'

const Editor = lazy(() => import('./Editor'))
const Terminal = lazy(() => import('./Terminal'))
type Event = DesktopEvents['job:event']
type WaitState = { id: string; kind: 'chat' | 'task'; seq: number; answer: string; conversation?: Conversation }

const sections = [
  ['Chat', MessageSquare], ['Code', Code2], ['Browser', Globe2], ['Files', Folder],
  ['Projects', Box], ['Tools', Wrench], ['Activity', Activity], ['Memory', Database],
] as const
const icons = { browser: Globe2, code: Code2, chat: MessageSquare }
const tabSection = { browser: 'Browser', code: 'Code', chat: 'Chat' } as const
const editorPath = 'src/bea/core/agent.py'
const makeTab = (kind: Tab['kind'], title: string, fields: Partial<Tab> = {}): Tab =>
  ({ id: crypto.randomUUID(), kind, title, ...fields })
const emptyConversation = (id: string): Conversation => ({ id, title: 'New conversation', messages: [] })
const defaultHistory = { history: [], bookmarks: [] } as Replies['browser:history']
const railToggle: Record<Rail, { next: Rail; label: string }> = {
  expanded: { next: 'compact', label: 'Compact navigation rail' },
  compact: { next: 'hidden', label: 'Hide navigation rail' },
  hidden: { next: 'expanded', label: 'Show navigation rail' },
}
const blankLayout = (): Layout => ({
  tabs: [], active: null, split: null, side: true, assistant: true, terminal: true,
  rail: 'compact', browserSide: false, chatSide: true, browserAssistant: false, browserTerminal: false,
  browserSidebarWidth: 227,
  conversation: crypto.randomUUID(), sidebarWidth: 227, assistantWidth: 346,
  terminalHeight: 172, artwork: true, wrap: false, minimap: false, engine: 'duckduckgo',
})

function Splitter({ label, direction, value, min, max, onChange }: {
  label: string; direction: 'left' | 'right' | 'up'; value: number; min: number; max: number; onChange: (value: number) => void
}) {
  const vertical = direction !== 'up'
  return <div className={vertical ? 'splitter vertical' : 'splitter horizontal'} tabIndex={0}
    role="separator" aria-label={label} aria-orientation={vertical ? 'vertical' : 'horizontal'}
    aria-valuenow={value} aria-valuemin={min} aria-valuemax={max}
    onKeyDown={event => {
      if (['ArrowUp', 'ArrowDown', 'ArrowLeft', 'ArrowRight'].includes(event.key)) {
        event.preventDefault()
        const delta = event.key === 'ArrowRight' || event.key === 'ArrowUp' ? 12 : -12
        onChange(Math.max(min, Math.min(max, value + (direction === 'right' ? -delta : delta))))
      }
    }}
    onPointerDown={event => {
      const element = event.currentTarget
      const start = vertical ? event.clientX : event.clientY
      element.setPointerCapture(event.pointerId)
      const drag = (move: PointerEvent) => {
        const current = vertical ? move.clientX : move.clientY
        onChange(Math.max(min, Math.min(max, value + (current - start) * (direction === 'left' ? 1 : -1))))
      }
      const done = () => { element.removeEventListener('pointermove', drag); element.removeEventListener('lostpointercapture', done) }
      element.addEventListener('pointermove', drag)
      element.addEventListener('lostpointercapture', done)
    }} />
}

function persistable(value: Layout, privateIds: Set<string>): Layout {
  const tabs = value.tabs.filter(tab => !privateIds.has(tab.id))
  const active = tabs.find(tab => tab.id === value.active) ?? tabs.at(-1)
  const privateBrowser = value.active && privateIds.has(value.active) && value.section === 'Browser'
  return {
    ...value, tabs, active: active?.id ?? null,
    section: privateBrowser ? (active ? tabSection[active.kind] : 'Code') : value.section,
    split: tabs.some(tab => tab.id === value.split) ? value.split : null,
  }
}

export default function App() {
  const [layout, setLayout] = useState(blankLayout)
  const [root, setRoot] = useState<string | null>(null)
  const [loaded, setLoaded] = useState(false)
  const [recent, setRecent] = useState<string[]>([])
  const [conversations, setConversations] = useState<Conversation[]>([])
  const [draft, setDraft] = useState('')
  const [attachment, setAttachment] = useState('')
  const [privateIds, setPrivateIds] = useState(new Set<string>())
  const [browserStates, setBrowserStates] = useState<Record<string, BrowserState>>({})
  const [history, setHistory] = useState(defaultHistory)
  const [download, setDownload] = useState<DesktopEvents['browser:download'] | null>(null)
  const [changes, setChanges] = useState<Record<string, string>>({})
  const [branch, setBranch] = useState<string | null>(null)
  const [jump, setJump] = useState<{ path: string; line: number }>()
  const [dirty, setDirty] = useState(new Set<string>())
  const [cursor, setCursor] = useState({ line: 1, column: 1 })
  const [model, setModel] = useState('')
  const [busy, setBusy] = useState<WaitState['kind'] | null>(null)
  const [events, setEvents] = useState<Event[]>([])
  const [error, setError] = useState('')
  const [chatError, setChatError] = useState('')
  const [manifest, setManifest] = useState<EngagementSummary | null>(null)
  const [runs, setRuns] = useState<Replies['task:history']>([])
  const [memory, setMemory] = useState<string[] | null>(null)
  const [research, setResearch] = useState<Replies['research:fetch'] | null>(null)
  const [fetching, setFetching] = useState(false)
  const [findSignal, setFindSignal] = useState(0)
  const [chatSearch, setChatSearch] = useState('')
  const [rename, setRename] = useState<{ id: string; title: string } | null>(null)

  const waiting = useRef<WaitState | null>(null)
  const closed = useRef<Tab[]>([])
  const moving = useRef<string | null>(null)
  const onError = (reason: unknown) => setError(message(reason))
  const update = (patch: Partial<Layout>) => setLayout(previous => ({ ...previous, ...patch }))
  const active = layout.tabs.find(tab => tab.id === layout.active)
  const section = layout.section ?? (active ? tabSection[active.kind] : 'Code')
  const setSection = (section: Section) => update({ section })
  const split = layout.tabs.find(tab => tab.id === layout.split && tab.id !== active?.id)
  const conversation = conversations.find(item => item.id === layout.conversation) ?? emptyConversation(layout.conversation)
  const coding = section === 'Code' || section === 'Files'
  const browsing = section === 'Browser'
  const full = section === 'Chat'
  const tabWorkspace = coding || browsing || full
  const currentSidebar = browsing ? 'browserSide' : full ? 'chatSide' : 'side'
  const currentAssistant = browsing ? 'browserAssistant' : 'assistant'
  const currentTerminal = browsing ? 'browserTerminal' : 'terminal'
  const currentSidebarWidth = browsing ? 'browserSidebarWidth' : 'sidebarWidth'
  const showSide = layout[currentSidebar]
  const showAssistant = !full && layout[currentAssistant]
  const showTerminal = !full && layout[currentTerminal]
  const canSplit = Boolean(tabWorkspace && active && active.kind !== 'chat'
    && layout.tabs.some(tab => tab.id !== active.id && tab.kind !== 'chat'
      && !(tab.kind === 'browser' && active.kind === 'browser')))

  function refreshGit() {
    void request('git:status', null).then(setChanges).catch(() => setChanges({}))
    void request('git:branch', null).then(setBranch).catch(() => setBranch(null))
  }
  function refreshHistory() {
    void request('browser:history', null).then(setHistory).catch(onError)
  }
  function loadRuns() {
    void request('task:history', null).then(setRuns).catch(onError)
  }
  function storeConversation(value: Conversation, persist: boolean) {
    setConversations(previous => [value, ...previous.filter(item => item.id !== value.id)].slice(0, 50))
    if (persist) void request('chat:save', value).catch(reason => setChatError(message(reason)))
  }

  async function restore() {
    const result = await request('state:load', null)
    const saved = result.layout ?? blankLayout()
    if (!result.layout) {
      if (result.root && await request('files:read', editorPath).then(() => true, () => false)) {
        const starter = makeTab('code', 'agent.py', { path: editorPath })
        saved.tabs = [starter, makeTab('chat', 'BEA Chat')]
        saved.active = starter.id
      } else {
        const start = makeTab('chat', 'BEA Chat')
        saved.tabs = [start]
        saved.active = start.id
      }
    }
    setRoot(result.root)
    setRecent(result.recent)
    setLayout(saved)
    setConversations(await request('chat:list', null))
    setLoaded(true)
    refreshGit()
    refreshHistory()
  }

  useEffect(() => { void restore().catch(reason => { onError(reason); setLoaded(true) }) }, [])
  useEffect(() => { void request('editor:dirty', dirty.size > 0).catch(onError) }, [dirty.size])
  const visibleBrowser = browsing && active ? browserStates[active.id] : undefined
  useEffect(() => {
    if (browsing && showSide && !visibleBrowser?.loading) refreshHistory()
  }, [browsing, showSide, visibleBrowser?.url, visibleBrowser?.loading])
  useEffect(() => {
    if (!loaded) return
    const timer = setTimeout(() => {
      void request('state:save', persistable(layout, privateIds)).catch(onError)
    }, 200)
    return () => clearTimeout(timer)
  }, [layout, privateIds, loaded])
  useEffect(() => {
    const receive = api.on('browser:state', state => {
      setBrowserStates(previous => ({ ...previous, [state.id]: state }))
      if (state.url && !state.private && !state.error) {
        setLayout(previous => {
          const browserTab = previous.tabs.find(tab => tab.id === state.id)
          if (!browserTab || (browserTab.url === state.url && browserTab.title === state.title)) return previous
          const title = state.title || new URL(state.url).hostname
          return { ...previous, tabs: previous.tabs.map(tab => tab.id === state.id ? { ...tab, title, url: state.url } : tab) }
        })
      }
    })
    const popup = api.on('browser:popup', data => addBrowser(data.url, data.private))
    const downloadEvent = api.on('browser:download', setDownload)
    const job = api.on('job:event', event => {
      const running = waiting.current
      if (!running || running.id !== event.id || event.seq <= running.seq) return
      running.seq = event.seq
      if (event.kind === 'model') setModel(`${event.model} · ${event.quantization}`)
      if (running.kind === 'task') {
        setEvents(previous => [...previous, event])
        if (event.kind === 'step') refreshGit()
      }
      if (event.kind === 'delta' && running.conversation) {
        running.answer = (running.answer + event.text).slice(0, 64_000)
        storeConversation({ ...running.conversation, messages: [...running.conversation.messages,
          { role: 'assistant', content: running.answer },
        ] }, false)
      }
      if (event.kind === 'error' || event.kind === 'done') {
        if (event.kind === 'error') setChatError(event.detail)
        if (running.conversation) {
          const answer = running.answer
          storeConversation({
            ...running.conversation, messages: answer ? [...running.conversation.messages,
              { role: 'assistant', content: answer }] : running.conversation.messages,
          }, true)
        }
        if (running.kind === 'task') loadRuns()
        waiting.current = null
        setBusy(null)
      }
    })
    window.addEventListener('focus', refreshGit)
    return () => { receive(); popup(); downloadEvent(); job(); window.removeEventListener('focus', refreshGit) }
  }, [])

  function select(tab: Tab) {
    setError('')
    setLayout(previous => {
      if (tab.id === previous.split) return { ...previous, active: tab.id, split: previous.active }
      return {
        ...previous, active: tab.id,
        split: tab.kind === 'chat'
          || (tab.kind === 'browser' && previous.tabs.some(item => item.id === previous.split && item.kind === 'browser'))
          ? null : previous.split,
      }
    })
    setSection(tabSection[tab.kind])
  }

  function append(tab: Tab) {
    setLayout(previous => {
      if (previous.tabs.length >= 40) return previous
      return { ...previous, tabs: [...previous.tabs, tab], active: tab.id,
        split: tab.kind === 'chat' || previous.tabs.find(item => item.id === previous.split)?.kind === 'browser'
          && tab.kind === 'browser' ? null : previous.split }
    })
    setSection(tabSection[tab.kind])
  }

  function openFile(path: string, line?: number) {
    setError('')
    setJump(line ? { path, line } : undefined)
    const existing = layout.tabs.find(tab => tab.kind === 'code' && tab.path === path)
    if (existing) select(existing)
    else append(makeTab('code', basename(path), { path }))
  }

  function addBrowser(url?: string, privateMode = false) {
    const tab = makeTab('browser', privateMode ? 'Private tab' : 'New tab', url ? { url } : {})
    if (privateMode) setPrivateIds(previous => new Set(previous).add(tab.id))
    append(tab)
    setTimeout(() => document.getElementById('browser-address')?.focus(), 40)
  }

  function openChat() {
    const tab = layout.tabs.find(tab => tab.kind === 'chat')
    if (tab) select(tab)
    else append(makeTab('chat', 'BEA Chat'))
  }

  function closeTab(tab: Tab) {
    if (tab.kind === 'code' && tab.path && dirty.has(tab.path)) {
      if (!window.confirm(`Discard unsaved changes to ${tab.title}?`)) return
      const file = tab.path
      setDirty(previous => { const next = new Set(previous); next.delete(file); return next })
      if (root) void import('./Editor').then(editor => editor.discardDocument(root, file))
    }
    if (tab.kind === 'browser') {
      void request('browser:close', tab.id).catch(onError)
      setBrowserStates(previous => Object.fromEntries(Object.entries(previous).filter(([id]) => id !== tab.id)))
    }
    if (!privateIds.has(tab.id)) closed.current = [tab, ...closed.current].slice(0, 16)
    const index = layout.tabs.indexOf(tab)
    const tabs = layout.tabs.filter(item => item.id !== tab.id)
    const next = layout.active === tab.id ? tabs[Math.min(index, tabs.length - 1)] : active
    update({ tabs, active: next?.id ?? null, split: layout.split === tab.id || layout.split === next?.id ? null : layout.split })
    if (next) setSection(tabSection[next.kind])
  }

  function switchSection(item: Section) {
    setError('')
    if (item === 'Chat') openChat()
    else if (item === 'Browser') {
      const tab = layout.tabs.find(tab => tab.kind === 'browser')
      if (tab) select(tab)
      else addBrowser()
      refreshHistory()
    } else if (item === 'Code' || item === 'Files') {
      const tab = layout.tabs.find(tab => tab.kind === 'code')
      if (tab) select(tab)
      setSection(item)
      if (item === 'Files') update({ side: true })
    } else {
      setSection(item)
      if (item === 'Activity') loadRuns()
    }
  }

  async function switchProject(target?: string) {
    if (dirty.size && !window.confirm('Switch projects and discard unsaved changes?')) return
    if (busy) { setError('Stop the running BEA request before switching projects.'); return }
    try {
      await request('state:save', persistable(layout, privateIds))
      const result = target ? await request('project:open', target) : await request('project:pick', null)
      if (!result || result === root) return
      setLoaded(false)
      if (root && dirty.size) {
        const editor = await import('./Editor')
        for (const file of dirty) editor.discardDocument(root, file)
      }
      setDirty(new Set()); setEvents([]); setManifest(null); setMemory(null); setPrivateIds(new Set())
      setBrowserStates({}); setDraft(''); setAttachment(''); setChatError(''); closed.current = []
      await restore()
    } catch (reason) { onError(reason); setLoaded(true) }
  }

  function startChat() {
    if (waiting.current || !draft.trim()) return
    const text = [draft.trim(), ...(attachment ? [`Selected source excerpt:\n\n\`\`\`\n${attachment}\n\`\`\``] : [])].join('\n\n')
    if (text.length > 10000) { setChatError('The message and its excerpt exceed 10,000 characters.'); return }
    const id = crypto.randomUUID()
    const saved: Conversation = {
      ...conversation,
      title: conversation.messages.length ? conversation.title : draft.trim().split('\n')[0]!.slice(0, 70),
      messages: [...conversation.messages.slice(-38), { role: 'user', content: text }],
    }
    waiting.current = { id, kind: 'chat', seq: 0, conversation: saved, answer: '' }
    setBusy('chat')
    storeConversation(saved, true)
    storeConversation({ ...saved, messages: [...saved.messages, { role: 'assistant', content: '' }] }, false)
    setDraft(''); setAttachment(''); setChatError('')
    void request('chat:send', { id, messages: saved.messages }).catch(reason => {
      waiting.current = null; setBusy(null); setChatError(message(reason)); storeConversation(saved, false)
    })
  }

  async function chooseManifest() {
    try {
      const result = await request('task:pick', null)
      if (result) { setManifest(result); setMemory(null); setChatError('') }
    } catch (reason) { setChatError(message(reason)); if (section === 'Memory') onError(reason) }
  }

  function startTask(command: number, approvals: string[]) {
    if (waiting.current || !manifest) return
    const id = crypto.randomUUID()
    waiting.current = { id, kind: 'task', seq: 0, answer: '' }
    setEvents([]); setBusy('task'); setChatError('')
    void request('task:run', { id, token: manifest.token, description: draft, command, approvals }).then(() => setDraft(''))
      .catch(reason => { waiting.current = null; setBusy(null); setChatError(message(reason)) })
  }

  function newConversation() {
    if (busy) return
    update({ conversation: crypto.randomUUID() })
    setDraft(''); setAttachment(''); setChatError('')
    openChat()
  }

  function openSplit() {
    const other = layout.tabs.find(tab => tab.id !== active?.id && tab.kind !== 'chat'
      && !(tab.kind === 'browser' && active?.kind === 'browser'))
    update({ split: layout.split ? null : other?.id ?? null })
  }

  function cycleRail() {
    setLayout(previous => ({ ...previous, rail: railToggle[previous.rail].next }))
  }

  function toggleBrowserSidebar(restoreFocus = false) {
    setLayout(previous => ({ ...previous, browserSide: !previous.browserSide }))
    if (restoreFocus) requestAnimationFrame(() => document.getElementById('browser-sidebar-toggle')?.focus())
  }

  async function openLayoutMenu(button: HTMLButtonElement) {
    const bounds = button.getBoundingClientRect()
    try {
      const choice = await request('window:layout', {
        x: Math.round(bounds.left), y: Math.round(bounds.bottom),
        section, rail: layout.rail, sidebar: showSide, assistant: showAssistant, terminal: showTerminal,
        split: Boolean(layout.split), canSplit, status: busy === 'chat' ? 'Chat running' : busy ? 'Task running' : 'Ready',
        model, cursor: coding && active?.path ? `Line ${cursor.line}, column ${cursor.column}` : '',
      })
      if (!choice) return
      if ('section' in choice) switchSection(choice.section)
      else if ('rail' in choice) update({ rail: choice.rail })
      else if (choice.panel === 'sidebar') update({ [currentSidebar]: !showSide })
      else if (choice.panel === 'assistant') update({ [currentAssistant]: !showAssistant })
      else if (choice.panel === 'terminal') update({ [currentTerminal]: !showTerminal })
      else openSplit()
    } catch (reason) { onError(reason) }
  }

  function shortcut(action: DesktopEvents['shortcut']) {
    if (action === 'address') {
      if (section !== 'Browser') switchSection('Browser')
      setTimeout(() => document.getElementById('browser-address')?.focus(), 45)
    } else if (action === 'newTab') addBrowser()
    else if (action === 'closeTab' && active) closeTab(active)
    else if (action === 'restoreTab') {
      const tab = closed.current.shift()
      if (tab) append(tab)
    } else if (action === 'find' && section === 'Browser') setFindSignal(signal => signal + 1)
    else if (action === 'cycleRail') cycleRail()
    else if (action === 'browserSidebar' && browsing) toggleBrowserSidebar()
    else if (action === 'nextTab' && layout.tabs.length) {
      const next = layout.tabs[(layout.tabs.findIndex(tab => tab.id === layout.active) + 1) % layout.tabs.length]
      if (next) select(next)
    }
  }

  useEffect(() => {
    const detach = api.on('shortcut', shortcut)
    const keys = (event: KeyboardEvent) => {
      if (!event.ctrlKey) return
      const key = event.key.toLowerCase()
      if (event.altKey && event.shiftKey && (key === 'n' || key === 'b' && browsing)) {
        event.preventDefault()
        if (!event.repeat) shortcut(key === 'n' ? 'cycleRail' : 'browserSidebar')
        return
      }
      if (event.altKey) return
      if (key === 'p') {
        event.preventDefault(); switchSection('Code'); update({ side: true })
        setTimeout(() => document.getElementById('project-search')?.focus(), 35)
        return
      }
      if (key === '`' && !full) { event.preventDefault(); update({ [currentTerminal]: !showTerminal }); return }
      const action = key === 'l' ? 'address' : key === 't' ? (event.shiftKey ? 'restoreTab' : 'newTab')
        : key === 'w' ? 'closeTab' : key === 'tab' ? 'nextTab' : key === 'f' && section === 'Browser' ? 'find' : null
      if (action) { event.preventDefault(); shortcut(action) }
    }
    window.addEventListener('keydown', keys)
    return () => { detach(); window.removeEventListener('keydown', keys) }
  }, [layout, section, dirty, privateIds, active])

  const assistantProps = {
    conversation, draft, setDraft, attachment, setAttachment, busy, taskEvents: events,
    error: chatError, model, engagement: manifest, sendChat: startChat, runTask: startTask,
    stop: () => { if (waiting.current) void request('job:stop', waiting.current.id).catch(onError) },
    pickEngagement: () => void chooseManifest(), openFile, openURL: (url: string) => addBrowser(url),
    expand: openChat, close: () => update({ [currentAssistant]: false }),
  }

  function renderTab(tab: Tab, secondary = false) {
    if (tab.kind === 'code' && root && tab.path) return <Suspense fallback={<div className="pane-empty">Opening editor…</div>}>
      <Editor key={tab.id} root={root} file={tab.path} wrap={layout.wrap} minimap={layout.minimap} branch={secondary ? null : branch}
        jump={jump?.path === tab.path ? jump : undefined} refresh={events.filter(event => event.kind === 'step').length}
        onDirty={(path, value) => setDirty(previous => {
          if (previous.has(path) === value) return previous
          const next = new Set(previous); if (value) next.add(path); else next.delete(path); return next
        })}
        onSaved={refreshGit} onCursor={(line, column) => setCursor({ line, column })}
        onExplain={text => { setAttachment(text); setDraft('Explain this code.'); update({ [currentAssistant]: true }) }} />
    </Suspense>
    if (tab.kind === 'browser') return <BrowserPane key={tab.id} tab={tab}
      state={browserStates[tab.id]} privateMode={privateIds.has(tab.id)}
      engine={layout.engine} findSignal={findSignal}
      sidebar={browsing ? { visible: showSide, toggle: toggleBrowserSidebar } : undefined}
      refreshHistory={refreshHistory} share={text => {
        setAttachment(text); setDraft('Summarize the selected page text.'); update({ [currentAssistant]: true })
      }} />
    if (tab.kind === 'chat' && !secondary) return <Assistant {...assistantProps} full />
    return <div className="pane-empty">Open a source file to continue.</div>
  }

  function content() {
    if (!loaded) return <div className="pane-empty">Opening workspace…</div>
    if (section === 'Projects') return <div className="section-content">
      <h1>Projects</h1><button className="button primary" onClick={() => void switchProject()}><FolderOpen size={17} /> Open folder</button>
      <h2>Recent projects</h2>
      {recent.map(path => <button className="list-button project-row" key={path} onClick={() => void switchProject(path)}><Folder size={18} />
        <span><strong>{basename(path)}</strong><small>{path}</small></span><ChevronRight size={15} /></button>)}
    </div>
    if (section === 'Tools') return <div className="section-content">
      <h1>Research</h1>
      <p className="muted">Retrieve one public HTTPS document through BEA’s evidence collector.</p>
      <form className="row-form" onSubmit={event => {
        event.preventDefault()
        const url = String(new FormData(event.currentTarget).get('url') ?? '')
        setFetching(true); setError(''); setResearch(null)
        void request('research:fetch', { url }).then(setResearch).catch(onError).finally(() => setFetching(false))
      }}>
        <input name="url" type="url" required maxLength={2048} placeholder="https://docs.python.org/…" aria-label="Approved research URL" />
        <button className="button primary" disabled={fetching}>{fetching ? 'Retrieving…' : 'Retrieve source'}</button>
      </form>
      {research && <div className="research-result"><h2>{research.title || basename(research.source_url)}</h2>
        <button className="list-button" onClick={() => addBrowser(research.source_url)}><Globe2 size={16} />{research.source_url}</button>
        <p className="muted mono-text">SHA-256 {research.sha256}</p>
        <p className="muted">{new Date(research.retrieved_at).toLocaleString()}</p>
        <pre>{research.text}</pre>
        <button className="button" onClick={() => {
          setAttachment(`${research.source_url}\n\n${research.text.slice(0, 4200)}`)
          setDraft('Summarize this source.'); update({ assistant: true })
        }}>Attach excerpt to chat</button>
      </div>}
    </div>
    if (section === 'Activity') return <div className="section-content">
      <h1>Activity</h1>
      {!!events.length && <TaskEvents events={events} openFile={openFile} />}
      <div className="section-heading"><h2>Managed runs</h2><button className="button" onClick={loadRuns}>Refresh</button></div>
      {!runs.length && <p className="muted">No managed runs to display.</p>}
      {runs.map(run => <div className="run-row" key={run.task_id}><Activity size={16} />
        <span>{run.engagement}<small>{run.task_id.slice(0, 8)} · {run.steps} actions</small></span>
        <span className="status-tag">{run.status.replaceAll('_', ' ')}</span></div>)}
    </div>
    if (section === 'Memory') return <div className="section-content">
      <h1>Memory</h1>
      <p className="muted">Search verified experience within an engagement.</p>
      <button className="button" onClick={() => void chooseManifest()}><ShieldCheck size={16} />{manifest?.name ?? 'Choose engagement'}</button>
      {manifest && <form className="row-form" onSubmit={event => {
        event.preventDefault()
        const query = String(new FormData(event.currentTarget).get('query') ?? '')
        void request('memory:recall', { token: manifest.token, query }).then(setMemory).catch(onError)
      }}>
        <input name="query" required maxLength={256} placeholder="Search verified experience" aria-label="Search memory" />
        <button className="button primary">Search</button>
      </form>}
      {memory && (memory.length ? memory.map((value, index) => <pre className="memory-entry" key={index}>{value}</pre>)
        : <p className="muted">No matching verified experience.</p>)}
    </div>
    if (section === 'Settings') return <div className="section-content settings-content">
      <h1>Settings</h1>
      <h2>Appearance</h2>
      <label className="check-field"><input type="checkbox" checked={layout.artwork} onChange={event => update({ artwork: event.target.checked })} />Nighttime artwork</label>
      <h2>Editor</h2>
      <label className="check-field"><input type="checkbox" checked={layout.wrap} onChange={event => update({ wrap: event.target.checked })} />Word wrap</label>
      <label className="check-field"><input type="checkbox" checked={layout.minimap} onChange={event => update({ minimap: event.target.checked })} />Minimap</label>
      <h2>Browser</h2>
      <label className="stack-field">Search engine
        <select value={layout.engine} onChange={event => update({ engine: event.target.value as Layout['engine'] })}>
          <option value="duckduckgo">DuckDuckGo</option><option value="brave">Brave Search</option><option value="google">Google</option>
        </select></label>
      <button className="button" onClick={() => {
        if (!window.confirm('Clear browser history, cookies and site data? This signs you out of websites.')) return
        void request('browser:clear', null).then(() => { setBrowserStates({}); refreshHistory() }).catch(onError)
      }}>Clear history and site data</button>
      <h2>Local inference</h2><p className="muted">{model || 'Send a message to check the configured BEA model.'}</p>
    </div>
    if (full) return <Assistant {...assistantProps} full />
    const primary = active?.kind !== 'chat' && (coding ? active?.kind === 'code' : active?.kind === 'browser') ? active : undefined
    return <div className={`workspace-split ${split && primary ? 'has-split' : ''}`}>
      {primary ? renderTab(primary) : <div className="pane-empty"><Code2 size={25} />
        <h2>Open a file</h2><p>Choose source from the project explorer.</p>
        {!root && <button className="button" onClick={() => void switchProject()}>Open project</button>}</div>}
      {split && primary && renderTab(split, true)}
    </div>
  }

  const tabDrag = (target: string) => {
    const movingId = moving.current
    if (!movingId || movingId === target) return
    const tabs = [...layout.tabs]
    const from = tabs.findIndex(tab => tab.id === movingId)
    const to = tabs.findIndex(tab => tab.id === target)
    if (from < 0 || to < 0) return
    const [removed] = tabs.splice(from, 1)
    if (removed) tabs.splice(to, 0, removed)
    update({ tabs })
  }

  return <div className={`desktop ${layout.artwork ? 'with-art' : ''}`} data-ready={loaded} style={{
    '--titlebar-height': `${TITLEBAR_HEIGHT}px`, '--address-height': `${ADDRESS_BAR_HEIGHT}px`,
    '--sidebar-width': `${layout[currentSidebarWidth]}px`, '--assistant-width': `${layout.assistantWidth}px`,
    '--terminal-height': `${layout.terminalHeight}px`,
  } as React.CSSProperties}>
    <header className="titlebar">
      <div className="brand"><Brand symbolOnly /></div>
      {loaded && <>
      <div className="tabs" role="tablist" aria-label="Workspace tabs">
        {layout.tabs.map(tab => {
          const Icon = icons[tab.kind]
          const current = tab.id === layout.active && tabWorkspace
          return <div className={`tab ${tab.kind} ${current ? 'active' : ''}`} key={tab.id} draggable
            onDragStart={() => { moving.current = tab.id }} onDragEnd={() => { moving.current = null }}
            onDragOver={event => event.preventDefault()} onDrop={() => tabDrag(tab.id)}>
            <button role="tab" aria-selected={current} className="tab-label" title={tab.path ?? tab.title}
              onClick={() => select(tab)} onContextMenu={event => {
                event.preventDefault(); update({ tabs: layout.tabs.map(item => item.id === tab.id ? { ...item, pinned: !item.pinned } : item) })
              }}><Icon size={15} /><span>{tab.title}</span>{tab.path && dirty.has(tab.path) && <i className="dirty-dot" />}</button>
            {tab.pinned ? <button className="tab-close" title="Unpin tab" aria-label={`Unpin ${tab.title}`} onClick={() => update({
              tabs: layout.tabs.map(item => item.id === tab.id ? { ...item, pinned: false } : item),
            })}><Bookmark size={13} /></button>
              : <button className="tab-close" aria-label={`Close ${tab.title}`} onClick={() => closeTab(tab)}><X size={14} /></button>}
          </div>
        })}
      </div>
      <button className="icon title-button" title="New browser tab (Ctrl+T)" aria-label="New browser tab" onClick={() => addBrowser()}><Plus size={19} /></button>
      <div className="title-spacer" />
      <button className="icon title-button" aria-label="Search project files" title="Search files (Ctrl+P)" onClick={() => {
        switchSection('Code'); update({ side: true }); setTimeout(() => document.getElementById('project-search')?.focus(), 35)
      }}><Search size={17} /></button>
      <button className="icon title-button layout-button" aria-label="Toggle split workspace" title="Toggle split workspace" onClick={openSplit}
        disabled={!canSplit}>
        <SplitSquareHorizontal size={17} /></button>
      <button className="icon title-button" aria-label={railToggle[layout.rail].label}
        title={`${railToggle[layout.rail].label} (Ctrl+Alt+Shift+N)`}
        aria-keyshortcuts="Control+Alt+Shift+N" onClick={cycleRail}><ListTree size={16} /></button>
      <button className="icon title-button layout-menu-button" aria-label="Workspace layout and diagnostics"
        title="Workspace layout and diagnostics" aria-haspopup="menu" onClick={event => void openLayoutMenu(event.currentTarget)}>
        <LayoutPanelLeft size={17} /><i className={busy ? 'status-dot running' : 'status-dot'} />
      </button>
      </>}
    </header>
    {!loaded ? <div className="pane-empty">Opening workspace…</div> : <div className="workspace"
      data-mode={browsing ? 'browser' : full ? 'chat' : 'work'}
      data-rail={layout.rail} data-sidebar={showSide} data-assistant={showAssistant} data-terminal={showTerminal}>
      {layout.rail !== 'hidden' && <nav className="rail" aria-label="Workspace navigation">
        {sections.map(([item, Icon]) => <button className={section === item ? 'nav-button current' : 'nav-button'}
          key={item} aria-label={item} aria-current={section === item ? 'page' : undefined} title={item} onClick={() => switchSection(item)}>
          <Icon size={19} /><span>{item}</span>
        </button>)}
        <div className="rail-fill" />
        <button className={section === 'Settings' ? 'nav-button current' : 'nav-button'} aria-label="Settings" title="Settings"
          onClick={() => switchSection('Settings')}><Settings size={19} /><span>Settings</span></button>
      </nav>}
      {showSide && <><aside className="sidebar pane" id={browsing ? 'browser-library' : undefined}
        aria-label={browsing ? 'Browser library' : full ? 'Conversation history' : 'Project sidebar'}>
        {browsing ? <>
          <div className="project-heading"><Globe2 size={16} /><span>Browser</span><div className="spacer" />
            <button className="icon" aria-label="Collapse browser sidebar" title="Collapse browser sidebar"
              onClick={() => toggleBrowserSidebar(true)}><PanelLeftClose size={16} /></button>
          </div>
          <div className="library-actions"><button className="button" onClick={() => addBrowser()}>New tab</button><button className="button" onClick={() => addBrowser(undefined, true)}>Private tab</button></div>
          <div className="tree-scroll library">
            <h3><ListTree size={14} />Open tabs</h3>
            {layout.tabs.filter(tab => tab.kind === 'browser').map(tab => <button className={`list-button browser-list-tab ${tab.id === layout.active ? 'current' : ''}`}
              key={tab.id} onClick={() => select(tab)} title={tab.title} aria-current={tab.id === layout.active ? 'page' : undefined}>
              <Globe2 size={14} /><span>{tab.title}</span></button>)}
            <h3><Bookmark size={14} />Bookmarks</h3>
            {history.bookmarks.map(entry => <button className="list-button" key={entry.url} title={entry.url}
              onClick={() => addBrowser(entry.url)}><Globe2 size={14} /><span>{entry.title || entry.url}</span></button>)}
            <h3><History size={14} />History <button className="text-button" onClick={refreshHistory}>Refresh</button></h3>
            {history.history.slice(0, 24).map(entry => <button className="list-button" key={entry.url} title={entry.url}
              onClick={() => addBrowser(entry.url)}><Globe2 size={14} /><span>{entry.title || entry.url}</span></button>)}
            {download && <p className="muted download-status">{download.name} · {download.status}
              {download.total > 0 && ` · ${Math.floor(100 * download.received / download.total)}%`}</p>}
          </div>
        </> : full ? <>
          <div className="project-heading"><MessageSquare size={16} /><span>Conversations</span>
            <button className="icon" aria-label="New conversation" title="New conversation" onClick={newConversation}><Plus size={17} /></button></div>
          <label className="search-field"><Search size={15} /><input aria-label="Search conversations" placeholder="Search conversations…" value={chatSearch}
            onChange={event => setChatSearch(event.target.value)} /></label>
          <div className="tree-scroll library">
            {conversations.filter(value => [value.title, ...value.messages.map(item => item.content)].some(text =>
              text.toLowerCase().includes(chatSearch.toLowerCase()))).map(value =>
              rename?.id === value.id ? <form className="rename-conversation" key={value.id} onSubmit={event => {
                event.preventDefault()
                const title = rename.title.trim()
                if (title) { storeConversation({ ...value, title }, true); setRename(null) }
              }}>
                <input autoFocus maxLength={120} aria-label="Conversation name" value={rename.title}
                  onChange={event => setRename({ id: value.id, title: event.target.value })}
                  onKeyDown={event => { if (event.key === 'Escape') setRename(null) }} />
                <button className="text-button">Save</button>
              </form> : <div className={value.id === layout.conversation ? 'conversation-row current' : 'conversation-row'} key={value.id}>
                <button className="list-button" disabled={Boolean(busy)} onClick={() => {
                  update({ conversation: value.id }); setChatError(''); setDraft(''); setAttachment('')
                }}><MessageSquare size={14} /><span>{value.title}</span></button>
                <button className="text-button" title="Rename conversation" aria-label={`Rename ${value.title}`}
                  onClick={() => setRename({ id: value.id, title: value.title })}>Rename</button>
              </div>)}
          </div>
        </> : <ProjectTree key={root} root={root} active={active?.path} changes={changes}
          openFile={openFile} chooseProject={() => void switchProject()} />}
      </aside><Splitter label={browsing ? 'Resize browser sidebar' : full ? 'Resize conversation sidebar' : 'Resize project sidebar'}
        direction="left" value={layout[currentSidebarWidth]} min={170} max={440}
        onChange={value => update({ [currentSidebarWidth]: value })} /></>}
      <main className="work-area">
        <div className="main-pane pane">
          {error && <div className="inline-error global-error" role="alert">{error}<button className="icon" aria-label="Dismiss error" onClick={() => setError('')}><X size={15} /></button></div>}
          {content()}
        </div>
        {showTerminal && <Splitter label="Resize terminal drawer" direction="up" value={layout.terminalHeight} min={130} max={500}
          onChange={terminalHeight => update({ terminalHeight })} />}
        <Suspense fallback={null}><Terminal visible={showTerminal} onHide={() => update({ [currentTerminal]: false })} /></Suspense>
      </main>
      {showAssistant && <><Splitter label="Resize assistant panel" direction="right" value={layout.assistantWidth} min={260} max={600}
        onChange={assistantWidth => update({ assistantWidth })} /><aside className="assistant-pane pane"><Assistant {...assistantProps} full={false} /></aside></>}
    </div>}
  </div>
}
