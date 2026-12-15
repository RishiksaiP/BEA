import { useState } from 'react'
import { ArrowRight, Check, ChevronDown, CircleAlert, Code2, Expand, FileCode2,
  LoaderCircle, MessageSquare, PanelRightClose, ShieldCheck, Square, Workflow, X } from 'lucide-react'
import ReactMarkdown from 'react-markdown'
import type { Conversation, DesktopEvents, EngagementSummary } from '../shared'
import mark from './assets/bea-mark.png'
import wordmark from './assets/bea-wordmark.png'

export function Brand({ symbolOnly = false }: { symbolOnly?: boolean }) {
  return <span className="brand-logo" role="img" aria-label="BEA">
    <img className="brand-mark" src={mark} alt="" draggable={false} />
    {!symbolOnly && <img className="brand-wordmark" src={wordmark} alt="" draggable={false} />}
  </span>
}

type Event = DesktopEvents['job:event']
export function TaskEvents({ events, openFile }: { events: Event[]; openFile: (file: string) => void }) {
  const complete = events.filter(event => event.kind === 'step')
  const latest = events.at(-1)
  const creation = events.find(event => event.kind === 'created')
  const outcome = latest?.kind === 'done' ? latest.outcome.replaceAll('_', ' ')
    : latest?.kind === 'error' ? 'Failed' : 'Running'
  const shownFiles = [...new Set(complete.flatMap(event => event.files))]
  return <div className="task-feed">
    <div className="task-feed-title"><Workflow size={16} /><strong>Agent activity</strong><span className="spacer" />
      <span className="status-tag">{outcome}</span></div>
    {creation && <div className="muted task-id" title={creation.task}>Run {creation.task.slice(0, 8)}</div>}
    {complete.map(event => <details key={event.seq} className="tool-event">
      <summary>{event.success ? <Check className="positive" size={16} aria-label="Tool succeeded" />
        : <CircleAlert size={16} className="negative" aria-label="Tool failed" />}
        <span>{event.step}. {event.tool}</span>
        {event.verification && <small>{event.verification === 'failed' ? 'verifier failed' : event.verification.replaceAll('_', ' ')}</small>}
        <ChevronDown size={13} className="detail-arrow" /></summary>
      <pre>{event.detail || 'Tool returned no text output.'}</pre>
    </details>)}
    {latest?.kind === 'dispatch' && <div className="tool-pending"><LoaderCircle size={15} className="spin" />
      <span>{latest.step}. {latest.tool} {latest.detail}</span></div>}
    {latest?.kind === 'error' && <div className="inline-error" role="alert">{latest.detail}</div>}
    {latest?.kind === 'done' && latest.detail && <p className="task-id muted">{latest.detail}</p>}
    {!!shownFiles.length && <div className="observed-files">
      <h3>Observed files</h3>
      {shownFiles.map(file => <button key={file} className="list-button" onClick={() => openFile(file)}>
        <FileCode2 size={15} /><span>{file}</span></button>)}
    </div>}
  </div>
}

export default function Assistant({ full, conversation, draft, setDraft, attachment, setAttachment, busy,
  error, model, taskEvents, engagement, sendChat, runTask, stop, pickEngagement, openFile, expand, close,
  openURL }: {
  full: boolean; conversation: Conversation; draft: string; setDraft: (text: string) => void
  attachment: string; setAttachment: (text: string) => void; busy: 'chat' | 'task' | null
  error: string; model: string; taskEvents: Event[]; engagement: EngagementSummary | null
  sendChat: () => void; runTask: (command: number, approvals: string[]) => void; stop: () => void
  pickEngagement: () => void; openFile: (file: string) => void
  expand: () => void; close: () => void; openURL: (url: string) => void
}) {
  const [taskMode, setTaskMode] = useState(false)
  const [command, setCommand] = useState(0)
  const [approvals, setApprovals] = useState<string[]>([])
  const [scopeToken, setScopeToken] = useState('')
  const selectedApprovals = scopeToken === engagement?.token ? approvals : []
  const canSend = draft.trim().length > 0 && (!taskMode || Boolean(engagement?.commands[command]))
  const submit = () => {
    if (!canSend || busy) return
    if (taskMode) runTask(command, selectedApprovals)
    else sendChat()
  }
  return <div className={full ? 'assistant full-chat' : 'assistant side-chat'}>
    <div className="assistant-heading">
      <Brand />
      <div className="spacer" />
      {!full && <>
        <button className="icon" title="Open full chat" aria-label="Open full chat" onClick={expand}><Expand size={15} /></button>
        <button className="icon" title="Hide assistant" aria-label="Hide assistant" onClick={close}><PanelRightClose size={16} /></button>
      </>}
    </div>
    <div className="assistant-body">
      {!conversation.messages.length && !taskEvents.length && <div className="greeting">
        <h2>What are we working on?</h2>
        <p>Ask BEA about your code, or start a task in an approved project.</p>
      </div>}
      {conversation.messages.map((item, index) => <article key={index} className={`message ${item.role}`}>
        <header>{item.role === 'user' ? 'You' : 'BEA'}</header>
        {item.content ? <ReactMarkdown skipHtml components={{
          img: () => null,
          a: ({ href, children }) => href && /^https?:\/\//i.test(href)
            ? <a href={href} onClick={event => { event.preventDefault(); openURL(href) }}>{children}</a>
            : <span>{children}</span>,
          pre: ({ children }) => {
            const copy = (event: React.MouseEvent<HTMLButtonElement>) => {
              const code = event.currentTarget.parentElement?.querySelector('pre')
              if (code?.textContent) void navigator.clipboard.writeText(code.textContent)
            }
            return <div className="code-block"><button className="button copy-code" type="button" onClick={copy}>Copy</button><pre>{children}</pre></div>
          },
        }}>{item.content}</ReactMarkdown> : busy === 'chat' && <span className="model-loading"><LoaderCircle size={15} className="spin" />Waiting for the local model…</span>}
      </article>)}
      {!!taskEvents.length && <TaskEvents events={taskEvents} openFile={openFile} />}
      {error && <div className="inline-error" role="alert">{error}</div>}
    </div>
    <div className="composer-area">
      {taskMode && <div className="engagement">
        <button className="button" disabled={Boolean(busy)} onClick={pickEngagement}><ShieldCheck size={15} />
          {engagement ? engagement.name : 'Choose engagement'}
        </button>
        {engagement && <details open>
          <summary>Review scope</summary>
          <p className="mono-text">{engagement.workspace}</p>
          <p>{engagement.profile} · {engagement.maxSteps} actions · {engagement.tools.join(', ')}</p>
          <p>{engagement.writeFiles ? `Writes: ${engagement.writable?.join(', ') || 'manifest scope'}` : 'Read-only'}</p>
          {!!engagement.allowedCommands.length && <p>Allowed commands: {engagement.allowedCommands.map(argv => JSON.stringify(argv)).join(', ')}</p>}
          {!!engagement.documents.length && <p>Approved documents: {engagement.documents.join(', ')}</p>}
          <label className="stack-field">Verification command
            <select aria-label="Verification command" value={command} onChange={event => setCommand(Number(event.target.value))}>
              {engagement.commands.map((argv, index) => <option key={index} value={index}>{JSON.stringify(argv)}</option>)}
            </select>
          </label>
          {engagement.approvals.map(approval => <label className="check-field" key={approval}>
            <input type="checkbox" checked={selectedApprovals.includes(approval)} onChange={event => {
              setScopeToken(engagement.token)
              setApprovals(event.target.checked ? [...selectedApprovals, approval] : selectedApprovals.filter(value => value !== approval))
            }} />Approve {approval}
          </label>)}
        </details>}
      </div>}
      <form className="composer" onSubmit={event => { event.preventDefault(); submit() }}>
        {attachment && !taskMode && <div className="attachment"><Code2 size={14} /><span>Selected excerpt · {attachment.length} characters</span>
          <button type="button" className="icon" aria-label="Remove source excerpt" onClick={() => setAttachment('')}><X size={14} /></button>
        </div>}
        <textarea aria-label="Message BEA" placeholder={taskMode ? 'Describe the project task…' : 'Ask BEA anything…'}
          maxLength={taskMode ? 12000 : 10000} value={draft} onChange={event => setDraft(event.target.value)}
          onKeyDown={event => {
            if (event.key === 'Enter' && !event.shiftKey && !event.nativeEvent.isComposing) {
              event.preventDefault(); submit()
            }
          }} />
        <div className="composer-actions">
          <button type="button" className={taskMode ? 'mode-button' : 'mode-button selected-mode'}
            aria-pressed={!taskMode} onClick={() => setTaskMode(false)}><MessageSquare size={14} />Chat</button>
          <button type="button" className={taskMode ? 'mode-button selected-mode' : 'mode-button'}
            aria-pressed={taskMode} onClick={() => { setTaskMode(true); setCommand(0) }}><Workflow size={14} />Agent task</button>
          <span className="spacer" />
          {busy ? <button type="button" className="send" aria-label="Stop BEA" title="Stop BEA" onClick={stop}><Square size={16} /></button>
            : <button className="send" aria-label={taskMode ? 'Run agent task' : 'Send message'}
              title={taskMode ? 'Run agent task' : 'Send message'} disabled={!canSend}><ArrowRight size={19} /></button>}
        </div>
      </form>
      <div className="model-footer"><span className="status-dot" />{model || 'Local inference'}</div>
    </div>
  </div>
}
