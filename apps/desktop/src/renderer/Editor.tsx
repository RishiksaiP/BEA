import { useEffect, useRef, useState } from 'react'
import { Braces, ChevronRight, GitBranch, GitCompareArrows, RotateCw, Save } from 'lucide-react'
import * as monaco from 'monaco-editor'
import EditorWorker from 'monaco-editor/editor/editor.worker.js?worker'
import JsonWorker from 'monaco-editor/language/json/json.worker.js?worker'
import CssWorker from 'monaco-editor/language/css/css.worker.js?worker'
import HtmlWorker from 'monaco-editor/language/html/html.worker.js?worker'
import TypeScriptWorker from 'monaco-editor/language/typescript/ts.worker.js?worker'
import { basename, message, request } from './api'

globalThis.MonacoEnvironment = {
  getWorker(_module, label) {
    if (label === 'json') return new JsonWorker()
    if (['css', 'scss', 'less'].includes(label)) return new CssWorker()
    if (['html', 'handlebars', 'razor'].includes(label)) return new HtmlWorker()
    if (label === 'typescript' || label === 'javascript') return new TypeScriptWorker()
    return new EditorWorker()
  },
}
monaco.editor.defineTheme('bea-night', {
  base: 'vs-dark', inherit: true,
  rules: [
    { token: 'comment', foreground: '7CB989' },
    { token: 'string', foreground: 'A0CD90' },
    { token: 'keyword', foreground: 'F287BF' },
    { token: 'number', foreground: 'FFD28D' },
    { token: 'type.identifier', foreground: '91C9FE' },
  ],
  colors: {
    'editor.background': '#07132200', 'editorGutter.background': '#07132200',
    'editor.lineHighlightBackground': '#43529942', 'editor.foreground': '#E4ECFB',
    'editorLineNumber.foreground': '#788AB0', 'editorLineNumber.activeForeground': '#CFDCFA',
    'editorCursor.foreground': '#BED1FF', 'editor.selectionBackground': '#554FA878',
    'editorIndentGuide.background1': '#38517944', 'editorWidget.background': '#101C32',
    'editorOverviewRuler.border': '#00000000', 'editorStickyScroll.background': '#0A1628',
  },
})

const languages: Record<string, string> = {
  py: 'python', ts: 'typescript', tsx: 'typescript', js: 'javascript', mjs: 'javascript',
  jsx: 'javascript', json: 'json', html: 'html', css: 'css', yml: 'yaml', yaml: 'yaml',
  toml: 'ini', md: 'markdown', ps1: 'powershell', rs: 'rust', c: 'c', cpp: 'cpp',
  rb: 'ruby', java: 'java', sql: 'sql', sh: 'shell', xml: 'xml',
}

interface Document {
  model: monaco.editor.ITextModel
  revision: string
  saved: string
  saving: boolean
}
const documents = new Map<string, Document>()
const loads = new Map<string, Promise<Document>>()
const modelKey = (root: string, file: string) => `${root}\0${file}`
const language = (file: string) => languages[file.split('.').at(-1)?.toLowerCase() ?? ''] ?? 'plaintext'
const dirty = (doc: Document) => doc.model.getValue() !== doc.saved

async function documentFor(root: string, file: string): Promise<Document> {
  const key = modelKey(root, file)
  const cached = documents.get(key)
  if (cached) return cached
  const existing = loads.get(key)
  if (existing) return existing
  const loading = request('files:read', file).then(record => {
    const model = monaco.editor.createModel(record.text, language(file), monaco.Uri.from({
      scheme: 'workspace', path: '/' + root.replaceAll('\\', '/') + '/' + file,
    }))
    const doc = { model, revision: record.revision, saved: model.getValue(), saving: false }
    documents.set(key, doc)
    return doc
  }).finally(() => loads.delete(key))
  loads.set(key, loading)
  return loading
}

export function discardDocument(root: string, file: string) {
  const key = modelKey(root, file)
  documents.get(key)?.model.dispose()
  documents.delete(key)
}

export default function Editor({ root, file, wrap, minimap, branch, jump, refresh, onDirty, onSaved, onExplain, onCursor }: {
  root: string; file: string; wrap: boolean; minimap: boolean
  branch: string | null
  jump?: { line: number }; refresh: number
  onDirty: (file: string, dirty: boolean) => void
  onSaved: () => void; onExplain: (text: string) => void
  onCursor: (line: number, column: number) => void
}) {
  const surface = useRef<HTMLDivElement>(null)
  const editor = useRef<monaco.editor.IStandaloneCodeEditor | null>(null)
  const current = useRef<Document | null>(null)
  const callbacks = useRef({ onDirty, onSaved, onExplain, onCursor })
  callbacks.current = { onDirty, onSaved, onExplain, onCursor }
  const [loaded, setLoaded] = useState(false)
  const [problem, setProblem] = useState('')
  const [changed, setChanged] = useState(false)
  const [diff, setDiff] = useState(false)
  const [conflict, setConflict] = useState(false)
  const [saving, setSaving] = useState(false)

  async function save() {
    const doc = current.current
    if (!doc || doc.saving || !dirty(doc)) return
    doc.saving = true
    setSaving(true)
    setProblem('')
    const value = doc.model.getValue()
    try {
      const result = await request('files:save', { path: file, revision: doc.revision, content: value })
      doc.revision = result.revision
      doc.saved = value
      if (current.current === doc) {
        setChanged(dirty(doc))
        callbacks.current.onDirty(file, dirty(doc))
        callbacks.current.onSaved()
        setConflict(false)
      }
    } catch (error) { setProblem(message(error)) }
    finally { doc.saving = false; setSaving(false) }
  }

  async function reload(force: boolean) {
    const doc = current.current
    if (!doc || doc.saving) return
    try {
      const fresh = await request('files:read', file)
      if (current.current !== doc) return
      if (fresh.revision === doc.revision && !force) return
      if (!force && dirty(doc)) { setConflict(true); return }
      doc.model.setValue(fresh.text)
      doc.revision = fresh.revision
      doc.saved = doc.model.getValue()
      setChanged(false)
      setConflict(false)
      setProblem('')
      callbacks.current.onDirty(file, false)
    } catch (error) { setProblem(message(error)) }
  }

  useEffect(() => {
    let open = true
    let listener: monaco.IDisposable | undefined
    void documentFor(root, file).then(doc => {
      if (!open) return
      current.current = doc
      setChanged(dirty(doc))
      setLoaded(true)
      listener = doc.model.onDidChangeContent(() => {
        const value = dirty(doc)
        setChanged(value)
        callbacks.current.onDirty(file, value)
      })
    }).catch(error => { if (open) setProblem(message(error)) })
    const focus = () => { void reload(false) }
    window.addEventListener('focus', focus)
    return () => {
      open = false
      current.current = null
      listener?.dispose()
      window.removeEventListener('focus', focus)
    }
  }, [root, file])

  useEffect(() => {
    const doc = current.current
    const element = surface.current
    if (!loaded || !doc || !element) return
    const options = {
      theme: 'bea-night', automaticLayout: true, fontSize: 14, lineHeight: 24,
      fontFamily: '"Cascadia Mono", Consolas, monospace', padding: { top: 12, bottom: 12 },
      scrollBeyondLastLine: false, minimap: { enabled: false }, wordWrap: 'off' as const,
      stickyScroll: { enabled: false }, renderLineHighlight: 'all' as const,
      ariaLabel: `Source editor for ${file}`,
    }
    if (diff) {
      let open = true
      const widget = monaco.editor.createDiffEditor(element, { ...options, readOnly: true, originalEditable: false })
      let original: monaco.editor.ITextModel | undefined
      void request('git:original', file).then(text => {
        if (!open) return
        original = monaco.editor.createModel(text, language(file))
        widget.setModel({ original, modified: doc.model })
      }).catch(error => { if (open) setProblem(message(error)) })
      return () => { open = false; widget.dispose(); original?.dispose() }
    }
    const widget = monaco.editor.create(element, { ...options, model: doc.model })
    editor.current = widget
    if (file === 'src/bea/core/agent.py' && !jump) {
      const declaration = doc.model.findMatches('^class Agent:', false, true, true, null, false, 1)[0]
      if (declaration) widget.revealLineNearTop(declaration.range.startLineNumber)
    }
    widget.addCommand(monaco.KeyMod.CtrlCmd | monaco.KeyCode.KeyS, () => { void save() })
    widget.addAction({
      id: 'bea.explain', label: 'Share Selected Code with BEA', contextMenuGroupId: 'navigation',
      run(instance) {
        const selection = instance.getSelection()
        const value = selection ? doc.model.getValueInRange(selection) : ''
        if (value.trim()) callbacks.current.onExplain(value.slice(0, 5500))
      },
    })
    const position = widget.onDidChangeCursorPosition(({ position }) => callbacks.current.onCursor(position.lineNumber, position.column))
    return () => { position.dispose(); widget.dispose(); editor.current = null }
  }, [loaded, diff, file])

  useEffect(() => {
    editor.current?.updateOptions({ wordWrap: wrap ? 'on' : 'off', minimap: { enabled: minimap } })
  }, [wrap, minimap, loaded, diff])
  useEffect(() => {
    const widget = editor.current
    if (!jump || !widget) return
    widget.setPosition({ lineNumber: jump.line, column: 1 })
    widget.revealLineInCenter(jump.line)
    widget.focus()
  }, [jump, loaded, diff])
  useEffect(() => { if (loaded && refresh) void reload(false) }, [refresh])

  return <div className="code-workspace">
    <div className="pane-bar breadcrumbs">
      <Braces size={16} className="accent" />
      <span className="root-crumb">{basename(root)}</span>
      {file.split('/').map((part, index) => <span className="crumb" key={index}>
        <ChevronRight size={13} />{part}
      </span>)}
      <div className="spacer" />
      {branch && <span className="editor-branch" title={`Git branch ${branch}`}><GitBranch size={14} /><span>{branch}</span></span>}
      <button className={diff ? 'icon active-icon' : 'icon'} title="Compare with Git HEAD" aria-label="Compare with Git HEAD"
        onClick={() => setDiff(!diff)} disabled={!loaded}><GitCompareArrows size={16} /></button>
      <button className="icon" title="Reload file" aria-label="Reload file" disabled={!loaded}
        onClick={() => { if (!changed || window.confirm('Discard unsaved changes to this file?')) void reload(true) }}><RotateCw size={15} /></button>
      <button className="icon" title="Save (Ctrl+S)" aria-label="Save file" disabled={!changed || saving}
        onClick={() => void save()}><Save size={16} /></button>
    </div>
    {(problem || conflict) && <div className="inline-error" role="alert">{problem || 'The file changed on disk. Review your changes before reloading.'}</div>}
    {!loaded && !problem && <div className="pane-empty">Opening {basename(file)}…</div>}
    <div className="editor-surface" ref={surface} />
  </div>
}
