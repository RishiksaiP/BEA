import { useEffect, useState } from 'react'
import { Braces, ChevronDown, ChevronRight, File, FileCode2, FileText, Folder, FolderOpen, Search, Settings2 } from 'lucide-react'
import type { FileEntry, FileMatch } from '../shared'
import { basename, message, request } from './api'

function FileGlyph({ file }: { file: string }) {
  const extension = file.split('.').at(-1)
  if (extension === 'md') return <FileText size={15} className="doc-icon" />
  if (['yaml', 'yml', 'toml', 'json'].includes(extension ?? '')) return <Settings2 size={15} className="doc-icon" />
  if (['py', 'js', 'ts', 'tsx', 'rs', 'css'].includes(extension ?? '')) return <FileCode2 size={15} className="code-icon" />
  if (extension === 'html') return <Braces size={15} className="code-icon" />
  return <File size={15} className="doc-icon" />
}

export default function ProjectTree({ root, active, changes, openFile, chooseProject }: {
  root: string | null; active?: string; changes: Record<string, string>
  openFile: (path: string, line?: number) => void; chooseProject: () => void
}) {
  const [expanded, setExpanded] = useState(new Set(['', 'src', 'src/bea', 'src/bea/core']))
  const [children, setChildren] = useState<Record<string, FileEntry[]>>({})
  const [query, setQuery] = useState('')
  const [results, setResults] = useState<(string | FileMatch)[] | null>(null)
  const [contentSearch, setContentSearch] = useState(false)
  const [error, setError] = useState('')
  useEffect(() => {
    if (!root) return
    let current = true
    for (const path of expanded) {
      if (children[path]) continue
      void request('files:list', path).then(items => {
        if (current) setChildren(previous => ({ ...previous, [path]: items }))
      }).catch(err => { if (current && path === '') setError(message(err)) })
    }
    return () => { current = false }
  }, [root, expanded])
  useEffect(() => {
    const text = query.trim()
    if (!text) { setResults(null); return }
    let current = true
    const timer = setTimeout(() => {
      setError('')
      void (contentSearch ? request('files:grep', text) : request('files:search', text))
        .then(paths => { if (current) setResults(paths) })
        .catch(err => { if (current) setError(message(err)) })
    }, 190)
    return () => { current = false; clearTimeout(timer) }
  }, [root, query, contentSearch])

  const toggle = (item: string) => {
    if (!expanded.has(item) && !children[item]) {
      void request('files:list', item).then(items => setChildren(previous => ({ ...previous, [item]: items })))
        .catch(err => setError(message(err)))
    }
    setExpanded(previous => {
      const next = new Set(previous)
      if (next.has(item)) next.delete(item)
      else next.add(item)
      return next
    })
  }

  const item = (entry: FileEntry, level: number): React.ReactNode => {
    const open = expanded.has(entry.path)
    const status = changes[entry.path]
    return <div key={entry.path}>
      <button className={`tree-item ${entry.path === active ? 'selected' : ''}`}
        style={{ paddingLeft: 7 + level * 15 }} title={entry.path}
        aria-expanded={entry.directory ? open : undefined}
        onClick={() => entry.directory ? toggle(entry.path) : openFile(entry.path)}>
        {entry.directory && (open ? <ChevronDown size={13} /> : <ChevronRight size={13} />)}
        {entry.directory ? (open ? <FolderOpen size={16} className="folder-icon" />
          : <Folder size={16} className="folder-icon" />) : <FileGlyph file={entry.path} />}
        <span>{entry.name}</span>
        {status && <small className="file-status" title={status}>{status.trim()}</small>}
      </button>
      {entry.directory && open && children[entry.path]?.map(child => item(child, level + 1))}
    </div>
  }

  return <>
    <button className="project-heading" onClick={chooseProject} title={root ?? 'Open a project folder'}>
      <Folder size={16} /> <span>{root ? `${basename(root)} Workspace` : 'Open project'}</span><ChevronDown size={13} />
    </button>
    <div className="search-field"><Search size={15} /><input id="project-search" placeholder={contentSearch ? 'Search contents…' : 'Search files…'} aria-label="Search files"
      value={query} maxLength={240} onChange={event => setQuery(event.target.value)} />
      <button className={contentSearch ? 'icon active-icon' : 'icon'} title="Search file contents"
        aria-label="Search file contents" aria-pressed={contentSearch} onClick={() => setContentSearch(!contentSearch)}><FileText size={14} /></button></div>
    {error && <p className="inline-error" role="alert">{error}</p>}
    <div className="tree-scroll">{results !== null ? <>
      {!results.length && <p className="muted small-pad">No matching files</p>}
      {results.map(result => typeof result === 'string' ? item({ name: result, path: result, directory: false }, 0)
        : <button className="list-button search-hit" key={`${result.path}:${result.line}`}
          onClick={() => openFile(result.path, result.line)}>
          <FileCode2 size={14} /><span>{result.path}:{result.line}<small>{result.excerpt}</small></span>
        </button>)}
    </> : root && <>
      <button className="tree-item root-item" onClick={() => toggle('')} aria-expanded={expanded.has('')}>
        {expanded.has('') ? <ChevronDown size={13} /> : <ChevronRight size={13} />}
        <Folder size={16} className="folder-icon" /><span>{basename(root)}/</span>
      </button>
      {expanded.has('') && children['']?.map(entry => item(entry, 1))}
    </>}</div>
  </>
}
