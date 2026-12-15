import { spawn, type ChildProcessWithoutNullStreams } from 'node:child_process'
import { randomUUID } from 'node:crypto'
import { stat } from 'node:fs/promises'
import path from 'node:path'
import { jobEvent } from '../shared'
import type { DesktopEvents, EngagementSummary } from '../shared'

type Job = { child: ChildProcessWithoutNullStreams; managed: boolean; stop: boolean; finish: Promise<void> }
type Scope = Omit<EngagementSummary, 'path' | 'token'> & { digest: string }
type Record = { seq: number; kind: string; value?: unknown; detail?: string }

export class Backend {
  private jobs = new Map<string, Job>()
  private scopes = new Map<string, Scope & { path: string }>()
  private requests = new Set<ChildProcessWithoutNullStreams>()
  private closing = false
  private starting = false

  constructor(private repo: string, private script: string, private emit: (data: DesktopEvents['job:event']) => void) {}

  get busy(): boolean { return this.starting || this.jobs.size > 0 }

  private async spawn(payload: object) {
    const python = process.env.BEA_DESKTOP_PYTHON || path.join(this.repo, '.venv', 'Scripts', 'python.exe')
    if (this.closing) throw new Error('The backend is shutting down.')
    if (!(await stat(python).then(item => item.isFile(), () => false))) {
      throw new Error('BEA Python is unavailable. Set BEA_DESKTOP_ROOT or BEA_DESKTOP_PYTHON.')
    }
    const body = JSON.stringify(payload) + '\n'
    if (Buffer.byteLength(body) > 1_048_576) throw new Error('The backend request is too large.')
    if (this.closing) throw new Error('The backend is shutting down.')
    const child = spawn(python, ['-I', '-u', this.script], {
      cwd: this.repo, windowsHide: true, shell: false, stdio: ['pipe', 'pipe', 'pipe'],
    })
    child.stdin.on('error', () => undefined)
    child.stdin.write(body)
    return child
  }

  private watch(child: ChildProcessWithoutNullStreams, handle: (record: Record) => void) {
    let seq = 0
    let pending = ''
    let failed: Error | undefined
    let diagnostic = ''
    child.stdout.setEncoding('utf8')
    child.stderr.setEncoding('utf8')
    child.stderr.on('data', (data: string) => { diagnostic = (diagnostic + data).slice(-1500) })
    child.stdout.on('data', (data: string) => {
      if (failed) return
      pending += data
      try {
        for (let end = pending.indexOf('\n'); end !== -1; end = pending.indexOf('\n')) {
          if (end > 4_500_000) throw new Error('BEA emitted an oversized event.')
          const record = JSON.parse(pending.slice(0, end)) as Record
          pending = pending.slice(end + 1)
          if (record.seq <= seq) continue
          if (record.seq !== seq + 1) throw new Error('The BEA event stream lost its sequence.')
          handle(record)
          seq = record.seq
        }
        if (pending.length > 4_500_000) throw new Error('BEA emitted an oversized event.')
      } catch (error) {
        failed = error instanceof Error ? error : new Error('The BEA event stream is invalid.')
      }
    })
    return new Promise<{ seq: number; error?: string }>(resolve => {
      child.on('error', error => { failed = error })
      child.once('close', code => resolve({
        seq, error: failed?.message || (code !== 0 ? diagnostic.trim() || `BEA exited (${code}).`
          : pending ? 'BEA exited during an event.' : undefined),
      }))
    })
  }

  async query<T>(payload: object): Promise<T> {
    const child = await this.spawn(payload)
    this.requests.add(child)
    let response: T | undefined
    let error: string | undefined
    const watched = this.watch(child, record => {
      if (record.kind === 'error') error = record.detail
      if (record.kind === 'result') response = record.value as T
    })
    const timer = setTimeout(() => child.kill(), 35_000)
    child.stdin.end()
    try {
      const outcome = await watched
      if (error || outcome.error || response === undefined) {
        throw new Error(error || outcome.error || 'BEA returned no result.')
      }
      return response
    } finally { clearTimeout(timer); this.requests.delete(child) }
  }

  async pick(manifest: string, workspace: string): Promise<EngagementSummary> {
    const result = await this.query<Scope>({ op: 'scope', path: manifest, workspace })
    const { digest, ...summary } = result
    const token = randomUUID()
    this.scopes.clear()
    this.scopes.set(token, { ...result, path: manifest })
    return { ...summary, token, path: manifest }
  }

  scope(token: string, root: string) {
    const scope = this.scopes.get(token)
    if (!scope || scope.workspace !== root) throw new Error('Review an engagement for this project first.')
    return scope
  }

  async run(id: string, payload: object, managed = false) {
    if (this.busy) throw new Error('Wait for the current BEA request to finish.')
    this.starting = true
    const child = await this.spawn(payload).finally(() => { this.starting = false })
    let terminal = false
    const job: Job = { child, managed, stop: false, finish: Promise.resolve() }
    this.jobs.set(id, job)
    const watched = this.watch(child, record => {
      if (terminal) throw new Error('BEA emitted data after its final event.')
      const event = jobEvent.parse({ ...record, id })
      terminal = event.kind === 'done' || event.kind === 'error'
      this.emit(event)
    })
    job.finish = watched.then(outcome => {
      this.jobs.delete(id)
      if (!terminal) {
        this.emit(job.stop && !managed
          ? { id, seq: outcome.seq + 1, kind: 'done', outcome: 'cancelled' }
          : { id, seq: outcome.seq + 1, kind: 'error', detail: outcome.error || 'BEA disconnected before producing a result.' })
      }
    })
  }

  stop(id: string) {
    const job = this.jobs.get(id)
    if (!job || job.stop) return
    job.stop = true
    if (job.managed) job.child.stdin.end('{"cancel":true}\n')
    else job.child.kill()
  }

  async close() {
    this.closing = true
    for (const child of this.requests) child.kill()
    for (const id of this.jobs.keys()) this.stop(id)
    await Promise.all([...this.jobs.values()].map(job => job.finish))
  }
}
