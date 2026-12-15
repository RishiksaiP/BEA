import { execFile } from 'node:child_process'
import { createHash, randomUUID } from 'node:crypto'
import { link, lstat, mkdir, open, opendir, realpath, rename, rm, stat, unlink, writeFile } from 'node:fs/promises'
import path from 'node:path'
import { promisify } from 'node:util'
import type { FileContent, FileEntry, FileMatch } from '../shared'

const exec = promisify(execFile)
const limit = 1_048_576
const skipped = new Set(['.git', '.bea', '.cache', '.venv', 'node_modules', '__pycache__',
  '.pytest_cache', '.mypy_cache', '.ruff_cache'])
const skippedAtRoot = new Set(['trajectories', 'models', 'logs'])
const reserved = /^(con|prn|aux|nul|com[1-9¹²³]|lpt[1-9¹²³])(?:[.]|$)/i
const decoder = new TextDecoder('utf-8', { fatal: true })
const hash = (data: Buffer) => createHash('sha256').update(data).digest('hex')
const globs = [
  ...[...skipped].flatMap(name => ['-g', `!${name}/**`]),
  ...[...skippedAtRoot].flatMap(name => ['-g', `!/${name}/**`]),
]
type SearchOptions = { matchCase?: boolean; regex?: boolean; include?: string; exclude?: string }

function matchesSearchScope(file: string, { include, exclude }: SearchOptions) {
  const matches = (pattern: string) => path.posix.matchesGlob(pattern.includes('/') ? file : path.posix.basename(file), pattern)
  return (!include || matches(include)) && (!exclude || !matches(exclude))
}
export const samePath = (left: string, right: string) => process.platform === 'win32'
  ? left.toLowerCase() === right.toLowerCase() : left === right

export function projectParts(relative: string): string[] {
  if (!relative) return []
  const parts = relative.split('/')
  if (parts.some((part, index) => !part || part === '.' || part === '..' || skipped.has(part.toLowerCase())
    || (index === 0 && skippedAtRoot.has(part.toLowerCase()))
    || /[\\:*?"<>|\u0000-\u001f]/.test(part) || /[. ]$/.test(part) || reserved.test(part))) {
    throw new Error('That path is outside the editable project scope.')
  }
  return parts
}

export async function executable(name: string): Promise<string> {
  const suffix = process.platform === 'win32' ? '.exe' : ''
  for (const dir of (process.env.PATH ?? '').split(path.delimiter)) {
    if (!path.isAbsolute(dir)) continue
    const file = path.join(dir, name + suffix)
    if (await stat(file).then(value => value.isFile(), () => false)) return file
  }
  throw new Error(`Install ${name} or make it available on PATH.`)
}

export class Project {
  private saving = new Set<string>()
  readonly root: string
  private constructor(root: string) { this.root = root }

  static async open(input: string): Promise<Project> {
    const root = await realpath(input)
    if (!(await stat(root)).isDirectory() || samePath(root, path.parse(root).root)
      || root.startsWith('\\\\')) {
      throw new Error('Choose a local project folder below the drive root.')
    }
    return new Project(root)
  }

  private async target(relative: string): Promise<string> {
    if (!samePath(await realpath(this.root), this.root)) throw new Error('The project root changed.')
    let target = this.root
    for (const part of projectParts(relative)) {
      target = path.join(target, part)
      const info = await lstat(target)
      if (info.isSymbolicLink() || !samePath(await realpath(target), target)) {
        throw new Error('Linked files and directories are outside the editable project scope.')
      }
    }
    return target
  }

  async list(relative: string): Promise<FileEntry[]> {
    return (await this.scan(relative, true)).entries
  }

  async scan(relative: string, showHidden: boolean): Promise<{ entries: FileEntry[]; omitted: number; truncated: boolean }> {
    const dir = await opendir(await this.target(relative))
    const entries: FileEntry[] = []
    let omitted = 0
    let truncated = false
    for await (const item of dir) {
      if ((!item.isFile() && !item.isDirectory()) || (!showHidden && item.name.startsWith('.'))) {
        omitted++
        continue
      }
      const child = relative ? `${relative}/${item.name}` : item.name
      try { projectParts(child) } catch { omitted++; continue }
      if (entries.length >= 2200) { truncated = true; break }
      entries.push({ name: item.name, path: child, directory: item.isDirectory() })
    }
    entries.sort((a, b) => Number(b.directory) - Number(a.directory) || a.name.localeCompare(b.name))
    return { entries, omitted, truncated }
  }

  private async bytes(target: string): Promise<Buffer> {
    const info = await lstat(target)
    if (!info.isFile() || info.nlink !== 1 || info.size > limit) {
      throw new Error('Open a regular, unlinked text file of at most 1 MiB.')
    }
    const file = await open(target, 'r')
    try {
      const actual = await file.stat()
      if (actual.ino !== info.ino || actual.dev !== info.dev || actual.size > limit) {
        throw new Error('The file changed while it was opening.')
      }
      const { buffer, bytesRead } = await file.read(Buffer.alloc(limit + 1), 0, limit + 1, 0)
      if (bytesRead > limit) throw new Error('This file exceeds the editor size limit.')
      return buffer.subarray(0, bytesRead)
    } finally { await file.close() }
  }

  private decode(raw: Buffer): FileContent {
    if (raw.includes(0)) throw new Error('Binary or unsupported text encoding.')
    return { text: decoder.decode(raw), revision: hash(raw), bom: raw.subarray(0, 3).equals(Buffer.from([239, 187, 191])) }
  }

  async read(relative: string): Promise<FileContent> {
    return this.decode(await this.bytes(await this.target(relative)))
  }

  private async newTarget(relative: string): Promise<string> {
    const parts = projectParts(relative)
    const name = parts.pop()
    if (!name) throw new Error('Enter a project-relative filename.')
    return path.join(await this.target(parts.join('/')), name)
  }

  async createFile(relative: string): Promise<void> {
    await writeFile(await this.newTarget(relative), '', { flag: 'wx' })
  }

  async saveAs(relative: string, content: string, bom: boolean): Promise<FileContent> {
    const bytes = Buffer.from((bom ? '\uFEFF' : '') + content, 'utf8')
    if (bytes.length > limit || bytes.includes(0)) throw new Error('The edited file exceeds the text limits.')
    await writeFile(await this.newTarget(relative), bytes, { flag: 'wx', flush: true })
    return this.decode(bytes)
  }

  async createFolder(relative: string): Promise<void> {
    await mkdir(await this.newTarget(relative))
  }

  async fileInfo(relative: string): Promise<{ directory: boolean; size: number; modified: number; writable: boolean }> {
    const entry = await lstat(await this.target(relative))
    if (!entry.isFile() && !entry.isDirectory()) throw new Error('Select a regular file or folder.')
    return { directory: entry.isDirectory(), size: entry.size, modified: entry.mtimeMs, writable: !!(entry.mode & 0o222) }
  }

  private async checkedFile(relative: string, revision: string): Promise<string> {
    if (!relative) throw new Error('Select a project file.')
    const file = await this.target(relative)
    if (hash(await this.bytes(file)) !== revision) throw new Error('The file changed on disk. Reopen it to review its current version.')
    return file
  }

  async renameFile(relative: string, destination: string, revision: string): Promise<void> {
    const from = await this.checkedFile(relative, revision)
    const to = await this.newTarget(destination)
    if (!samePath(path.dirname(from), path.dirname(to))) throw new Error('Rename within the same folder.')
    // The destination must be absent. fs.rename could replace an existing file.
    await link(from, to)
    try { await unlink(from) }
    catch (error) { await unlink(to); throw error }
  }

  async deleteFile(relative: string, revision: string): Promise<void> {
    await unlink(await this.checkedFile(relative, revision))
  }

  async revealFile(relative: string): Promise<string> {
    return this.target(relative)
  }

  async save(relative: string, revision: string, content: string): Promise<FileContent> {
    const target = await this.target(relative)
    const key = target.toLowerCase()
    if (this.saving.has(key)) throw new Error('A save is already in progress.')
    this.saving.add(key)
    const temporary = path.join(path.dirname(target), `.bea-save-${randomUUID()}.tmp`)
    try {
      const original = this.decode(await this.bytes(target))
      if (original.revision !== revision) throw new Error('The file changed on disk. Review it before saving.')
      const bytes = Buffer.from((original.bom ? '\uFEFF' : '') + content, 'utf8')
      if (bytes.length > limit || bytes.includes(0)) throw new Error('The edited file exceeds the text limits.')
      const baseMode = (await stat(target)).mode
      if (!(baseMode & 0o222)) throw new Error('This file is read-only. Use Save As to keep a separate copy.')
      await writeFile(temporary, bytes, { flag: 'wx', mode: baseMode & 0o777, flush: true })
      if (hash(await this.bytes(await this.target(relative))) !== revision) {
        throw new Error('The file changed on disk while saving. Your edits are still in the editor.')
      }
      await rename(temporary, target)
      return this.decode(bytes)
    } finally {
      this.saving.delete(key)
      await rm(temporary, { force: true }).catch(() => undefined)
    }
  }

  private async rg(args: string[]): Promise<string> {
    const { stdout } = await exec(await executable('rg'), ['--no-config', ...globs, ...args],
      { cwd: this.root, windowsHide: true, timeout: 5500, maxBuffer: 6 * limit })
      .catch(error => { if (error.code === 1) return { stdout: '' }; throw error })
    return stdout
  }

  async search(query: string, filenamesOnly = false, options: SearchOptions = {}): Promise<string[]> {
    const stdout = await this.rg(['--files', '--null'])
    const normalize = (value: string) => options.matchCase ? value : value.toLowerCase()
    const needle = normalize(query)
    return stdout.split('\0').map(item => item.replaceAll('\\', '/'))
      .filter(item => {
        if (!item || !normalize(filenamesOnly ? path.posix.basename(item) : item).includes(needle) ||
            !matchesSearchScope(item, options)) return false
        try { projectParts(item); return true } catch { return false }
      }).slice(0, 70)
  }

  async grep(query: string, options: SearchOptions = {}): Promise<FileMatch[]> {
    if (/[\r\n\x00]/.test(query)) throw new Error('Enter a single-line search query.')
    const stdout = await this.rg(['--json', ...(options.regex ? [] : ['--fixed-strings']),
      ...(options.matchCase === false ? ['--ignore-case'] : []), '--max-count', '4',
      '--max-filesize', '256K', '--', query, '.'])
    const found: FileMatch[] = []
    for (const line of stdout.split('\n').filter(Boolean)) {
      const item = JSON.parse(line)
      if (item.type !== 'match' || typeof item.data.path.text !== 'string'
        || typeof item.data.lines.text !== 'string') continue
      const file = item.data.path.text.replaceAll('\\', '/').replace(/^\.\//, '')
      try { projectParts(file) } catch { continue }
      if (!matchesSearchScope(file, options)) continue
      found.push({ path: file, line: item.data.line_number, excerpt: item.data.lines.text.trim().slice(0, 200) })
      if (found.length === 70) break
    }
    return found
  }

  private async git(args: string[]): Promise<string> {
    const { stdout } = await exec(await executable('git'), [
      '-c', 'core.fsmonitor=false', '-c', 'core.untrackedCache=false', '--no-optional-locks', ...args,
    ], { cwd: this.root, windowsHide: true, timeout: 5000, maxBuffer: limit })
    return stdout
  }

  async changes(): Promise<Record<string, string>> {
    const prefix = await this.git(['rev-parse', '--show-prefix']).then(value => value.replace(/\r?\n$/, ''), error => {
      if (/not a git repository/i.test(error.stderr ?? '')) return null
      throw error
    })
    if (prefix === null) return {}
    const status = await this.git(['status', '--porcelain=v1', '-z', '--no-renames', '-uall', '--', '.'])
      .catch(error => { if (/not a git repository/i.test(error.stderr ?? '')) return ''; throw error })
    return Object.fromEntries(status.split('\0').flatMap(line => {
      const repoPath = line.slice(3)
      if (!repoPath || !repoPath.startsWith(prefix)) return []
      const local = repoPath.slice(prefix.length)
      try { projectParts(local); return [[local, line.slice(0, 2)]] } catch { return [] }
    }))
  }

  async branch(): Promise<string | null> {
    return this.git(['rev-parse', '--abbrev-ref', 'HEAD']).then(value => value.trim().slice(0, 140), () => null)
  }

  async original(relative: string): Promise<string> {
    await this.target(relative)
    const prefix = (await this.git(['rev-parse', '--show-prefix'])).trim()
    try { return await this.git(['show', '--no-ext-diff', '--no-textconv', `HEAD:${prefix}${relative}`]) }
    catch (error) {
      if (/exists on disk, but not in|does not exist in|invalid object name 'HEAD'/i.test(String(error))) return ''
      throw error
    }
  }

  async patch(relative: string): Promise<string> {
    await this.target(relative)
    return this.git(['--literal-pathspecs', 'diff', '--no-ext-diff', '--no-textconv', '--no-color',
      '--relative', 'HEAD', '--', relative])
      .catch(error => { if (/bad revision 'HEAD'|ambiguous argument 'HEAD'/i.test(error.stderr ?? '')) return ''; throw error })
  }
}
