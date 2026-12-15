import { app, BrowserWindow, dialog, ipcMain, net, protocol } from 'electron'
import { mkdir, stat } from 'node:fs/promises'
import path from 'node:path'
import { pathToFileURL } from 'node:url'
import { spawn as spawnPty, type IPty } from 'node-pty'
import type { z } from 'zod'
import { requests, TITLEBAR_HEIGHT, type DesktopEvents, type Replies, type Request, type ResearchDocument } from '../shared'
import { Backend } from './backend'
import { Browser } from './browser'
import { showLayoutMenu } from './layout-menu'
import { Project } from './project'
import { Store } from './store'
import { publicWebURL } from './web-policy'

const appURL = 'bea-app://desktop/index.html'
const dist = path.join(app.getAppPath(), 'dist')
const repo = path.resolve(process.env.BEA_DESKTOP_ROOT || (app.isPackaged ? 'C:\\BEA' : path.join(app.getAppPath(), '..', '..')))
let shutdown = false

app.enableSandbox()
if (process.env.BEA_DESKTOP_DATA) app.setPath('userData', path.resolve(process.env.BEA_DESKTOP_DATA))
protocol.registerSchemesAsPrivileged([{
  scheme: 'bea-app', privileges: { standard: true, secure: true, supportFetchAPI: true, codeCache: true },
}])

function serveUI() {
  protocol.handle('bea-app', async request => {
    const url = new URL(request.url)
    if (request.method !== 'GET' || url.host !== 'desktop' || !/^\/[a-zA-Z0-9_./-]+$/.test(url.pathname)) {
      return new Response('Not found', { status: 404 })
    }
    const relative = url.pathname.slice(1)
    if (relative !== 'index.html' && !relative.startsWith('assets/')) return new Response(null, { status: 404 })
    const file = path.resolve(dist, relative)
    if (!file.startsWith(dist + path.sep)) return new Response(null, { status: 404 })
    try {
      const response = await net.fetch(pathToFileURL(file).href)
      const headers = new Headers(response.headers)
      headers.set('Content-Security-Policy', [
        "default-src 'none'", "script-src 'self'", "style-src 'self' 'unsafe-inline'",
        "font-src 'self' data:", "img-src 'self' data:", "worker-src 'self' blob:",
        "connect-src 'self'", "base-uri 'none'", "form-action 'none'", "frame-ancestors 'none'",
      ].join('; '))
      headers.set('X-Content-Type-Options', 'nosniff')
      return new Response(response.body, { status: response.status, headers })
    } catch { return new Response(null, { status: 404 }) }
  })
}

async function main() {
  serveUI()
  await mkdir(app.getPath('userData'), { recursive: true })
  const store = new Store(path.join(app.getPath('userData'), 'workspace.sqlite'))
  const initial = store.get('root')
  let project = await Project.open(typeof initial === 'string' ? initial : repo).catch(() => null)
  if (project) store.select(project.root)
  const win = new BrowserWindow({
    title: 'BEA Desktop', width: 1512, height: 880, minWidth: 850, minHeight: 580,
    backgroundColor: '#060d1c', titleBarStyle: 'hidden',
    titleBarOverlay: { height: TITLEBAR_HEIGHT, color: '#070f1e', symbolColor: '#d5ddf4' },
    autoHideMenuBar: true, show: false,
    icon: path.join(app.isPackaged ? process.resourcesPath : path.join(app.getAppPath(), 'assets'), 'bea-spade.ico'),
    webPreferences: {
      preload: path.join(__dirname, 'preload.cjs'), nodeIntegration: false,
      sandbox: true, contextIsolation: true, webSecurity: true, webviewTag: false,
    },
  })
  const emit = <K extends keyof DesktopEvents>(name: K, value: DesktopEvents[K]) => {
    if (!win.isDestroyed() && !win.webContents.isDestroyed()) win.webContents.send(name, value)
  }
  const backend = new Backend(repo, app.isPackaged ? path.join(process.resourcesPath, 'backend.py')
    : path.join(app.getAppPath(), 'backend.py'), data => emit('job:event', data))
  const browser = new Browser(win, store, emit)
  let pty: IPty | undefined
  let terminalBuffer = ''
  let terminalTimer: NodeJS.Timeout | undefined
  let stopping = false
  let unsavedEditor = false

  const current = () => {
    if (!project) throw new Error('Open a project first.')
    return project
  }
  const scope = () => project?.root ?? ''
  const setProject = async (directory: string) => {
    if (stopping || backend.busy || pty) throw new Error('Stop BEA and close the terminal before switching projects.')
    const chosen = await Project.open(directory)
    if (backend.busy || pty) throw new Error('Stop BEA and close the terminal before switching projects.')
    browser.closeAll()
    project = chosen
    store.select(chosen.root)
    return chosen.root
  }
  const handle = <K extends Request>(
    channel: K, fn: (data: z.output<(typeof requests)[K]>) => Replies[K] | Promise<Replies[K]>,
  ) => ipcMain.handle(channel, (event, value: unknown) => {
    const frame = event.senderFrame
    if (event.sender !== win.webContents || frame !== win.webContents.mainFrame || frame?.url !== appURL) {
      throw new Error('This frame cannot access BEA desktop capabilities.')
    }
    // The request name selects its schema and its handler together.
    const validated = requests[channel].parse(value) as z.output<(typeof requests)[K]>
    return fn(validated)
  })

  handle('state:load', () => ({ root: project?.root ?? null, recent: store.recent(), layout: store.readLayout(scope()) }))
  handle('state:save', data => { store.set(`layout:${scope()}`, data) })
  handle('chat:list', () => store.conversations(scope()))
  handle('chat:save', conversation => store.saveConversation(scope(), conversation))
  handle('chat:send', ({ id, messages }) => backend.run(id, { op: 'chat', messages }))
  handle('job:stop', id => backend.stop(id))
  handle('task:pick', async () => {
    const root = current().root
    const selected = await dialog.showOpenDialog(win, {
      title: 'Select an operator-reviewed BEA engagement', properties: ['openFile'],
      filters: [{ name: 'Engagement manifest', extensions: ['yaml', 'yml', 'json'] }],
    })
    const file = selected.filePaths[0]
    return !selected.canceled && file ? backend.pick(file, root) : null
  })
  handle('task:run', ({ id, token, description, command, approvals }) => {
    const { digest, path, workspace, commands } = backend.scope(token, current().root)
    if (!commands[command]) throw new Error('Choose an approved verification command.')
    return backend.run(id, { op: 'run', path, digest, workspace, description, command, approvals }, true)
  })
  handle('task:history', () => backend.query<Replies['task:history']>({ op: 'history' }))
  handle('memory:recall', ({ token, query }) => {
    const { digest, path, workspace } = backend.scope(token, current().root)
    return backend.query<string[]>({ op: 'memory', path, digest, workspace, query })
  })
  handle('research:fetch', async ({ url }) => {
    const approved = publicWebURL(url)
    if (approved.protocol !== 'https:') throw new Error('BEA research requires HTTPS.')
    return backend.query<ResearchDocument>({ op: 'research', url: approved.href })
  })
  handle('project:pick', async () => {
    const result = await dialog.showOpenDialog(win, { title: 'Open a BEA project', properties: ['openDirectory'] })
    const root = result.filePaths[0]
    return !result.canceled && root ? setProject(root) : null
  })
  handle('project:open', async root => {
    if (!store.recent().includes(root)) throw new Error('Choose a project from the system folder picker.')
    return setProject(root)
  })
  handle('files:list', directory => current().list(directory))
  handle('files:read', file => current().read(file))
  handle('files:save', ({ path: file, revision, content }) => current().save(file, revision, content))
  handle('editor:dirty', dirty => { unsavedEditor = dirty })
  handle('files:search', query => current().search(query))
  handle('files:grep', query => current().grep(query))
  handle('git:status', () => current().changes())
  handle('git:branch', () => current().branch())
  handle('git:original', file => current().original(file))
  handle('window:toggleMaximize', () => { if (win.isMaximized()) win.unmaximize(); else win.maximize() })
  handle('window:layout', data => showLayoutMenu(win, data))
  handle('browser:navigate', ({ id, input, engine, private: privateMode }) => browser.navigate(id, input, engine, privateMode))
  handle('browser:place', target => browser.place(target))
  handle('browser:act', ({ id, action }) => browser.action(id, action))
  handle('browser:find', ({ id, query }) => browser.find(id, query))
  handle('browser:selection', id => browser.selection(id))
  handle('browser:close', id => browser.close(id))
  handle('browser:history', () => ({ history: store.pages('history'), bookmarks: store.pages('bookmark') }))
  handle('browser:bookmark', ({ url, title }) => store.page('bookmark', publicWebURL(url).href, title))
  handle('browser:clear', () => browser.clear())
  handle('terminal:open', async ({ cols, rows }) => {
    if (pty) return
    const root = current().root
    const powershell = path.join(process.env.SystemRoot ?? 'C:\\Windows', 'System32', 'WindowsPowerShell', 'v1.0', 'powershell.exe')
    if (!(await stat(powershell)).isFile()) throw new Error('Windows PowerShell is unavailable.')
    if (pty || stopping || root !== current().root) return
    const terminal = spawnPty(powershell, ['-NoLogo', '-NoProfile'], { cwd: root, cols, rows, name: 'xterm-256color' })
    pty = terminal
    const flush = () => {
      clearTimeout(terminalTimer)
      terminalTimer = undefined
      emit('terminal:output', terminalBuffer)
      terminalBuffer = ''
    }
    terminal.onData(data => {
      terminalBuffer += data
      if (terminalBuffer.length > 32_000) flush()
      else terminalTimer ??= setTimeout(flush, 16)
    })
    terminal.onExit(({ exitCode }) => {
      flush()
      if (pty === terminal) pty = undefined
      emit('terminal:exit', exitCode)
    })
  })
  handle('terminal:resize', ({ cols, rows }) => { pty?.resize(cols, rows) })
  handle('terminal:input', input => { pty?.write(input) })
  handle('terminal:close', () => { pty?.kill() })

  const uiSession = win.webContents.session
  uiSession.setPermissionRequestHandler((_contents, _permission, callback) => callback(false))
  uiSession.setPermissionCheckHandler(() => false)
  win.webContents.on('will-navigate', event => event.preventDefault())
  win.webContents.on('will-frame-navigate', event => event.preventDefault())
  win.webContents.on('will-redirect', event => event.preventDefault())
  win.webContents.on('will-attach-webview', event => event.preventDefault())
  win.webContents.setWindowOpenHandler(() => ({ action: 'deny' }))
  win.once('ready-to-show', () => win.show())
  win.on('close', event => {
    if (shutdown) return
    event.preventDefault()
    if (stopping) return
    stopping = true
    void (async () => {
      if (unsavedEditor) {
        const decision = await dialog.showMessageBox(win, {
          type: 'warning', title: 'Unsaved editor changes',
          message: 'Close BEA Desktop and discard unsaved changes?',
          buttons: ['Keep editing', 'Discard and close'], defaultId: 0, cancelId: 0, noLink: true,
        })
        if (decision.response !== 1) { stopping = false; return }
      }
      browser.closeAll()
      pty?.kill()
      // Keep the process alive while the managed runner records cancellation and cleans up.
      await backend.close()
      store.close()
      shutdown = true
      win.close()
    })().catch(error => { stopping = false; console.error('BEA Desktop shutdown failed:', error) })
  })
  await win.loadURL(appURL)
}

app.on('window-all-closed', () => app.quit())
if (!app.requestSingleInstanceLock()) app.quit()
else app.whenReady().then(main).catch(error => {
  console.error('BEA Desktop startup failed:', error)
  dialog.showErrorBox('BEA Desktop could not start', String(error))
  app.exit(1)
})
