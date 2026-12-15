import { BrowserWindow, WebContentsView, session, shell } from 'electron'
import { ADDRESS_BAR_HEIGHT, TITLEBAR_HEIGHT } from '../shared'
import { allowedWebURL, omnibox, publicWebURL } from './web-policy'
import type { BrowserState, DesktopEvents, Layout } from '../shared'
import type { Store } from './store'

type ViewEntry = { view: WebContentsView; private: boolean; requested: string; error?: string }
type Emit = <K extends keyof DesktopEvents>(name: K, value: DesktopEvents[K]) => void

export class Browser {
  private views = new Map<string, ViewEntry>()
  private active: WebContentsView | undefined
  private normal = session.fromPartition('persist:bea-web')
  private privateSession = session.fromPartition('bea-private')

  constructor(private win: BrowserWindow, private store: Store, private emit: Emit) {
    for (const partition of [this.normal, this.privateSession]) {
      partition.setPermissionRequestHandler((_contents, _permission, callback) => callback(false))
      partition.setPermissionCheckHandler(() => false)
      partition.setDevicePermissionHandler(() => false)
      partition.setDisplayMediaRequestHandler((_request, callback) => callback({}))
      partition.webRequest.onBeforeRequest({ urls: ['<all_urls>'] }, (info, callback) => {
        let accepted = allowedWebURL(info.url)
        if (!accepted && info.resourceType !== 'mainFrame') {
          if (info.url === 'about:blank' || info.url.startsWith('data:')) accepted = true
          else if (info.url.startsWith('blob:')) accepted = allowedWebURL(info.url.slice(5))
        }
        callback({ cancel: !accepted })
      })
      partition.on('will-download', (event, item, contents) => {
        const fromActive = this.active?.webContents === contents
        if (!fromActive || !item.getURLChain().every(allowedWebURL)) {
          event.preventDefault()
          return
        }
        item.setSaveDialogOptions({ title: 'Save browser download' })
        const report = (status: string) => this.emit('browser:download', {
          name: item.getFilename(), status, received: item.getReceivedBytes(), total: item.getTotalBytes(),
        })
        item.on('updated', (_event, state) => report(state))
        item.once('done', (_event, state) => report(state))
      })
    }
  }

  private create(id: string, privateMode: boolean): ViewEntry {
    if (this.views.size >= 24) throw new Error('Close a browser tab before opening another.')
    const view = new WebContentsView({
      webPreferences: {
        session: privateMode ? this.privateSession : this.normal,
        sandbox: true, contextIsolation: true, nodeIntegration: false, webSecurity: true,
        webviewTag: false, spellcheck: false, safeDialogs: true,
      },
    })
    const entry: ViewEntry = { view, private: privateMode, requested: '' }
    this.views.set(id, entry)
    const contents = view.webContents
    const update = () => this.update(id, entry)
    const record = () => {
      const url = contents.getURL()
      if (!entry.private && allowedWebURL(url)) this.store.page('history', url, contents.getTitle().slice(0, 240))
      update()
    }
    const restrict = (event: Electron.Event & { url: string; isMainFrame: boolean }) => {
      if (!allowedWebURL(event.url) && !(event.url === 'about:blank' && !event.isMainFrame)) event.preventDefault()
    }
    contents.on('will-frame-navigate', restrict)
    contents.on('will-redirect', restrict)
    contents.setWindowOpenHandler(({ url, postBody }) => {
      if (this.active === view && !postBody && allowedWebURL(url)) {
        this.emit('browser:popup', { id, url, private: privateMode })
      }
      return { action: 'deny' }
    })
    contents.on('will-attach-webview', event => event.preventDefault())
    contents.on('did-start-loading', () => { entry.error = undefined; update() })
    contents.on('did-stop-loading', update)
    contents.on('did-navigate', record)
    contents.on('did-navigate-in-page', (_event, _url, main) => { if (main) record() })
    contents.on('page-title-updated', record)
    contents.on('did-fail-load', (_event, code, message, _url, main) => {
      if (main && code !== -3) { entry.error = message; update() }
    })
    contents.on('render-process-gone', (_event, details) => {
      entry.error = `Browser tab stopped (${details.reason}). Reload the page to recover.`
      this.place(null)
      update()
    })
    contents.on('before-input-event', (event, input) => {
      if (input.type !== 'keyDown' || !input.control) return
      const key = input.key.toLowerCase()
      if (input.alt && input.shift && (key === 'n' || key === 'b')) {
        event.preventDefault()
        if (!input.isAutoRepeat) this.emit('shortcut', key === 'n' ? 'cycleRail' : 'browserSidebar')
        return
      }
      if (input.alt) return
      const shortcut = key === 'l' ? 'address' : key === 't' ? (input.shift ? 'restoreTab' : 'newTab')
        : key === 'w' ? 'closeTab' : key === 'f' ? 'find' : key === 'tab' ? 'nextTab' : null
      if (shortcut) { event.preventDefault(); this.emit('shortcut', shortcut) }
    })
    return entry
  }

  private update(id: string, entry: ViewEntry) {
    const contents = entry.view.webContents
    if (contents.isDestroyed() || !this.views.has(id)) return
    const current = contents.getURL()
    const data: BrowserState = {
      id, url: allowedWebURL(current) ? current : entry.requested,
      title: contents.getTitle().slice(0, 240), private: entry.private,
      loading: contents.isLoadingMainFrame(),
      back: contents.navigationHistory.canGoBack(), forward: contents.navigationHistory.canGoForward(),
      error: entry.error,
    }
    this.emit('browser:state', data)
  }

  navigate(id: string, input: string, engine: Layout['engine'], privateMode: boolean) {
    const url = omnibox(input, engine)
    const entry = this.views.get(id) ?? this.create(id, privateMode)
    if (entry.private !== privateMode) throw new Error('Open a new tab to change browser session mode.')
    entry.requested = url
    void entry.view.webContents.loadURL(url).catch(error => {
      if (!this.views.has(id) || entry.requested !== url || error.code === 'ERR_ABORTED') return
      entry.error = String(error.message).slice(0, 700)
      this.update(id, entry)
    })
    this.update(id, entry)
  }

  place(target: { id: string; bounds: Electron.Rectangle } | null) {
    const next = target ? this.views.get(target.id)?.view : undefined
    if (this.active && this.active !== next) this.win.contentView.removeChildView(this.active)
    if (!next || !target) { this.active = undefined; return }
    const { width, height } = this.win.getContentBounds()
    const bounds = target.bounds
    const x = Math.min(width, bounds.x)
    const y = Math.min(height, Math.max(TITLEBAR_HEIGHT + ADDRESS_BAR_HEIGHT, bounds.y))
    if (next !== this.active) this.win.contentView.addChildView(next)
    this.active = next
    next.setBounds({
      x, y, width: Math.max(0, Math.min(bounds.x + bounds.width, width) - x),
      height: Math.max(0, Math.min(bounds.y + bounds.height, height) - y),
    })
  }

  async action(id: string, action: string) {
    const entry = this.views.get(id)
    if (!entry) return
    const contents = entry.view.webContents
    switch (action) {
      case 'back': if (contents.navigationHistory.canGoBack()) contents.navigationHistory.goBack(); break
      case 'forward': if (contents.navigationHistory.canGoForward()) contents.navigationHistory.goForward(); break
      case 'reload': contents.reload(); break
      case 'stop': contents.stop(); break
      case 'stopFind': contents.stopFindInPage('clearSelection'); break
      case 'zoomIn': contents.setZoomLevel(Math.min(5, contents.getZoomLevel() + 0.5)); break
      case 'zoomOut': contents.setZoomLevel(Math.max(-4, contents.getZoomLevel() - 0.5)); break
      case 'resetZoom': contents.setZoomLevel(0); break
      case 'external': await shell.openExternal(publicWebURL(contents.getURL()).href); break
    }
  }

  find(id: string, query: string) { this.views.get(id)?.view.webContents.findInPage(query) }

  async selection(id: string): Promise<{ url: string; text: string }> {
    const entry = this.views.get(id)
    if (!entry || this.active !== entry.view) throw new Error('Open the browser tab before sharing its selection.')
    const contents = entry.view.webContents
    const url = publicWebURL(contents.getURL()).href
    const text: unknown = await contents.executeJavaScriptInIsolatedWorld(1002, [{
      code: 'String(window.getSelection() ?? "").trim().slice(0, 4200)',
    }])
    if (contents.getURL() !== url || typeof text !== 'string' || !text.trim()) {
      throw new Error('Select text on the current page first.')
    }
    return { url, text }
  }

  close(id: string) {
    const entry = this.views.get(id)
    if (!entry) return
    if (this.active === entry.view) this.place(null)
    this.views.delete(id)
    entry.view.webContents.close({ waitForBeforeUnload: false })
  }

  async clear() {
    this.closeAll()
    await this.normal.clearData()
    await this.normal.clearCache()
    this.store.clearHistory()
  }

  closeAll() { for (const id of this.views.keys()) this.close(id) }
}
