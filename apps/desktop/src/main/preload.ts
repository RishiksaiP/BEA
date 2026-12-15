import { contextBridge, ipcRenderer } from 'electron'
import { requests } from '../shared'
import type { DesktopAPI, DesktopEvents } from '../shared'

const events = new Set<keyof DesktopEvents>([
  'job:event', 'browser:state', 'browser:popup', 'browser:download', 'terminal:output',
  'terminal:exit', 'shortcut',
])
const api: DesktopAPI = {
  request(channel, payload) {
    if (!Object.hasOwn(requests, channel)) return Promise.reject(new Error('Unsupported desktop request.'))
    return ipcRenderer.invoke(channel, payload)
  },
  on(channel, listener) {
    if (!events.has(channel)) throw new Error('Unsupported desktop event.')
    const receive = (_event: Electron.IpcRendererEvent, data: DesktopEvents[typeof channel]) => listener(data)
    ipcRenderer.on(channel, receive)
    return () => ipcRenderer.removeListener(channel, receive)
  },
}
contextBridge.exposeInMainWorld('bea', api)
