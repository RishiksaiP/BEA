import type { DesktopAPI } from '../shared'

declare global {
  interface Window { bea: DesktopAPI }
}

export const api = window.bea
export const request = api.request
export const message = (error: unknown) => (error instanceof Error ? error.message : String(error))
  .replace(/^Error invoking remote method '[^']+': (?:Error: )?/, '')
export const basename = (path: string) => path.split(/[\\/]/).at(-1) ?? path
