import { isIP } from 'node:net'

export function publicWebURL(input: string): URL {
  const url = new URL(input)
  const host = url.hostname.replace(/\.$/, '')
  if (!['https:', 'http:'].includes(url.protocol) || url.username || url.password || isIP(host)
    || host.startsWith('[') || !host.includes('.')
    || /(?:^|\.)(?:localhost|local|internal|lan|home|test|invalid|onion)$/.test(host)) {
    throw new Error('Use a public HTTP or HTTPS website without embedded credentials.')
  }
  return url
}

export function allowedWebURL(value: string): boolean {
  try { publicWebURL(value); return true } catch { return false }
}

export function omnibox(input: string, engine: 'duckduckgo' | 'brave' | 'google'): string {
  const address = input.trim()
  if (/^(?:[a-z]:[\\/]|[\\/]|localhost(?=[:/?#]|$)|\[)/i.test(address)) {
    throw new Error('Use a public HTTP or HTTPS website without embedded credentials.')
  }
  if (/^[\w+.-]+:/.test(address) && !/^[a-z0-9.-]+:\d+(?:[/?]|$)/i.test(address)) {
    return publicWebURL(address).href
  }
  if (/^(?:[^\s/]+\.[^\s/]+|localhost)(?:[/?#]|$)/i.test(address)) {
    return publicWebURL(`https://${address}`).href
  }
  const engines = {
    duckduckgo: 'https://duckduckgo.com/',
    brave: 'https://search.brave.com/search',
    google: 'https://www.google.com/search',
  }
  const search = new URL(engines[engine])
  search.searchParams.set('q', address)
  return search.href
}
