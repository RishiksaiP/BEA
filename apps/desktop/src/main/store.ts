import { DatabaseSync } from 'node:sqlite'
import { layout, requests } from '../shared'
import type { Conversation, HistoryEntry, Layout } from '../shared'

export class Store {
  private db: DatabaseSync

  constructor(filename: string) {
    this.db = new DatabaseSync(filename)
    this.db.exec(`
      PRAGMA busy_timeout=3000;
      PRAGMA journal_mode=WAL;
      CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY, value TEXT NOT NULL);
      CREATE TABLE IF NOT EXISTS conversations (
        scope TEXT NOT NULL, id TEXT NOT NULL, value TEXT NOT NULL, updated INTEGER NOT NULL,
        PRIMARY KEY (scope, id)
      );
      CREATE TABLE IF NOT EXISTS pages (
        kind TEXT NOT NULL, url TEXT NOT NULL, title TEXT NOT NULL, time INTEGER NOT NULL,
        PRIMARY KEY (kind, url)
      );
    `)
  }

  get(key: string): unknown {
    const row = this.db.prepare('SELECT value FROM settings WHERE key=?').get(key)
    return row ? JSON.parse(String(row.value)) : null
  }

  set(key: string, value: unknown) {
    this.db.prepare('INSERT OR REPLACE INTO settings VALUES (?, ?)').run(key, JSON.stringify(value))
  }

  readLayout(scope: string): Layout | null {
    const value = layout.safeParse(this.get(`layout:${scope}`))
    return value.success ? value.data : null
  }

  recent(): string[] {
    const roots = this.get('recent')
    return Array.isArray(roots) ? roots.filter(item => typeof item === 'string').slice(0, 12) : []
  }

  select(root: string) {
    this.set('root', root)
    this.set('recent', [root, ...this.recent().filter(item => item !== root)].slice(0, 12))
  }

  conversations(scope: string): Conversation[] {
    const rows = this.db.prepare('SELECT value FROM conversations WHERE scope=? ORDER BY updated DESC LIMIT 50')
      .all(scope)
    return rows.flatMap(row => {
      const value = requests['chat:save'].safeParse(JSON.parse(String(row.value)))
      return value.success ? [value.data] : []
    })
  }

  saveConversation(scope: string, value: Conversation) {
    const serialized = JSON.stringify(value)
    if (Buffer.byteLength(serialized) > 500_000) throw new Error('This conversation is too large to save.')
    this.db.prepare('INSERT OR REPLACE INTO conversations VALUES (?, ?, ?, ?)')
      .run(scope, value.id, serialized, Date.now())
  }

  page(kind: 'history' | 'bookmark', url: string, title: string): void {
    this.db.prepare('INSERT OR REPLACE INTO pages VALUES (?, ?, ?, ?)').run(kind, url, title, Date.now())
    if (kind === 'history') this.db.prepare(`
      DELETE FROM pages WHERE kind='history' AND url IN
      (SELECT url FROM pages WHERE kind='history' ORDER BY time DESC LIMIT -1 OFFSET 1500)
    `).run()
  }

  pages(kind: 'history' | 'bookmark'): HistoryEntry[] {
    return this.db.prepare('SELECT url, title, time FROM pages WHERE kind=? ORDER BY time DESC LIMIT 200')
      .all(kind).map(row => ({ url: String(row.url), title: String(row.title), time: Number(row.time) }))
  }

  clearHistory() { this.db.exec("DELETE FROM pages WHERE kind='history'") }
  close() { this.db.close() }
}
