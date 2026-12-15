import { z } from 'zod'

export const TITLEBAR_HEIGHT = 38
export const ADDRESS_BAR_HEIGHT = 36
export const sections = ['Chat', 'Code', 'Browser', 'Files', 'Projects', 'Tools', 'Activity', 'Memory', 'Settings'] as const
const section = z.enum(sections)
const rail = z.enum(['expanded', 'compact', 'hidden'])
const panel = z.enum(['sidebar', 'assistant', 'terminal', 'split'])
export type Section = z.infer<typeof section>
export type Rail = z.infer<typeof rail>
export type LayoutChoice = { section: Section } | { rail: Rail } | { panel: z.infer<typeof panel> }

const id = z.string().uuid()
const rel = z.string().max(1024)
const text = z.string().max(1_048_576)
const digest = z.string().regex(/^[a-f0-9]{64}$/)
export const messages = z.array(z.object({
  role: z.enum(['user', 'assistant']),
  content: z.string().max(64_000),
})).max(40)
export const tab = z.object({
  id, kind: z.enum(['code', 'browser', 'chat']), title: z.string().max(240),
  path: rel.optional(), url: z.string().max(4096).optional(), pinned: z.boolean().optional(),
})
export const layout = z.object({
  tabs: z.array(tab).max(40), active: id.nullable(), split: id.nullable(),
  conversation: id, side: z.boolean(), assistant: z.boolean(), terminal: z.boolean(),
  sidebarWidth: z.number().int().min(170).max(440),
  section: section.optional(), rail: rail.default('compact'),
  browserSide: z.boolean().default(false), chatSide: z.boolean().default(true),
  browserAssistant: z.boolean().default(false), browserTerminal: z.boolean().default(false),
  browserSidebarWidth: z.number().int().min(170).max(440).default(227),
  assistantWidth: z.number().int().min(260).max(600),
  terminalHeight: z.number().int().min(130).max(500),
  artwork: z.boolean(), wrap: z.boolean(), minimap: z.boolean(),
  engine: z.enum(['duckduckgo', 'brave', 'google']),
})
const conversation = z.object({ id, title: z.string().min(1).max(120), messages })
const rect = z.object({
  x: z.number().int().min(0).max(16000), y: z.number().int().min(0).max(16000),
  width: z.number().int().min(0).max(16000), height: z.number().int().min(0).max(16000),
})
const webAction = z.enum(['back', 'forward', 'reload', 'stop', 'zoomIn', 'zoomOut', 'resetZoom',
  'stopFind', 'external'])
const digestPath = z.object({ path: rel, revision: digest, content: text })
const job = z.object({ id, seq: z.number().int().positive() })
export const jobEvent = z.discriminatedUnion('kind', [
  job.extend({ kind: z.literal('model'), model: z.string(), revision: z.string(), quantization: z.string() }),
  job.extend({ kind: z.literal('delta'), text: z.string() }),
  job.extend({ kind: z.literal('created'), task: id }),
  job.extend({ kind: z.literal('dispatch'), step: z.number().int(), tool: z.string(), detail: z.string() }),
  job.extend({ kind: z.literal('step'), step: z.number().int(), tool: z.string(), detail: z.string(),
    success: z.boolean(), files: z.array(rel), verification: z.string().nullable() }),
  job.extend({ kind: z.literal('done'), outcome: z.string(), detail: z.string().optional() }),
  job.extend({ kind: z.literal('error'), detail: z.string() }),
])
export const requests = {
  'state:load': z.null(),
  'state:save': layout,
  'chat:list': z.null(),
  'chat:save': conversation,
  'chat:send': z.object({ id, messages }),
  'job:stop': id,
  'task:pick': z.null(),
  'task:run': z.object({ id, token: id, description: z.string().trim().min(1).max(12_000),
    command: z.number().int().min(0).max(255), approvals: z.array(z.string().max(32)).max(8) }),
  'task:history': z.null(),
  'memory:recall': z.object({ token: id, query: z.string().trim().min(1).max(256) }),
  'research:fetch': z.object({ url: z.string().url().max(2048) }),
  'project:pick': z.null(),
  'project:open': z.string().max(1024),
  'files:list': rel,
  'files:read': rel,
  'files:save': digestPath,
  'editor:dirty': z.boolean(),
  'files:search': z.string().trim().min(1).max(240),
  'files:grep': z.string().trim().min(1).max(240),
  'git:status': z.null(),
  'git:branch': z.null(),
  'git:original': rel,
  'window:toggleMaximize': z.null(),
  'window:layout': z.object({
    x: z.number().int().min(0).max(16000), y: z.number().int().min(0).max(16000),
    section, rail, sidebar: z.boolean(), assistant: z.boolean(), terminal: z.boolean(),
    split: z.boolean(), canSplit: z.boolean(),
    status: z.enum(['Ready', 'Chat running', 'Task running']),
    model: z.string().max(300), cursor: z.string().max(64),
  }),
  'browser:navigate': z.object({ id, input: z.string().trim().min(1).max(4096), engine: layout.shape.engine,
    private: z.boolean() }),
  'browser:place': z.object({ id, bounds: rect }).nullable(),
  'browser:act': z.object({ id, action: webAction }),
  'browser:find': z.object({ id, query: z.string().trim().min(1).max(256) }),
  'browser:selection': id,
  'browser:close': id,
  'browser:history': z.null(),
  'browser:bookmark': z.object({ url: z.string().max(4096), title: z.string().max(240) }),
  'browser:clear': z.null(),
  'terminal:open': z.object({ cols: z.number().int().min(2).max(600), rows: z.number().int().min(1).max(300) }),
  'terminal:resize': z.object({ cols: z.number().int().min(2).max(600), rows: z.number().int().min(1).max(300) }),
  'terminal:input': z.string().max(65_536),
  'terminal:close': z.null(),
} as const

export interface BrowserState {
  id: string
  url: string
  title: string
  loading: boolean
  back: boolean
  forward: boolean
  private: boolean
  error?: string
  icon?: string
}
export interface EngagementSummary {
  token: string
  name: string
  path: string
  profile: string
  workspace: string
  tools: string[]
  commands: string[][]
  allowedCommands: string[][]
  approvals: string[]
  writable: string[] | null
  writeFiles: boolean
  documents: string[]
  maxSteps: number
}
export interface ResearchDocument {
  source_url: string
  title: string | null
  retrieved_at: string
  sha256: string
  text: string
}
export interface DesktopEvents {
  'job:event': z.infer<typeof jobEvent>
  'browser:state': BrowserState
  'browser:popup': { id: string; url: string; private: boolean }
  'browser:download': { name: string; status: string; received: number; total: number }
  'terminal:output': string
  'terminal:exit': number
  'shortcut': 'address' | 'newTab' | 'closeTab' | 'restoreTab' | 'find' | 'nextTab' | 'cycleRail' | 'browserSidebar'
}
export type Layout = z.infer<typeof layout>
export type Tab = z.infer<typeof tab>
export type Conversation = z.infer<typeof conversation>
export type Request = keyof typeof requests
export interface FileEntry { name: string; path: string; directory: boolean }
export interface FileContent { text: string; revision: string; bom: boolean }
export interface FileMatch { path: string; line: number; excerpt: string }
export interface HistoryEntry { url: string; title: string; time: number }
export interface Replies {
  'state:load': { root: string | null; recent: string[]; layout: Layout | null }
  'state:save': void
  'chat:list': Conversation[]
  'chat:save': void
  'chat:send': void
  'job:stop': void
  'task:pick': EngagementSummary | null
  'task:run': void
  'task:history': { task_id: string; engagement: string; status: string; steps: number }[]
  'memory:recall': string[]
  'research:fetch': ResearchDocument
  'project:pick': string | null
  'project:open': string
  'files:list': FileEntry[]
  'files:read': FileContent
  'files:save': FileContent
  'editor:dirty': void
  'files:search': string[]
  'files:grep': FileMatch[]
  'git:status': Record<string, string>
  'git:branch': string | null
  'git:original': string
  'window:toggleMaximize': void
  'window:layout': LayoutChoice | null
  'browser:navigate': void
  'browser:place': void
  'browser:act': void
  'browser:find': void
  'browser:selection': { url: string; text: string }
  'browser:close': void
  'browser:history': { history: HistoryEntry[]; bookmarks: HistoryEntry[] }
  'browser:bookmark': void
  'browser:clear': void
  'terminal:open': void
  'terminal:resize': void
  'terminal:input': void
  'terminal:close': void
}
export interface DesktopAPI {
  request<K extends Request>(channel: K, payload: z.input<(typeof requests)[K]>): Promise<Replies[K]>
  on<K extends keyof DesktopEvents>(channel: K, listener: (data: DesktopEvents[K]) => void): () => void
}
