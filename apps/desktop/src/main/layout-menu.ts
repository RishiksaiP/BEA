import { Menu, type BrowserWindow, type MenuItemConstructorOptions } from 'electron'
import type { z } from 'zod'
import { sections, type LayoutChoice, type Rail, type requests } from '../shared'

type MenuState = z.output<(typeof requests)['window:layout']>

export function showLayoutMenu(window: BrowserWindow, state: MenuState): Promise<LayoutChoice | null> {
  return new Promise(resolve => {
    let selection: LayoutChoice | null = null
    const choose = (choice: LayoutChoice) => () => { selection = choice }
    const chat = state.section === 'Chat'
    const browser = state.section === 'Browser'
    const railModes: { label: string; rail: Rail }[] = [
      { label: 'Expanded', rail: 'expanded' },
      { label: 'Compact', rail: 'compact' },
      { label: 'Hidden', rail: 'hidden' },
    ]
    const template: MenuItemConstructorOptions[] = [
      { label: 'Go to', submenu: sections.map(section => ({
        label: section, type: 'radio', checked: section === state.section, click: choose({ section }),
      })) },
      { label: 'Navigation rail', submenu: railModes.map(({ label, rail }) => ({
        label, type: 'radio', checked: state.rail === rail, click: choose({ rail }),
      })) },
      { type: 'separator' },
      {
        label: browser ? 'Browser sidebar' : chat ? 'Conversations' : 'Project sidebar',
        type: 'checkbox', checked: state.sidebar, click: choose({ panel: 'sidebar' }),
      },
      { label: 'BEA assistant', type: 'checkbox', checked: state.assistant, enabled: !chat, click: choose({ panel: 'assistant' }) },
      { label: 'Terminal drawer', type: 'checkbox', checked: state.terminal, enabled: !chat, click: choose({ panel: 'terminal' }) },
      { label: 'Split workspace', type: 'checkbox', checked: state.split, enabled: state.canSplit, click: choose({ panel: 'split' }) },
      { type: 'separator' },
      { label: 'Diagnostics', submenu: [
        { label: state.status, enabled: false },
        { label: state.model || 'Local model status is shown after a request', enabled: false },
        ...(state.cursor ? [{ label: state.cursor, enabled: false }] : []),
      ] },
    ]
    const { width } = window.getContentBounds()
    Menu.buildFromTemplate(template).popup({
      window, x: Math.max(0, Math.min(state.x, width - 220)), y: state.y,
      callback: () => resolve(selection),
    })
  })
}
