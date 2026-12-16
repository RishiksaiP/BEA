import { strict as assert } from 'node:assert'
import { test } from 'node:test'
import { layout } from '../src/shared.ts'

test('the existing SQLite layout gains independent browser defaults without resetting saved panels', () => {
  const tab = {
    id: '4842125d-784c-4c68-ab9a-dcf7064c862b', kind: 'browser', title: 'Docs',
    url: 'https://docs.python.org/',
  }
  const legacy = {
    tabs: [tab], active: tab.id, split: null,
    conversation: '0132c4d5-e68e-4571-bd89-4bf478ce32b4',
    side: true, assistant: true, terminal: false, sidebarWidth: 275,
    assistantWidth: 338, terminalHeight: 150, artwork: false,
    wrap: false, minimap: true, engine: 'brave',
  }
  const restored = layout.parse(legacy)
  for (const [key, value] of Object.entries(legacy)) {
    assert.deepEqual(restored[key as keyof typeof restored], value)
  }
  assert.equal(restored.rail, 'compact')
  assert.equal(restored.browserSide, false)
  assert.equal(restored.browserAssistant, false)
  assert.equal(restored.browserTerminal, false)
  assert.equal(layout.parse({ ...restored, rail: 'hidden', browserSide: true }).browserSide, true)
})
