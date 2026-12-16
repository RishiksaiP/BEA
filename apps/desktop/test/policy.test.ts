import { strict as assert } from 'node:assert'
import { chmod, mkdtemp, readFile, rm, symlink, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import path from 'node:path'
import { test } from 'node:test'
import { Project, projectParts } from '../src/main/project.ts'
import { allowedWebURL, omnibox } from '../src/main/web-policy.ts'

test('web navigation accepts public targets and fails closed on local or privileged schemes', () => {
  for (const rejected of [
    'file:///C:/Windows/win.ini', 'bea-app://desktop/index.html', 'javascript:alert(1)',
    'http://[::1]/', 'http://0177.0.0.1/', 'http://2130706433/', 'https://a.localhost./',
    'https://router.home/', 'https://sub.local/', 'https://user@www.example.com/',
  ]) assert.equal(allowedWebURL(rejected), false, rejected)
  assert.equal(omnibox('docs.python.org/3/', 'duckduckgo'), 'https://docs.python.org/3/')
  assert.equal(omnibox('Windows privacy', 'duckduckgo'), 'https://duckduckgo.com/?q=Windows+privacy')
  assert.throws(() => omnibox('file:///C:/Windows/win.ini', 'duckduckgo'))
  assert.throws(() => omnibox('localhost:11434', 'duckduckgo'))
})

test('rejects traversal, special Windows device paths and repository control metadata', () => {
  for (const invalid of ['../secret', '/test', 'public//page', 'foo/', 'C:/test', 'foo\\bar',
    '.git/config', 'old/PRN.jpg', 'name:ads', 'folder./file', 'COM¹.txt']) {
    assert.throws(() => projectParts(invalid), invalid)
  }
  assert.deepEqual(projectParts('src/bea/agent.py'), ['src', 'bea', 'agent.py'])
})

test('file editing preserves bytes, rejects stale saves and denies directory junctions', async () => {
  const root = await mkdtemp(path.join(tmpdir(), 'bea-project-'))
  const unrelated = await mkdtemp(path.join(tmpdir(), 'bea-unrelated-'))
  try {
    const project = await Project.open(root)
    const file = path.join(root, 'source.py')
    await writeFile(file, '\uFEFFa = 1\r\n')
    const loaded = await project.read('source.py')
    assert.equal(loaded.bom, true)
    assert.equal(loaded.text, 'a = 1\r\n')
    const saved = await project.save('source.py', loaded.revision, 'a = 2\r\n')
    assert.equal(await readFile(file, 'utf8'), '\uFEFFa = 2\r\n')
    await assert.rejects(project.save('source.py', loaded.revision, 'a = 3\r\n'), /changed on disk/)
    assert.equal((await project.read('source.py')).revision, saved.revision)
    await project.saveAs('copy.py', saved.text, saved.bom)
    assert.deepEqual(await readFile(path.join(root, 'copy.py')), await readFile(file))
    await assert.rejects(project.saveAs('source.py', 'replacement', false), { code: 'EEXIST' })
    await chmod(file, 0o444)
    try {
      assert.equal((await project.fileInfo('source.py')).writable, false)
      await assert.rejects(project.save('source.py', saved.revision, 'replacement'), /read-only/)
    } finally { await chmod(file, 0o644) }
    await writeFile(path.join(unrelated, 'secret.txt'), 'unrelated')
    await symlink(unrelated, path.join(root, 'junction'), process.platform === 'win32' ? 'junction' : 'dir')
    await assert.rejects(project.read('junction/secret.txt'), /Linked/)
    await assert.rejects(project.createFile('junction/new.txt'), /Linked/)
    await assert.rejects(project.createFolder('junction/new'), /Linked/)
    await project.createFolder('docs')
    assert.equal((await project.fileInfo('docs')).directory, true)
    assert.equal((await project.fileInfo('source.py')).size, Buffer.byteLength('\uFEFFa = 2\r\n'))
    await assert.rejects(project.createFile('source.py'), { code: 'EEXIST' })
    await project.createFile('new.txt')
    const added = await project.read('new.txt')
    await assert.rejects(project.renameFile('new.txt', 'source.py', added.revision), { code: 'EEXIST' })
    await project.renameFile('new.txt', 'renamed.txt', added.revision)
    await assert.rejects(project.read('new.txt'), { code: 'ENOENT' })
    await writeFile(path.join(root, 'renamed.txt'), 'external bytes')
    await assert.rejects(project.deleteFile('renamed.txt', added.revision), /changed on disk/)
    const renamed = await project.read('renamed.txt')
    assert.equal(await project.revealFile('renamed.txt'), path.join(project.root, 'renamed.txt'))
    await project.deleteFile('renamed.txt', renamed.revision)
    await assert.rejects(project.read('renamed.txt'), { code: 'ENOENT' })
  } finally {
    // Delete only the isolated test directories created above.
    assert.ok(root.startsWith(path.join(tmpdir(), 'bea-project-')))
    assert.ok(unrelated.startsWith(path.join(tmpdir(), 'bea-unrelated-')))
    await rm(root, { recursive: true, force: true })
    await rm(unrelated, { recursive: true, force: true })
  }
})
