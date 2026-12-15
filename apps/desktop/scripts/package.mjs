import { packager } from '@electron/packager'
import { flipFuses, FuseV1Options, FuseVersion } from '@electron/fuses'
import { execFileSync } from 'node:child_process'
import { lstat, mkdir, realpath } from 'node:fs/promises'
import { createRequire } from 'node:module'
import path from 'node:path'
import { fileURLToPath } from 'node:url'

const require = createRequire(import.meta.url)
const electronVersion = require('../package.json').devDependencies.electron
const source = path.resolve(fileURLToPath(new URL('../', import.meta.url)))
const release = path.join(source, 'release')
const destination = path.join(release, 'BEA Desktop-win32-x64')
const archive = path.join(release, 'BEA-Desktop-win32-x64.zip')
await mkdir(release, { recursive: true })
for (const target of [release, destination, archive]) {
  const exists = await lstat(target).then(() => true, error => {
    if (error.code === 'ENOENT') return false
    throw error
  })
  if (exists && (await realpath(target)).toLowerCase() !== target.toLowerCase()) {
    throw new Error(`Packaging output points outside its expected directory: ${target}`)
  }
}
const ignored = /^\/(?:src|test|scripts|assets|release|\.gitignore|tsconfig\.json|vite\.config\.ts|backend\.py)(?:\/|$)/
const icon = path.join(source, 'assets', 'bea-spade.ico')
const [directory] = await packager({
  dir: source, name: 'BEA Desktop', executableName: 'BEA Desktop',
  electronVersion, platform: 'win32', arch: 'x64', out: release, overwrite: true,
  icon, asar: { unpackDir: '**/node-pty/**' },
  extraResource: [path.join(source, 'backend.py'), icon],
  ignore: file => ignored.test(file.replaceAll('\\', '/')) || /\.pdb$/i.test(file),
  win32metadata: {
    CompanyName: 'BEA', FileDescription: 'BEA Desktop Workspace', ProductName: 'BEA Desktop',
  },
})
await flipFuses(path.join(directory, 'BEA Desktop.exe'), {
  version: FuseVersion.V1,
  [FuseV1Options.RunAsNode]: false,
  [FuseV1Options.EnableNodeOptionsEnvironmentVariable]: false,
  [FuseV1Options.EnableNodeCliInspectArguments]: false,
  [FuseV1Options.OnlyLoadAppFromAsar]: true,
})
const tar = path.join(process.env.SystemRoot ?? 'C:\\Windows', 'System32', 'tar.exe')
execFileSync(tar, ['-a', '-c', '-f', archive,
  '-C', path.dirname(directory), path.basename(directory)], { stdio: 'inherit' })
