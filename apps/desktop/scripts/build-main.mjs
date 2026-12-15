import { build } from 'esbuild'

await build({
  entryPoints: { main: 'src/main/index.ts', preload: 'src/main/preload.ts' },
  outdir: 'out',
  outExtension: { '.js': '.cjs' },
  bundle: true,
  platform: 'node',
  format: 'cjs',
  target: 'node24',
  external: ['electron', 'node-pty'],
})
