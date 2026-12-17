import {readFile} from 'node:fs/promises';
import {fileURLToPath} from 'node:url';
import {build} from 'esbuild';

const here = url => fileURLToPath(new URL(url, import.meta.url));
const license = await readFile(here('./node_modules/three/LICENSE'), 'utf8');
await build({
  entryPoints: [here('./scene3d.js')],
  outfile: here('../../.runtime/route-replay-3d.js'),
  bundle: true,
  format: 'iife',
  minify: true,
  legalComments: 'inline',
  banner: {js: `/* Three.js\n${license.trim()}\n*/`},
});
