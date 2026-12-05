'use strict';
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const zlib = require('node:zlib');
const v8 = require('node:v8');
const assert = require('node:assert/strict');
const dir = __dirname;
const source = fs.readFileSync(path.join(dir, '..', 'cortical_language.js'), 'utf8');
const anchor = 'c.train(sets.train);';
assert.equal(source.split(anchor).length, 2);
const outputDir = path.join(dir,'restored');
fs.mkdirSync(outputDir, {recursive:true});
const argv = ['node','cortical_language.js', ...['train','extra','dev','test'].map(k => path.join(dir,'data', k+'.conllu'))];
function checkpoint(c, alphabet, hist, sets, Cortex) {
  const file = path.join(outputDir, 'v12-width-' + c.width + '.v8.gz');
  const keys = ['pre','g','uses','out','sum','events','rewires','updates'];
  const state = Object.fromEntries(keys.map(k=>[k,c[k]]));
  const payload = {format:1,width:c.width,K:6,L:2,alphabet, hist: Array.from(hist),state};
  fs.writeFileSync(file,zlib.gzipSync(v8.serialize(payload)));
  const saved = v8.deserialize(zlib.gunzipSync(fs.readFileSync(file)));
  const rebuilt = new Cortex(saved.width);
  Object.assign(rebuilt,saved.state);
  assert.deepEqual(Array.from(saved.hist),Array.from(hist));
  assert.deepEqual(Array.from(saved.alphabet),Array.from(alphabet));
  assert.deepEqual(rebuilt.evaluate(sets.test),c.evaluate(sets.test));
}
const runtime = {require,process:{argv},checkpoint, console:{log:s=>fs.writeFileSync(path.join(outputDir,'v12-results.json'),s+'\n')}, Int32Array,Uint8Array,Uint32Array,Float64Array};
vm.runInNewContext(source.replace(anchor,anchor+'checkpoint(c,alphabet,hist,sets,Cortex);'), runtime);
