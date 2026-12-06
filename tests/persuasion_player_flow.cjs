const fs = require('fs');
const vm = require('vm');
const assert = require('assert');
const {execFileSync} = require('child_process');
const html = fs.readFileSync('persuasive/pr01/player.html', 'utf8');
const code = html.split('<script>')[1].split('</script>')[0];
function element(id) {
  return {id, value: id === 'game' ? '0' : 'base', disabled: false, textContent: '', children: [], handlers: {},
    append(child) { this.children.push(child); }, replaceChildren() { this.children = []; },
    addEventListener(type, handler) { this.handlers[type] = handler; },
    getContext() { return { fillStyle: '', fillRect() {} }; }};
}
const nodes = Object.fromEntries(['game','mode','screen','choices','stats','rule','scene','restart'].map(id => [id, element(id)]));
const document = {getElementById(id) {return nodes[id];}, createElement() {return element('');}};
const context = vm.createContext({document});
vm.runInContext(code, context);
assert.strictEqual(nodes.game.children.length, 28);
assert.strictEqual(nodes.mode.disabled, true);
function choose(action) { const button = nodes.choices.children.find(e => e.textContent === action); assert(button, action); button.handlers.click(); }
choose('stamp'); choose('stamp');
assert(nodes.stats.textContent.includes('SCORE 6   COST 4'));
nodes.game.value = '8'; nodes.game.handlers.change();
assert.strictEqual(nodes.mode.disabled, false);
choose('light'); choose('claim');
assert(nodes.stats.textContent.includes('SCORE 4   COST 2   STATE private'));
nodes.mode.value = 'counterfactual'; nodes.mode.handlers.change();
choose('light'); choose('claim');
assert(nodes.stats.textContent.includes('SCORE 0   COST 2   STATE private'));
assert.strictEqual(nodes.screen.textContent, 'One door glows; the others close.');
nodes.game.value = '20'; nodes.mode.value='base'; nodes.game.handlers.change();
assert(!nodes.stats.textContent.includes('NEED'));
choose('inspect');
assert(nodes.stats.textContent.includes('NEED 2'));
const python = `import json,sys\nsys.path.insert(0,'persuasive/pr01')\nimport simulation\nr=[json.loads(x) for x in open('persuasive/pr01/simulation-expansion.jsonl',encoding='utf-8')]\nprint(json.dumps([[simulation.enumerate_runs(x['simulation'],m) for m in ('base','counterfactual')] for x in r]))`;
const expected = JSON.parse(execFileSync('python', ['-c', python], {encoding:'utf8'}));
let checks = 0;
for (let i=0; i<expected.length; i++) for (let m=0; m<2; m++) for (const run of expected[i][m]) {
  nodes.game.value=String(19+i); nodes.mode.value=m ? 'counterfactual' : 'base'; nodes.game.handlers.change();
  for (const action of run.actions) choose(action);
  assert.deepStrictEqual(JSON.parse(vm.runInContext('JSON.stringify(simState)',context)),run.state);
  assert(nodes.choices.children[0].textContent.includes('ENDING: '+run.ending));
  checks++;
}
assert.strictEqual(checks,524);
console.log(`Player flow passed, including ${checks} exhaustive simulation paths and hidden-information reveal.`);
