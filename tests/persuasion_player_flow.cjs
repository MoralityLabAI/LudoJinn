const fs = require('fs');
const vm = require('vm');
const assert = require('assert');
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
vm.runInNewContext(code, {document});
assert.strictEqual(nodes.game.children.length, 16);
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
console.log('Player flow passed: original, branching, replay, counterfactual.');
