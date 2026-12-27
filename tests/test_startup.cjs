const fs = require('fs'), path = require('path'), vm = require('vm'), assert = require('assert');
const html = fs.readFileSync(path.join(__dirname, '..', 'index.html'), 'utf8');
assert(html.includes('proactive: true'));
assert(html.includes('previousBowT < BOW_DUR && bowT >= BOW_DUR) void startConversation()'));
assert(!html.includes('id="talk"'));
const code = html.split('async function startConversation() {')[1].split("microphoneButton.addEventListener('click'")[0];
async function check(blocked) {
  const sent = [], messages = [], load = {}, worklet = [];
  const state = {starting:false, live:false, busy:false, turn:0, ctx:{state:blocked ? 'suspended' : 'running', resume:() => blocked ? new Promise(() => {}) : Promise.resolve()},
    ws:{send: s => sent.push(JSON.parse(s))}, worklet:{port:{postMessage: m => worklet.push(m)}}};
  let stopped = false;
  const microphoneButton = {hidden:true, classList:{add(){}, remove(){}}, textContent:''};
  const ctx = {state, microphoneButton, ensureCtx(){}, micSetup:async () => {}, connect:async () => {},
    system: m => messages.push(m), stopConversation: () => {stopped = true; microphoneButton.hidden = false;},
    $: () => load, setTimeout: fn => { if (blocked) queueMicrotask(fn); }};
  vm.createContext(ctx);
  const start = vm.runInContext('(async function startConversation() {' + code + ')', ctx);
  await start();
  if (blocked) { assert(stopped); assert(!microphoneButton.hidden); assert.match(messages[0], /Tap Enable/); }
  else { assert(state.live); assert.equal(sent[0].type, 'greeting'); assert.deepEqual(worklet, ['auto-on']); assert(!microphoneButton.hidden); }
  assert.equal(state.starting, false);
}
(async () => {await check(false); await check(true); console.log('automatic startup and blocked-audio fallback passed');})().catch(e => {console.error(e); process.exitCode = 1;});
