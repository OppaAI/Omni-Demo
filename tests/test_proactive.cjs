const fs = require('fs');
const vm = require('vm');
const path = require('path');
const assert = require('assert');
const html = fs.readFileSync(path.join(__dirname, '..', 'index.html'), 'utf8');
const fragment = html.split("const proactiveButton = $('proactive');")[1].split("const liveCameraButton = $('live-camera');")[0];
let now = 100000, timer, click, sent = [];
const button = {addEventListener: (_, fn) => click = fn, setAttribute() {}};
const state = {live: true, proactive: false, proactiveArmed: true, busy: false,
  quietSince: 0, lastProactive: 0, turn: 1,
  ws: {readyState: 1, send: s => sent.push(JSON.parse(s))}};
const ctx = {state, proactiveButton: button, Date: {now: () => now}, WebSocket: {OPEN: 1},
  setInterval: fn => timer = fn, $: () => ({value: 'en'}), liveCameraFrame: () => 'frame',
  streamingBubble: null, currentUserBubble: null, replySources: []};
vm.runInNewContext(fragment, ctx);
click(); now += 29999; timer(); assert.equal(sent.length, 0);
now++; state.busy = true; timer(); assert.equal(sent.length, 0);
state.busy = false; timer(); assert.equal(sent.length, 1);
assert.equal(sent[0].type, 'proactive_turn'); assert.equal(sent[0].image, 'frame');
state.busy = false; now += 120000; timer(); assert.equal(sent.length, 1);
state.proactiveArmed = true; state.quietSince = now; timer(); assert.equal(sent.length, 1);
now += 30000; timer(); assert.equal(sent.length, 2);
click(); state.proactiveArmed = true; state.busy = false; now += 120000; timer(); assert.equal(sent.length, 2);
console.log('proactive timing, busy state, one follow-up per turn, and opt-out passed');
