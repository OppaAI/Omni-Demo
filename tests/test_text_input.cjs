const fs = require('fs'), path = require('path'), vm = require('vm'), assert = require('assert');
const html = fs.readFileSync(path.join(__dirname, '..', 'index.html'), 'utf8');
assert(html.includes('id="text-form"') && html.includes('maxlength="2000"'));
const code = html.split("$('text-form').addEventListener('submit', async event => {")[1].split("\nconst microphoneButton = $('microphone');")[0];
let submit;
const sent = [], worklet = [], bubbles = [], input = {value:'  Hi Aiko!  '};
const state = {live:true, starting:false, voiceTurn:3, turn:3, busy:false, proactiveArmed:false,
  mic:{}, worklet:{port:{postMessage: x => worklet.push(x)}},
  ws:{readyState:1, send: value => sent.push(JSON.parse(value))}};
const ctx = {state, WebSocket:{OPEN:1}, input, vrm:null, waveT:-1,
  $: id => id === 'text-form' ? {addEventListener: (_, fn) => submit = fn} : input,
  liveCameraFrame: () => 'frame', stopPlayback(){}, setEmotion(){}, bubble: (...args) => bubbles.push(args),
  system: text => {throw new Error(text)}, streamingBubble:null, replySources:[], currentUserBubble:null, replyEmotion:null};
vm.runInNewContext("$('text-form').addEventListener('submit', async event => {" + code, ctx);
(async () => {
  await submit({preventDefault(){}});
  assert.equal(sent[0].type, 'text_turn'); assert.equal(sent[0].text, 'Hi Aiko!');
  assert.equal(sent[0].turn_id, 4); assert.equal(sent[0].image, 'frame');
  assert.deepEqual(worklet, ['auto-off', 'auto-on']); assert.equal(state.voiceTurn, null);
  assert.equal(input.value, ''); assert.equal(bubbles[0][2], 'Hi Aiko!');
  console.log('typed message submission and voice interruption passed');
})().catch(e => { console.error(e); process.exitCode = 1; });
