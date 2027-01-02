const fs=require('fs'),vm=require('vm'),assert=require('assert');
for (const rate of [24000,44100,48000]) {
 let P, events=[];
 class Base { constructor(){this.port={postMessage:m=>events.push(m)}} }
 vm.runInNewContext(fs.readFileSync('mic-worklet.js','utf8'),{AudioWorkletProcessor:Base,sampleRate:rate,registerProcessor:(_,p)=>P=p,Int16Array,Math});
 const w=new P(); w.port.onmessage({data:'auto-on'});
 for(let i=0;i<Math.ceil(rate*0.2/128);i++)w.process([[new Float32Array(128).fill(0.1)]]);
 assert(events.some(e=>e.type==='speech-start'));
 for(let i=0;i<Math.ceil(rate*0.45/128);i++)w.process([[new Float32Array(128)]]);
 assert(!events.some(e=>e.type==='stopped'), 'short resting pause must not end the turn');
 for(let i=0;i<Math.ceil(rate*0.15/128);i++)w.process([[new Float32Array(128).fill(0.1)]]);
 for(let i=0;i<Math.ceil(rate*0.45/128);i++)w.process([[new Float32Array(128)]]);
 assert(!events.some(e=>e.type==='stopped'), 'speaking resets the pause timer');
 for(let i=0;i<Math.ceil(rate*1.6/128);i++)w.process([[new Float32Array(128)]]);
 assert(!events.some(e=>e.type==='stopped'), 'default pause allows two seconds between sentences');
 for(let i=0;i<Math.ceil(rate*0.6/128);i++)w.process([[new Float32Array(128)]]);
 assert(events.some(e=>e.type==='audio')); assert(events.some(e=>e.type==='stopped'));
 w.port.onmessage({data:'auto-off'});events=[];
 for(let i=0;i<100;i++)w.process([[new Float32Array(128).fill(0.1)]]);
 assert.equal(events.length,0);
}
// A speaker echo can arrive at any sample offset, not just a multiple of 16.
{
 let P, events=[], seed=1;
 class Base { constructor(){this.port={postMessage:m=>events.push(m)}} }
 vm.runInNewContext(fs.readFileSync('mic-worklet.js','utf8'),{AudioWorkletProcessor:Base,sampleRate:24000,registerProcessor:(_,p)=>P=p,Int16Array,Float32Array,Math});
 const w=new P(); w.port.onmessage({data:'echo-filter-on'}); w.port.onmessage({data:'auto-on'}); w.port.onmessage({data:'playback-on'});
 let history=new Float32Array(7);
 for(let block=0;block<50;block++) {
  const ref=new Float32Array(128), mic=new Float32Array(128);
  for(let i=0;i<128;i++) { seed=(Math.imul(seed,1664525)+1013904223)>>>0; ref[i]=(seed/0x100000000-0.5)*0.4; }
  for(let i=0;i<128;i++) mic[i]=(i<7?history[i]:ref[i-7])*0.8;
  history=ref.slice(121);
  w.process([[mic],[ref]]);
 }
 assert(!events.some(e=>e.type==='speech-start'), 'delayed playback must not start a turn');
 for(let block=0;block<30;block++) w.process([[new Float32Array(128).fill(0.1)],[new Float32Array(128)]]);
 assert(events.some(e=>e.type==='speech-start'), 'independent speech can interrupt playback');
}
// Short streamed playback chunks must not reset an ongoing voice onset or turn.
{
 let P, events=[];
 class Base { constructor(){this.port={postMessage:m=>events.push(m)}} }
 vm.runInNewContext(fs.readFileSync('mic-worklet.js','utf8'),{AudioWorkletProcessor:Base,sampleRate:24000,registerProcessor:(_,p)=>P=p,Int16Array,Math});
 const w=new P(); w.port.onmessage({data:'auto-on'});
 for(let block=0;block<50;block++) {
  if(block%10===0) { w.port.onmessage({data:'playback-off'}); w.port.onmessage({data:'playback-on'}); }
  w.process([[new Float32Array(128).fill(0.1)],[new Float32Array(128)]]);
 }
 assert.equal(events.filter(e=>e.type==='speech-start').length,1, 'playback chunks must not reset barge-in');
 assert(events.some(e=>e.type==='audio'), 'barge-in audio must continue across playback transitions');
}
console.log('VAD start, pause, and microphone-off checks passed');
