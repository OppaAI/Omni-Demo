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
 for(let i=0;i<Math.ceil(rate*0.8/128);i++)w.process([[new Float32Array(128)]]);
 assert(events.some(e=>e.type==='audio')); assert(events.some(e=>e.type==='stopped'));
 w.port.onmessage({data:'auto-off'});events=[];
 for(let i=0;i<100;i++)w.process([[new Float32Array(128).fill(0.1)]]);
 assert.equal(events.length,0);
}
console.log('VAD start, pause, and microphone-off checks passed');
