// Convert device-rate floating PCM to continuous 16 kHz mono 20 ms frames.
class Capture extends AudioWorkletProcessor {
  constructor(){super();this.phase=0;this.sum=0;this.count=0;this.samples=new Int16Array(320);this.pos=0}
  process(inputs){
    const x=inputs[0]?.[0];if(!x)return true;
    for(const sample of x){
      this.sum+=sample;this.count++;this.phase+=16000;
      if(this.phase>=sampleRate){
        const v=Math.max(-1,Math.min(1,this.sum/this.count));
        this.samples[this.pos++]=v<0?v*32768:v*32767;
        this.phase-=sampleRate;this.sum=0;this.count=0;
        if(this.pos===320){this.port.postMessage(this.samples.buffer,[this.samples.buffer]);this.samples=new Int16Array(320);this.pos=0}
      }
    }
    return true;
  }
}
registerProcessor("pcm-capture",Capture);
