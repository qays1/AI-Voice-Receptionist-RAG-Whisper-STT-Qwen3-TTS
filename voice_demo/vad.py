"""20ms, 16kHz PCM frames; pre-roll + hysteresis + endpointing."""
import collections
import os
import numpy as np

FRAME_BYTES=640
class TurnDetector:
    def __init__(self,mock=False):
        self.mock=mock
        self.end_frames=max(10,int(os.getenv("VAD_END_MS","650"))//20)
        if not mock:
            import webrtcvad
            self.vad=webrtcvad.Vad(int(os.getenv("VAD_MODE","2")))
        self.reset()
    def reset(self):
        self.preroll=collections.deque(maxlen=15)
        self.flags=collections.deque(maxlen=5)
        self.active=False;self.frames=[];self.quiet=0;self.voiced=0
    def feed(self,frame):
        if len(frame)!=FRAME_BYTES:return None,None
        if self.mock:
            a=np.frombuffer(frame,dtype="<i2").astype(float)
            speech=np.sqrt(np.mean(a*a))>400
        else:speech=self.vad.is_speech(frame,16000)
        if not self.active:
            self.preroll.append(frame);self.flags.append(speech)
            if len(self.flags)>=4 and sum(self.flags)>=4:
                self.active=True;self.frames=list(self.preroll);self.voiced=sum(self.flags);self.quiet=0
                return "start",None
            return None,None
        self.frames.append(frame)
        if speech:self.quiet=0;self.voiced+=1
        else:self.quiet+=1
        if self.quiet>=self.end_frames or len(self.frames)>=1250:
            # Preserve a little trailing room, but not the whole endpoint delay.
            trim=max(0,self.quiet-6)
            pcm=b"".join(self.frames[:-trim] if trim else self.frames)
            event="end" if self.voiced>=12 else "short"
            self.reset()
            return event,pcm
        return None,None
