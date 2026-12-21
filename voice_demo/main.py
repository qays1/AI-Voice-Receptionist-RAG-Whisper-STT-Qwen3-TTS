"""Independent, local-only voice demo; run from the repository root."""
import asyncio
import contextlib
import os
import re
import struct
import time
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import urlsplit
from dotenv import load_dotenv
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException, Request, Response
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from typing import Literal
from .dialogue import SLOTS,apply_turn,greeting,normalize_speech,ask_again,explicit_confirmation,cancellation_intent
from .speech import Speech
from .quick_turns import quick_plan
from .stt import repetitive
from .asr_worker import WorkerError
from .slot_eval import record as record_slots
from .capture import save_clip
from .storage import Store
from .vad import TurnDetector,FRAME_BYTES

ROOT=Path(__file__).resolve().parent
load_dotenv(ROOT/".env")
# Existing Nova .env may hold the key, but voice_demo/.env takes priority.
load_dotenv(ROOT.parent/".env")
MOCK=os.getenv("MOCK_MODE","0")=="1"
COOKIE="nova_demo_session"
active=set()

@asynccontextmanager
async def voice_runtime(app):
    app.state.speech=Speech(MOCK)
    if not MOCK and not os.getenv("OPENROUTER_API_KEY","").strip():
        raise RuntimeError("Missing OPENROUTER_API_KEY; copy voice_demo/.env.example to voice_demo/.env")
    # Validate dependencies before reporting ready. Recurrent VAD state is per socket.
    detector = await asyncio.to_thread(TurnDetector, MOCK)
    app.state.vad = detector.backend
    del detector
    try:
        await asyncio.to_thread(app.state.speech.load)
        yield
    finally:
        try:
            await app.state.speech.close_http()
        finally:
            await asyncio.to_thread(app.state.speech.close)

@asynccontextmanager
async def lifespan(app):
    app.state.store=Store()
    async with voice_runtime(app):
        yield

app=FastAPI(title="Nova | Dar Amman",lifespan=lifespan)
app.mount("/assets",StaticFiles(directory=ROOT/"static"),name="assets")

class Login(BaseModel):
    name:str=Field(min_length=1,max_length=60)
    gender:Literal["unknown","male","female"]="unknown"

@app.get("/")
async def home():return FileResponse(ROOT/"static"/"index.html")
def runtime_info(speech, vad):
    return {**speech.asr_info(), "mock":speech.mock, "vad":vad,
            "tts":"Test tone" if speech.mock else "Sofelia-82M / Eliaa"}

@app.get("/api/health")
async def health(response: Response):
    response.headers["Cache-Control"]="no-store"
    return runtime_info(app.state.speech, app.state.vad)
@app.post("/api/login")
async def login(body:Login,response:Response):
    store=app.state.store
    if body.name.strip().casefold() in active:raise HTTPException(409,"This profile has an active call. End it first.")
    try:token,p=store.login(body.name,body.gender)
    except ValueError as e:raise HTTPException(400,str(e))
    response.set_cookie(COOKIE,token,httponly=True,samesite="strict",max_age=60*60*24*30)
    return store.public(p)
@app.get("/api/profile")
async def get_profile(request:Request):
    _,p=app.state.store.get(request.cookies.get(COOKIE))
    if not p:raise HTTPException(401,"Select a demo profile")
    return app.state.store.public(p)
@app.post("/api/logout")
async def logout(request:Request,response:Response):
    app.state.store.logout(request.cookies.get(COOKIE));response.delete_cookie(COOKIE)
    return {"ok":True}

def phrases(text):
    """Split long readbacks at a natural pause, never send a lone filler first."""
    for sentence in re.split(r"(?<=[.!؟?!])\s+", normalize_speech(text)):
        words=sentence.split()
        while len(" ".join(words))>44:
            # Prefer an audible pause after a complete clause. Leave enough
            # material to speak the final question together with its context.
            split=next((i for i in range(3,min(len(words)-2,13))
                        if words[i-1].endswith(("،",",","؛"))
                        and len(" ".join(words[:i]))>=14),None)
            if split is None:
                if len(" ".join(words))<=100:break
                split=next((i for i in range(1,len(words)) if len(" ".join(words[:i+1]))>96),None)
                if not split:break
            yield " ".join(words[:split])
            words=words[split:]
        if words:yield " ".join(words)


def booking_stage(profile):
    """Short, non-identifying labels for the timing log."""
    if profile.get("awaiting_cancel"):
        return "cancel_confirm"
    if profile["awaiting"]:
        return "confirm"
    slot=profile.get("asked_slot")
    if slot in SLOTS:
        return slot
    if profile["draft"]:
        return "draft"
    return "booked" if profile["booking"] else "open"


class Call:
    def __init__(self,ws,key,p,detector,*,guest_store=None,speech=None):
        self.ws=ws;self.key=key;self.p=p
        self.guest=guest_store is not None
        self.store=guest_store if self.guest else app.state.store
        self.speech=speech if speech is not None else app.state.speech
        self.detector=detector;self.task=None;self.seq=0;self.lock=asyncio.Lock()
        self.phase="processing";self.playback_at=0.0;self.capture=False
        self.quick=os.getenv("QUICK_TURNS","1")=="1" and not MOCK
        self.summary_in_flight=None
        self.cancel_question=None
        self.previous_reply=None
        self.previous_clips={}
        self.barges=0
        self.waits={}
        self.current_route=None
    async def send(self,kind,seq=None,**fields):
        async with self.lock:
            await self.ws.send_json({"type":kind,"turn":self.seq if seq is None else seq,**fields})
    async def packet(self,seq,pcm):
        async with self.lock:
            # Generation check is inside the send lock: stale audio cannot follow interrupt.
            if self.seq==seq:await self.ws.send_bytes(struct.pack("<I",seq)+pcm)
    async def advance(self,interrupt=True):
        self.seq+=1
        if self.task and not self.task.done():
            self.task.cancel()
            with contextlib.suppress(asyncio.CancelledError):await self.task
        self.task=None
        if interrupt:await self.send("interrupt")
        return self.seq
    async def speak(self,seq,text,started,metrics):
        first=True
        self.current_route=metrics["route"]
        metrics["repeat"]=int(text==self.previous_reply)
        self.previous_reply=text
        # Reuse only identical Sofelia output from the immediately preceding
        # reply in this call. New turns still send fresh sequence numbers.
        previous,self.previous_clips=self.previous_clips,{}
        if self.p["awaiting"] and metrics.get("route")!="retry":
            self.summary_in_flight=seq
        await self.send("assistant",seq,text=text)
        await self.send("status",seq,state="synthesizing")
        await self.send("audio_start",seq,sample_rate=24000,encoding="pcm_s16le")
        tts_total=0.0
        for phrase in phrases(text):
            t=time.perf_counter()
            cached=phrase in previous
            pcm=previous[phrase] if cached else await asyncio.to_thread(self.speech.synthesize,phrase)
            elapsed=(time.perf_counter()-t)*1000
            tts_total+=elapsed
            if seq!=self.seq:return
            if len(self.previous_clips)<6 and 0<len(pcm)<=480000:
                self.previous_clips[phrase]=pcm
            if first:
                metrics["tts_cached"]=int(cached)
                metrics["first_audio_ms"]=round((time.perf_counter()-started)*1000)
                metrics["tts_first_ms"]=round(elapsed)
                await self.send("metrics",seq,values=metrics)
                fields=("route","vad_tail_ms","stt_ms","llm_ttft_ms","llm_ms","tts_first_ms","first_audio_ms",
                        "before","after","repeat","tts_cached")
                timing=" ".join(f"{k}={metrics.get(k,'-')}" for k in fields)
                print(f"[voice] turn={seq} {timing} first_phrase_audio_ms={len(pcm)//48}",flush=True)
                self.phase="awaiting_playback"
                await self.send("status",seq,state="speaking");first=False
            # Transport chunks are 100 ms PCM; play before subsequent phrases finish.
            for offset in range(0,len(pcm),4800):
                await self.packet(seq,pcm[offset:offset+4800])
        if first:raise RuntimeError("No speakable text")
        await self.send("audio_end",seq)
        await self.send("metrics",seq,values={**metrics,"tts_total_ms":round(tts_total),"generation_total_ms":round((time.perf_counter()-started)*1000)})
    async def greeting(self,seq,returning):
        await self.safe_speak(seq,greeting(self.p,returning),time.perf_counter(),{"route":"greeting"})
    async def safe_speak(self,seq,text,t,metrics):
        try:await self.speak(seq,text,t,metrics)
        except asyncio.CancelledError:raise
        except Exception as exc:
            print("TTS error",type(exc).__name__,str(exc)[:180],flush=True)
            self.cancel_question=None
            self.phase="listening";self.detector.reset()
            await self.send("error",seq,message="تعذّر توليد الصوت. افحص إعدادات Sofelia في التيرمنال.")
    async def log_slots(self,seq,clip,endpoint,guard=""):
        if not clip:return
        try:
            record_slots(clip,self.p,self.speech.stt.label,self.detector.backend,endpoint,guard)
        except OSError:
            await self.send("capture_error",seq,message="ما قدرنا نحفظ قياس الحجز.")

    async def process(self,seq,pcm=None,text=None,endpoint="",tail_ms=None):
        clip=None
        # Consent is valid for one turn in this call only. A voice answer
        # requires completed playback. Text users can read the prompt directly.
        question,self.cancel_question=self.cancel_question,None
        pending=bool(question and seq==question[0]+1 and time.monotonic()<question[1]
                     and (pcm is None or self.summary_in_flight!=question[0]))
        current=dict(self.p,awaiting_cancel=True) if pending else self.p
        started=time.perf_counter();metrics={"before":booking_stage(current)};uncertain=False;asr=None
        try:
            if pcm is not None:
                if tail_ms is not None:metrics["vad_tail_ms"]=tail_ms
                await self.send("status",seq,state="transcribing")
                t=time.perf_counter();asr=await asyncio.to_thread(self.speech.transcribe_result,pcm)
                text=asr.text;uncertain=asr.uncertain
                metrics["stt_ms"]=round((time.perf_counter()-t)*1000)
                print(f"[voice] STT completed in {metrics['stt_ms']} ms; chars={len(text or '')}",flush=True)
                if self.capture and not MOCK:
                    try:
                        clip=save_clip(pcm,text or "")
                        await self.send("capture_saved",seq,clip=clip)
                    except OSError:
                        await self.send("capture_error",seq,message="تعثّر حفظ المقطع للتقييم.")
                # Preserve raw ASR for diagnostics. A loop, a clipped utterance or
                # an empty decode must never reach the LLM or change the booking.
                guard=("repetition" if repetitive(text or "") else
                       endpoint if endpoint in {"max_duration","stream_gap"} else
                       "empty" if not (text or "").strip() else "")
                await self.send("asr_diagnostic",seq,raw=(text or "")[:1500],suggested="",
                                avg_logprob=asr.avg_logprob,uncertain=uncertain or bool(guard),guard=guard)
                if guard:
                    metrics["route"]="retry"
                    await self.log_slots(seq,clip,endpoint,guard)
                    reply=("معلش، انقطع الصوت. ممكن آخر جملة كمان مرّة؟"
                           if guard in {"max_duration","stream_gap"} else ask_again(self.p))
                    await self.safe_speak(seq,reply,started,metrics)
                    return
            text=(text or "").strip()[:1500]
            if not text:
                self.phase="listening";self.detector.reset()
                await self.send("status",seq,state="listening");return
            await self.send("user",seq,text=text)
            await self.send("status",seq,state="thinking")
            t=time.perf_counter()
            async def on_token():
                metrics["llm_ttft_ms"]=round((time.perf_counter()-t)*1000)
                await self.send("metrics",seq,values=metrics)
            # A bare affirmative during an interrupted readback is not consent to
            # details the caller may never have heard. Re-read before committing.
            interrupted_summary=self.summary_in_flight is not None and self.p["awaiting"]
            recheck=interrupted_summary and explicit_confirmation(text)
            if recheck:
                result={"action":"confirm","patch":{}}
            elif cancellation_intent(text,pending):
                result={"action":"cancel","patch":{}}
            else:
                result=quick_plan(self.p,text) if self.quick and not uncertain else None
            if result is None:
                metrics["route"]="mock" if MOCK else "llm"
                result=await self.speech.plan(self.p,text,on_token)
                metrics["llm_ms"]=round((time.perf_counter()-t)*1000)
            else:
                metrics["route"]="recheck" if recheck else "local"
            if seq!=self.seq:return
            if asr is not None and isinstance(result.get("heard_text"),str):
                suggestion=result["heard_text"].strip()[:1500]
                await self.send("asr_diagnostic",seq,raw=text,suggested=suggestion,
                                avg_logprob=asr.avg_logprob,uncertain=uncertain)
            new,reply=apply_turn(current,text,result,uncertain=uncertain or recheck,
                                 full_readback=interrupted_summary)
            metrics["after"]=booking_stage(new)
            # Never persist consent state in a guest profile or on disk.
            if new.pop("awaiting_cancel",False):
                self.cancel_question=(seq,time.monotonic()+60)
                self.summary_in_flight=seq
            self.p=new;self.store.put(self.key,new)
            await self.log_slots(seq,clip,endpoint,"uncertain" if uncertain else "")
            await self.send("profile",seq,profile=self.store.public(new))
            await self.safe_speak(seq,reply,started,metrics)
        except asyncio.CancelledError:raise
        except WorkerError as exc:
            self.phase="listening";self.detector.reset()
            print("[voice]",str(exc),flush=True)
            info=runtime_info(self.speech,self.detector.backend)
            await self.send("runtime",seq,info=info)
            msg="تعذّر تفريغ المقطع. جرّب مرة ثانية." if info["ready"] else "توقّف موديل التفريغ. أعد تشغيل السيرفر."
            await self.send("error",seq,message=msg)
        except Exception as exc:
            self.phase="listening";self.detector.reset()
            print("Turn error",type(exc).__name__,str(exc)[:180],flush=True)
            await self.send("error",seq,message="صار خلل بمعالجة الرد. جرّب مرة ثانية وافحص التيرمنال.")
    async def endpoint(self,event,pcm):
        if event=="end":
            self.phase="processing"
            print(f"[voice] endpoint={self.detector.reason} audio_ms={len(pcm)//32} turn={self.seq}",flush=True)
            reason=self.detector.reason
            tail=self.detector.tail_ms if reason=="silence" else None
            await self.send("endpoint",reason=reason,duration_ms=len(pcm)//32,tail_ms=tail)
            self.task=asyncio.create_task(self.process(self.seq,pcm=pcm,endpoint=reason,tail_ms=tail))
        elif event=="short":
            self.phase="listening"
            await self.send("status",state="listening")

    def log_summary(self):
        if not self.waits:return
        total=sum(count for count,_ in self.waits.values())
        waited=sum(ms for _,ms in self.waits.values())
        routes=" ".join(f"{route}_turns={n} {route}_avg_ms={ms/n:.0f}"
                        for route,(n,ms) in sorted(self.waits.items()))
        print(f"[voice] call_summary measured_turns={total} avg_estimated_wait_ms={waited/total:.0f} "
              f"barge_events={self.barges} {routes}",flush=True)

    async def run(self):
        returning=self.p["visits"]>0
        self.p["visits"]+=1;self.store.put(self.key,self.p)
        await self.send("connected",profile=self.store.public(self.p),mock=MOCK,
                        info=runtime_info(self.speech,self.detector.backend))
        self.seq+=1;self.task=asyncio.create_task(self.greeting(self.seq,returning))
        print("[voice] Call started; protecting greeting until playback",flush=True)
        while True:
            # If the browser stops delivering PCM mid-utterance, don't hang in capturing.
            try:
                if self.detector.active:
                    frame=await asyncio.wait_for(self.ws.receive(),timeout=1.5)
                else:
                    frame=await self.ws.receive()
            except asyncio.TimeoutError:
                await self.endpoint(*self.detector.finish("stream_gap"))
                continue
            if frame["type"]=="websocket.disconnect":break
            data=frame.get("bytes")
            if data is not None:
                if len(data)!=FRAME_BYTES:continue
                # An early acoustic false positive must not cancel Whisper, the LLM,
                # or a greeting that hasn't started playing yet.
                if self.phase in ("processing","awaiting_playback"):continue
                barge=self.phase=="speaking"
                if barge and time.monotonic()-self.playback_at<.35:continue
                if self.detector.backend=="silero":
                    event,pcm=await asyncio.to_thread(self.detector.feed,data,barge)
                else:
                    event,pcm=self.detector.feed(data,barge=barge)
                if event=="start":
                    event_label="speech start"
                    if barge:
                        self.barges+=1
                        elapsed=round((time.monotonic()-self.playback_at)*1000)
                        event_label=f"barge-in interrupted_turn={self.seq} detected_at_ms={elapsed}"
                    print(f"[voice] {event_label} rms={self.detector.last_rms:.0f} noise={self.detector.noise:.0f}",flush=True)
                    self.phase="capturing"
                    await self.advance()
                    await self.send("status",state="capturing")
                elif event in ("end","short"):
                    await self.endpoint(event,pcm)
            elif frame.get("text"):
                try:
                    import json
                    msg=json.loads(frame["text"])
                    if not isinstance(msg,dict):continue
                except ValueError:continue
                if msg.get("type")=="text" and isinstance(msg.get("text"),str):
                    self.detector.reset();self.phase="processing";seq=await self.advance()
                    self.task=asyncio.create_task(self.process(seq,text=msg["text"][:1500]))
                elif msg.get("type")=="capture_opt_in":
                    self.capture=msg.get("enabled") is True and not MOCK and not self.guest
                    await self.send("capture_state",enabled=self.capture)
                elif msg.get("type")=="interrupt":
                    self.detector.reset();self.phase="listening"
                    await self.advance();await self.send("status",state="listening")
                elif msg.get("type") in ("end_utterance","mic_muted"):
                    # Manual endpoint is a fallback, not a cancellation of a reply.
                    if self.detector.active:
                        await self.endpoint(*self.detector.finish("manual"))
                elif msg.get("type")=="playback_started" and msg.get("turn")==self.seq and self.phase=="awaiting_playback":
                    self.detector.reset()
                    self.phase="speaking";self.playback_at=time.monotonic()
                    wait=msg.get("estimated_wait_ms")
                    if type(wait) is int and 0<=wait<=120000 and self.current_route not in (None,"greeting"):
                        count,total=self.waits.get(self.current_route,(0,0))
                        self.waits[self.current_route]=(count+1,total+wait)
                        print(f"[voice] turn={self.seq} estimated_wait_ms={wait}",flush=True)
                elif msg.get("type")=="playback_done" and msg.get("turn")==self.seq and self.phase in ("speaking","awaiting_playback"):
                    if self.summary_in_flight==self.seq:self.summary_in_flight=None
                    self.detector.reset();self.phase="listening"
                    await self.send("status",state="listening")

@app.websocket("/ws")
async def websocket(ws:WebSocket):
    origin=ws.headers.get("origin")
    if origin and urlsplit(origin).netloc!=ws.headers.get("host"):
        await ws.close(code=1008);return
    key,p=app.state.store.get(ws.cookies.get(COOKIE))
    if not p or key in active:
        await ws.close(code=1008);return
    active.add(key)
    call=None
    try:
        await ws.accept()
        call=Call(ws,key,p,await asyncio.to_thread(TurnDetector,MOCK,app.state.vad))
        await call.run()
    except WebSocketDisconnect:pass
    finally:
        if call:call.log_summary()
        if call and call.task:
            call.task.cancel()
            with contextlib.suppress(asyncio.CancelledError,WebSocketDisconnect,RuntimeError):await call.task
        active.discard(key)
