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
from .dialogue import apply_turn,greeting,normalize_speech
from .speech import Speech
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
async def lifespan(app):
    app.state.store=Store()
    app.state.speech=Speech(MOCK)
    if not MOCK and not os.getenv("OPENROUTER_API_KEY","").strip():
        raise RuntimeError("Missing OPENROUTER_API_KEY; copy voice_demo/.env.example to voice_demo/.env")
    await asyncio.to_thread(app.state.speech.load)
    yield

app=FastAPI(title="Nova | Dar Amman",lifespan=lifespan)
app.mount("/assets",StaticFiles(directory=ROOT/"static"),name="assets")

class Login(BaseModel):
    name:str=Field(min_length=1,max_length=60)
    gender:Literal["unknown","male","female"]="unknown"

@app.get("/")
async def home():return FileResponse(ROOT/"static"/"index.html")
@app.get("/api/health")
async def health():
    return {"ready":True,"mock":MOCK,"stt":os.getenv("WHISPER_MODEL","medium"),"tts":"Sofelia-82M / Eliaa"}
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
    # Complete clauses bound first-audio latency and protect phoneme context.
    parts=re.split(r"(?<=[.!؟?!،؛])\s+",normalize_speech(text))
    for part in parts:
        current=""
        for word in part.split():
            if current and len(current)+len(word)>85:
                yield current;current=word
            else:current=(current+" "+word).strip()
        if current:yield current

class Call:
    def __init__(self,ws,key,p):
        self.ws=ws;self.key=key;self.p=p;self.store=app.state.store;self.speech=app.state.speech
        self.detector=TurnDetector(MOCK);self.task=None;self.seq=0;self.lock=asyncio.Lock()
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
        await self.send("assistant",seq,text=text)
        await self.send("status",seq,state="synthesizing")
        await self.send("audio_start",seq,sample_rate=24000,encoding="pcm_s16le")
        tts_total=0.0
        for phrase in phrases(text):
            t=time.perf_counter()
            pcm=await asyncio.to_thread(self.speech.synthesize,phrase)
            elapsed=(time.perf_counter()-t)*1000
            tts_total+=elapsed
            if seq!=self.seq:return
            if first:
                metrics["first_audio_ms"]=round((time.perf_counter()-started)*1000)
                metrics["tts_first_ms"]=round(elapsed)
                await self.send("metrics",seq,values=metrics)
                await self.send("status",seq,state="speaking");first=False
            # Transport chunks are 100 ms PCM; play before subsequent phrases finish.
            for offset in range(0,len(pcm),4800):
                await self.packet(seq,pcm[offset:offset+4800])
        await self.send("audio_end",seq)
        await self.send("metrics",seq,values={**metrics,"tts_total_ms":round(tts_total),"generation_total_ms":round((time.perf_counter()-started)*1000)})
    async def greeting(self,seq,returning):
        await self.safe_speak(seq,greeting(self.p,returning),time.perf_counter(),{})
    async def safe_speak(self,seq,text,t,metrics):
        try:await self.speak(seq,text,t,metrics)
        except asyncio.CancelledError:raise
        except Exception as exc:
            print("TTS error",type(exc).__name__,str(exc)[:180])
            await self.send("error",seq,message="تعذّر توليد الصوت. افحص إعدادات Sofelia في التيرمنال.")
    async def process(self,seq,pcm=None,text=None):
        started=time.perf_counter();metrics={}
        try:
            if pcm is not None:
                await self.send("status",seq,state="transcribing")
                t=time.perf_counter();text=await asyncio.to_thread(self.speech.transcribe,pcm)
                metrics["stt_ms"]=round((time.perf_counter()-t)*1000)
            text=(text or "").strip()[:1500]
            if not text:
                await self.send("status",seq,state="listening");return
            await self.send("user",seq,text=text)
            await self.send("status",seq,state="thinking")
            t=time.perf_counter()
            async def on_token():
                metrics["llm_ttft_ms"]=round((time.perf_counter()-t)*1000)
                await self.send("metrics",seq,values=metrics)
            result=await self.speech.plan(self.p,text,on_token)
            metrics["llm_ms"]=round((time.perf_counter()-t)*1000)
            if seq!=self.seq:return
            new,reply=apply_turn(self.p,text,result)
            self.p=new;self.store.put(self.key,new)
            await self.send("profile",seq,profile=self.store.public(new))
            await self.safe_speak(seq,reply,started,metrics)
        except asyncio.CancelledError:raise
        except Exception as exc:
            print("Turn error",type(exc).__name__,str(exc)[:180])
            await self.send("error",seq,message="صار خلل بمعالجة الرد. جرّب مرة ثانية وافحص التيرمنال.")
    async def run(self):
        returning=self.p["visits"]>0
        self.p["visits"]+=1;self.store.put(self.key,self.p)
        await self.send("connected",profile=self.store.public(self.p),mock=MOCK)
        self.seq+=1;self.task=asyncio.create_task(self.greeting(self.seq,returning))
        while True:
            frame=await self.ws.receive()
            if frame["type"]=="websocket.disconnect":break
            data=frame.get("bytes")
            if data is not None:
                if len(data)!=FRAME_BYTES:continue
                event,pcm=self.detector.feed(data)
                if event=="start":
                    await self.advance()
                    await self.send("status",state="capturing")
                elif event=="end":
                    self.task=asyncio.create_task(self.process(self.seq,pcm=pcm))
                elif event=="short":
                    await self.send("status",state="listening")
            elif frame.get("text"):
                try:
                    import json
                    msg=json.loads(frame["text"])
                    if not isinstance(msg,dict):continue
                except ValueError:continue
                if msg.get("type")=="text" and isinstance(msg.get("text"),str):
                    self.detector.reset();seq=await self.advance()
                    self.task=asyncio.create_task(self.process(seq,text=msg["text"][:1500]))
                elif msg.get("type")=="interrupt":
                    self.detector.reset();await self.advance();await self.send("status",state="listening")
                elif msg.get("type")=="playback_done" and msg.get("turn")==self.seq:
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
        call=Call(ws,key,p)
        await call.run()
    except WebSocketDisconnect:pass
    finally:
        if call and call.task:
            call.task.cancel()
            with contextlib.suppress(asyncio.CancelledError,WebSocketDisconnect,RuntimeError):await call.task
        active.discard(key)
