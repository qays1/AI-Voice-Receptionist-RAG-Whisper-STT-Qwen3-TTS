"""Temporary, invitation-only demo on a dedicated loopback socket."""
import asyncio
import contextlib
import os
import re
import secrets
import socket
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request, Response, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import main
from .storage import Store

COOKIE = "__Host-noor-guest"
DURATION = 2 * 60 * 60
URL = re.compile(rb"https://[a-z0-9-]+\.trycloudflare\.com\b")


class Join(BaseModel):
    invite: str = Field(default="", max_length=100)


class Visitor:
    def __init__(self):
        self.store = Store(memory=True)
        self.token = None


class Meeting:
    def __init__(self):
        self.invite = secrets.token_urlsafe(24)
        self.origin = None
        self.visitors = {}
        self.active = None
        self.deadline = 0

    def open(self, origin):
        self.origin = origin
        self.deadline = time.monotonic() + DURATION

    def allowed(self, request):
        return (self.origin and time.monotonic() < self.deadline
                and request.headers.get("origin") == self.origin)

    def visitor(self, request):
        if not self.origin or time.monotonic() >= self.deadline:
            raise HTTPException(410, "انتهت جلسة العرض.")
        if request.method == "POST" and not self.allowed(request):
            raise HTTPException(403, "افتح رابط الدعوة الأصلي.")
        visitor = self.visitors.get(request.cookies.get(COOKIE))
        if visitor is None:
            raise HTTPException(401, "افتح رابط الدعوة كامل.")
        return visitor


def guest_app(room, lifespan):
    # Separate routes: the persistent local app is never mounted on the tunnel.
    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    page = (main.ROOT/"static"/"index.html").read_text(encoding="utf8")
    page = page.replace("<body>", '<body data-meeting="true">')
    app.mount("/assets", StaticFiles(directory=main.ROOT/"static"), name="assets")

    @app.middleware("http")
    async def private_response(request, call_next):
        response = await call_next(request)
        response.headers.update({"Cache-Control":"private, no-store", "Referrer-Policy":"no-referrer",
                                 "Permissions-Policy":"microphone=(self), camera=()",
                                 "X-Frame-Options":"DENY", "X-Content-Type-Options":"nosniff"})
        return response

    @app.get("/")
    async def home():
        return HTMLResponse(page)

    @app.post("/api/join")
    async def join(body: Join, request: Request, response: Response):
        if not room.allowed(request):
            raise HTTPException(403, "انتهت الدعوة أو الرابط غير صحيح.")
        sid = request.cookies.get(COOKIE)
        if sid not in room.visitors:
            if not secrets.compare_digest(body.invite.encode(), room.invite.encode()):
                raise HTTPException(403, "افتح رابط الدعوة كامل مع الجزء بعد #.")
            if len(room.visitors) >= 40:
                raise HTTPException(429, "اكتمل عدد ضيوف الجلسة.")
            sid = secrets.token_urlsafe(32)
            room.visitors[sid] = Visitor()
            response.set_cookie(COOKIE, sid, secure=True, httponly=True, samesite="strict",
                                max_age=max(1, int(room.deadline-time.monotonic())), path="/")
        return {"ok": True}

    @app.get("/api/health")
    async def health(request: Request):
        room.visitor(request)
        return {**main.runtime_info(app.state.speech, app.state.vad), "busy":room.active is not None}

    @app.post("/api/login")
    async def login(body: main.Login, request: Request):
        guest = room.visitor(request)
        if guest is room.active or len(guest.store.data["profiles"]) >= 20 and \
                body.name.strip().casefold() not in guest.store.data["profiles"]:
            raise HTTPException(409, "أنه المكالمة أو اختر ملف موجود.")
        try:
            guest.token, p = guest.store.login(body.name, body.gender)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        return guest.store.public(p)

    @app.get("/api/profile")
    async def profile(request: Request):
        guest = room.visitor(request)
        _, p = guest.store.get(guest.token)
        if not p:
            raise HTTPException(401, "اختر اسم تجريبي.")
        return guest.store.public(p)

    @app.post("/api/logout")
    async def logout(request: Request):
        guest = room.visitor(request)
        guest.store.logout(guest.token)
        guest.token = None
        return {"ok":True}

    @app.websocket("/ws")
    async def voice(ws: WebSocket):
        guest = room.visitors.get(ws.cookies.get(COOKIE))
        if not guest or not room.allowed(ws):
            await ws.close(code=1008)
            return
        key, p = guest.store.get(guest.token)
        if not p:
            await ws.close(code=1008)
            return
        if room.active is not None:
            await ws.accept()
            await ws.close(code=1013, reason="Busy")
            return
        room.active = guest
        call = None
        try:
            await ws.accept()
            detector = await asyncio.to_thread(main.TurnDetector, main.MOCK, app.state.vad)
            call = main.Call(ws, key, p, detector, guest_store=guest.store, speech=app.state.speech)
            await asyncio.wait_for(call.run(), timeout=max(0, room.deadline-time.monotonic()))
        except WebSocketDisconnect:
            pass
        except asyncio.TimeoutError:
            await ws.close(code=1000)
        finally:
            try:
                if call:
                    call.log_summary()
                    if call.task:
                        call.task.cancel()
                        with contextlib.suppress(asyncio.CancelledError, WebSocketDisconnect, RuntimeError):
                            await call.task
            finally:
                room.active = None

    return app


async def find_url(lines):
    while line := await lines.readline():
        match = URL.search(line)
        if match and match.group() != b"https://api.trycloudflare.com" and b" ERR " not in line:
            return match.group().decode()
    raise RuntimeError("Cloudflare did not return a URL. Check network access and cloudflared configuration.")


@asynccontextmanager
async def tunnel(port):
    # Pass only transport-related settings, never the demo's API keys.
    env = {k:v for k,v in os.environ.items() if k in
           {"PATH","HOME","TMPDIR","LANG","SSL_CERT_FILE","SSL_CERT_DIR","SYSTEMROOT"}}
    proc = await asyncio.create_subprocess_exec(
        "cloudflared", "tunnel", "--url", f"http://127.0.0.1:{port}",
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT,
        env=env, start_new_session=True)
    try:
        try:
            origin = await asyncio.wait_for(find_url(proc.stdout), timeout=45)
        except asyncio.TimeoutError as exc:
            raise RuntimeError("No tunnel after 45 seconds. Check cloudflared or use the local demo.") from exc
        yield origin, proc
    finally:
        if proc.returncode is None:
            with contextlib.suppress(ProcessLookupError):
                proc.terminate()
            try:
                await asyncio.wait_for(proc.wait(), timeout=4)
            except asyncio.TimeoutError:
                with contextlib.suppress(ProcessLookupError):
                    proc.kill()
                await proc.wait()


def serve():
    import uvicorn
    room = Meeting()

    async def monitor(proc):
        # Drain tunnel logs so a long call cannot block the child on stdout.
        try:
            async with asyncio.timeout(DURATION):
                while await proc.stdout.readline():
                    pass
            print("[Noor] Tunnel closed. Restart --share to issue a fresh invite.", flush=True)
        except asyncio.TimeoutError:
            print("[Noor] Meeting expired.", flush=True)
        room.origin = None
        server.should_exit = True

    @asynccontextmanager
    async def lifespan(app):
        async with main.voice_runtime(app):
            async with tunnel(sock.getsockname()[1]) as (origin, proc):
                room.open(origin)
                watch = asyncio.create_task(monitor(proc))
                print(f"\n[Noor] MEETING LINK (2 hours, one call at a time)\n"
                      f"{origin}/#invite={room.invite}\n"
                      "[Noor] Share the full link privately. Ctrl+C stops sharing.\n", flush=True)
                try:
                    yield
                finally:
                    room.origin = None
                    room.visitors.clear()
                    watch.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await watch

    # Bind before launching the tunnel. Never forward an existing localhost app.
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        app = guest_app(room, lifespan)
        server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=sock.getsockname()[1],
                                               access_log=False, ws_max_size=16384, ws_max_queue=64))
        with contextlib.suppress(KeyboardInterrupt):
            server.run(sockets=[sock])
