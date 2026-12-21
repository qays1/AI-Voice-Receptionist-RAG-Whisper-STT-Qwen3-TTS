"use strict";
const $=id=>document.getElementById(id);
const meeting=document.body.dataset.meeting==="true";
let joined=!meeting;
let profile=null,ws=null,ctx=null,stream=null,worklet=null,source=null,silent=null,muted=false,seq=0,queueEnd=0,sources=new Set(),audioEnded=false,timer=null,callStarted=0,starting=false,turnStarted=null,errorTimer=null,closing=false,playbackAck=false,micFrames=0;
let vadTail=null;
const metricIds=["vad_tail_ms","estimated_wait_ms","stt_ms","llm_ttft_ms","llm_ms","tts_first_ms","tts_total_ms","first_audio_ms","playback_ms","generation_total_ms"];
const states={idle:["جاهزة تحكي معك","ابدأ المكالمة واسمح باستخدام المايك"],listening:["بسمعك","احكي براحتك"],capturing:["بسمع كلامك","كمّل، لما توقف نور رح ترد"],transcribing:["بفهم كلامك","جاري تحويل الصوت لنص"],thinking:["لحظة واحدة","نور بتجهّز الرد"],synthesizing:["لحظة واحدة","جاري توليد صوت نور"],speaking:["نور بتحكي","بتقدر تقاطعها بأي وقت"]};
function state(s){const v=states[s]||states.idle;$("orb").dataset.state=s;$("voiceState").textContent=v[0];$("voiceHint").textContent=v[1];$("finishBtn").disabled=s!=="capturing"}
function error(msg){clearTimeout(errorTimer);$("error").textContent=msg;$("error").hidden=false;errorTimer=setTimeout(()=>$("error").hidden=true,8500)}
async function api(url,options={}){const r=await fetch(url,options);if(!r.ok){let msg="تعذر الاتصال";try{msg=(await r.json()).detail||msg}catch{}throw new Error(msg)}return r.json()}
function clearMetrics(){
  for(const id of metricIds)$(id).textContent="—";
  $("turnRoute").textContent="قياسات آخر رد · ms";
  turnStarted=null;vadTail=null;
}
function metrics(values){
  const routes={recheck:"إعادة الملخّص بعد المقاطعة",local:"رد محلي",llm:"رد بمساعدة LLM",greeting:"ترحيب",retry:"طلب إعادة الكلام",mock:"اختبار"};
  if(routes[values.route])$("turnRoute").textContent=routes[values.route]+" · ms";
  for(const [k,v] of Object.entries(values))if(metricIds.includes(k))$(k).textContent=String(v)
}
function message(role,text){$("messages").querySelector(".empty")?.remove();const row=document.createElement("div");row.className="msg "+role;const tag=document.createElement("span");tag.className="label";tag.textContent=role==="user"?"إنت":"نور";const bubble=document.createElement("div");bubble.className="bubble";bubble.dir="auto";bubble.textContent=text;row.append(tag,bubble);$("messages").append(row);$("messages").scrollTop=$("messages").scrollHeight}
function renderHistory(p){$("messages").replaceChildren();if(!p.history.length){const a=document.createElement("div");a.className="empty";a.textContent="المحادثة رح تظهر هون بعد ما تبدأ المكالمة."; $("messages").append(a)}else p.history.forEach(x=>message(x.role,x.content))}
function render(p,loadHistory=false){
  profile=p;$("login").hidden=true;$("workspace").hidden=false;$("logout").hidden=false;
  $("welcomeText").textContent="أهلين، "+p.name;$("visitBadge").textContent=p.visits?("زيارات: "+p.visits):"أول زيارة";
  $("profileName").textContent=p.name;$("initial").textContent=p.name[0];$("profileDetails").textContent=(p.visits>1?"عميل سابق":p.visits===1?"زيارة واحدة":"ملف جديد")+" · "+p.turns+" رد محفوظ";
  $("sessionCount").textContent=p.turns+" جولة محفوظة";
  const draft=p.draft||{},hasDraft=Object.keys(draft).length>0,b=p.booking,cur=hasDraft?draft:(b||{});
  $("bookingStatus").textContent=p.awaiting?"بانتظار التأكيد":hasDraft?"مسودة":b?"مؤكد":"لا يوجد";
  $("bookingStatus").className="pill "+(p.awaiting||hasDraft?"warn":b?"confirmed-tag":"");
  $("slots").replaceChildren();for(const [key,label] of [["name","الاسم"],["date","التاريخ"],["time","الوقت"],["guests","عدد الأشخاص"]]){
    const item=document.createElement("div");item.className="slot";const dt=document.createElement("dt"),dd=document.createElement("dd");dt.textContent=label;dd.textContent=cur[key]??"—";if(key==="date"||key==="time")dd.dir="ltr";item.append(dt,dd);$("slots").append(item);
  }
  if(p.seating){
    const item=document.createElement("div"),dt=document.createElement("dt"),dd=document.createElement("dd");
    item.className="slot";dt.textContent="ترتيب القعدة";dd.textContent=p.seating;item.append(dt,dd);$("slots").append(item);
  }
  $("confirmed").hidden=!(b&&hasDraft);if(b&&hasDraft)$("confirmed").textContent="الحجز السابق لسه مؤكد: "+b.name+" · "+b.date+" · "+b.time+" · "+b.guests+" أشخاص";
  $("memoryNote").textContent=meeting?"ذاكرتك مؤقتة بهالمتصفح لحد نهاية العرض.":"معلوماتك محفوظة بهذا الملف، حتى لو سكّرت الصفحة ورجعت.";
  if(loadHistory)renderHistory(p);
}
async function signIn(name,gender){try{const p=await api("/api/login",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({name,gender})});render(p,true)}catch(e){error(e.message)}}
$("loginForm").addEventListener("submit",e=>{e.preventDefault();signIn($("name").value,$("gender").value)});
document.querySelectorAll(".sample").forEach(b=>b.onclick=()=>signIn(b.dataset.name,b.dataset.gender));
$("logout").onclick=async()=>{await stopCall();try{await api("/api/logout",{method:"POST"});profile=null;clearMetrics();$("messages").replaceChildren();
  for(const id of ["rawTranscript","correctedTranscript","asrConfidence","endpointInfo"])$(id).textContent="—";
  $("workspace").hidden=true;$("login").hidden=false;$("logout").hidden=true}catch(e){error(e.message)}};
async function listDevices(){if(!navigator.mediaDevices?.enumerateDevices)return;try{const devices=await navigator.mediaDevices.enumerateDevices();const prev=$("device").value;$("device").replaceChildren(new Option("المايك الافتراضي",""));devices.filter(x=>x.kind==="audioinput"&&x.deviceId!=="default").forEach((d,i)=>$("device").append(new Option(d.label||"Mic "+(i+1),d.deviceId)));if([...$("device").options].some(o=>o.value===prev))$("device").value=prev}catch{}}
navigator.mediaDevices?.addEventListener("devicechange",listDevices);
function send(x){if(ws?.readyState===WebSocket.OPEN)ws.send(JSON.stringify(x))}
function stopAudio(){for(const s of sources){s.onended=null;try{s.stop()}catch{}}sources.clear();queueEnd=ctx?.currentTime||0;audioEnded=false;playbackAck=false}
function finishAudio(){if(audioEnded&&sources.size===0){audioEnded=false;send({type:"playback_done",turn:seq});state("listening")}}
function playPacket(data){
  const dv=new DataView(data);if(data.byteLength<6||dv.getUint32(0,true)!==seq||!ctx)return;
  const pcm=new Int16Array(data,4),buffer=ctx.createBuffer(1,pcm.length,24000),out=buffer.getChannelData(0);
  for(let i=0;i<pcm.length;i++)out[i]=pcm[i]/32768;
  const s=ctx.createBufferSource();s.buffer=buffer;s.connect(ctx.destination);
  const at=Math.max(queueEnd,ctx.currentTime+.035);queueEnd=at+buffer.duration;
  const current=seq;sources.add(s);s.onended=()=>{sources.delete(s);if(seq===current)finishAudio()};
  s.start(at);
  if(!playbackAck){
    playbackAck=true;
    const ack={type:"playback_started",turn:seq};
    if(turnStarted!==null){
      const elapsed=Math.round(performance.now()-turnStarted+(at-ctx.currentTime)*1000);
      metrics({playback_ms:elapsed});
      if(vadTail!==null){
        ack.estimated_wait_ms=elapsed+vadTail;
        metrics({estimated_wait_ms:ack.estimated_wait_ms});
      }
    }
    send(ack);
  }
}
function showRuntime(h){
  const badge=$("serverBadge");
  badge.classList.toggle("online",h.ready&&!h.mock);
  badge.classList.toggle("warn",!h.ready||h.mock);
  badge.lastChild.textContent=!h.ready?" التفريغ متوقّف":h.mock?" وضع الاختبار":meeting?(h.busy&&!ws?" نور مشغولة":" عرض مباشر"):" جاهز · محلي";
  $("runtimeLine").dataset.state=h.ready?"ready":"offline";
  $("runtimeModel").textContent=h.ready?h.stt+(h.stt_device==="MLX"?"":" · "+h.stt_device.toUpperCase()):"Offline";
  $("runtimeVad").textContent=({webrtc:"WebRTC",silero:"Silero",energy:"Mock"})[h.vad]||h.vad;
  $("sttLabel").textContent=h.stt;
  $("ttsLabel").textContent=h.tts;
  $("llmLabel").textContent=h.mock?"Mock":"LLM";
  $("devModel").textContent=h.stt_model?[h.stt_model,h.stt_device,h.isolated?"isolated process":"in process"].join(" · "):h.stt;
  $("devModel").dir="ltr";
}
async function refreshRuntime(){
  if(!joined)return;
  try{showRuntime(await api("/api/health",{cache:"no-store"}))}
  catch{showRuntime({ready:false,stt:"Offline",vad:"—",tts:"—"})}
}
function onMessage(e){
  if(typeof e.data!=="string"){playPacket(e.data);return}
  const m=JSON.parse(e.data);
  if(m.type==="runtime"){showRuntime(m.info);return}
  if(m.type==="connected"){if(m.info)showRuntime(m.info);send({type:"capture_opt_in",enabled:$("captureOptIn").checked});render(m.profile);$("connectionText").textContent=m.mock?"اختبار تقني — صوت تشخيصي":"WebSocket متصل · المايك مستمر";return}
  if(m.turn<seq)return;
  if(m.turn>seq){stopAudio();seq=m.turn;clearMetrics()}
  switch(m.type){
    case "interrupt":stopAudio();clearMetrics();break;
    case "status":state(m.state);if((m.state==="transcribing"||m.state==="thinking")&&turnStarted===null)turnStarted=performance.now();break;
    case "assistant":message("assistant",m.text);break;
    case "user":message("user",m.text);break;
    case "profile":render(m.profile);break;
    case "metrics":metrics(m.values);break;
    case "endpoint":{
      turnStarted=performance.now();
      vadTail=Number.isFinite(m.tail_ms)?m.tail_ms:null;
      if(vadTail!==null)metrics({vad_tail_ms:vadTail});
      const reason={silence:"سكوت",manual:"إرسال يدوي",max_duration:"وصل حدّ التسجيل",stream_gap:"انقطاع الصوت"}[m.reason] || m.reason;
      $("endpointInfo").textContent="آخر مقطع · "+(m.duration_ms/1000).toFixed(2)+" ثانية · "+reason;
      break;
    }
    case "capture_error":$("captureInfo").textContent=m.message;break;
    case "asr_diagnostic":
      $("rawTranscript").textContent=m.raw;
      $("correctedTranscript").textContent=m.suggested||"—";
      if(m.guard){
        const reason={repetition:"تكرار غير طبيعي",empty:"تفريغ فارغ",max_duration:"بلوغ الحد الزمني",stream_gap:"انقطاع الصوت"}[m.guard];
        $("asrConfidence").textContent=reason+" · طلبنا إعادة الكلام وحافظنا على الحجز";
        break;
      }
      $("asrConfidence").textContent=(m.uncertain?"إشارة عدم يقين · ":"")+(m.avg_logprob===null?"لا تتوفر إحصائية":("Average log probability: "+m.avg_logprob.toFixed(2)));
      break;
    case "capture_state":$("captureInfo").textContent=m.enabled?"مفعّل: المقاطع محفوظة محلياً فقط.":"غير مفعّل.";break;
    case "capture_saved":$("captureInfo").textContent="تم حفظ المقطع "+m.clip+" في data/benchmark_capture";break;
    case "audio_start":stopAudio();break;
    case "audio_end":audioEnded=true;finishAudio();break;
    case "error":stopAudio();state("listening");error(m.message);break;
  }
}
function uiCall(on,voice=true){$("callBtn").textContent=on?"إنهاء المكالمة":"ابدأ المكالمة";$("callBtn").classList.toggle("danger",on);$("muteBtn").disabled=!on||!voice;$("interruptBtn").disabled=!on;$("textInput").disabled=!on;$("sendBtn").disabled=!on;$("device").disabled=on;$("textCall").disabled=on;$("socketStatus").classList.toggle("green",on)}
async function startCall(voice=true){
  if(starting||ws)return;starting=true;closing=false;$("callBtn").disabled=true;$("textCall").disabled=true;clearMetrics();
  try{
    ctx=new (window.AudioContext||window.webkitAudioContext)();await ctx.resume();
    if(meeting && (await api("/api/health",{cache:"no-store"})).busy){
      throw new Error("نور بمكالمة ثانية هسّا، جرّب بعد شوي.");
    }
    if(voice){
      if(!navigator.mediaDevices?.getUserMedia||!ctx.audioWorklet)throw new Error("افتح رابط العرض مباشرة في Chrome أو Edge واسمح باستخدام المايك.");
      stream=await navigator.mediaDevices.getUserMedia({audio:{deviceId:$("device").value?{exact:$("device").value}:undefined,channelCount:1,echoCancellation:true,noiseSuppression:true,autoGainControl:true}});
      await ctx.audioWorklet.addModule("/assets/pcm-worklet.js?v=2");
      source=ctx.createMediaStreamSource(stream);worklet=new AudioWorkletNode(ctx,"pcm-capture");silent=ctx.createGain();silent.gain.value=0;source.connect(worklet).connect(silent).connect(ctx.destination);
      worklet.port.onmessage=e=>{
        if(muted)return;
        if(++micFrames%5===0){
          const pcm=new Int16Array(e.data);let sum=0;
          for(const sample of pcm)sum+=sample*sample;
          const db=Math.max(-70,Math.round(20*Math.log10(Math.max(1,Math.sqrt(sum/pcm.length))/32768)));
          $("micMeter").value=db+70;$("micDb").textContent=db+" dBFS";
        }
        if(ws?.readyState===WebSocket.OPEN&&ws.bufferedAmount<64000)ws.send(e.data)
      };
      await listDevices();
    }
    seq=0;muted=false;micFrames=0;$("micLevel").hidden=!voice;ws=new WebSocket((location.protocol==="https:"?"wss://":"ws://")+location.host+"/ws");ws.binaryType="arraybuffer";
    ws.onmessage=onMessage;
    ws.onopen=()=>{uiCall(true,voice);$("callBtn").disabled=false;state("listening");callStarted=Date.now();timer=setInterval(()=>{const s=Math.floor((Date.now()-callStarted)/1000);$("callTimer").textContent=String(Math.floor(s/60)).padStart(2,"0")+":"+String(s%60).padStart(2,"0")},250)};
    ws.onerror=()=>error("تعذر اتصال WebSocket.");
    ws.onclose=e=>{if(!closing)error(e.code===1013?"نور بمكالمة ثانية هسّا، جرّب بعد شوي.":"انتهى الاتصال بالخادم.");stopCall();refreshRuntime()};
  }catch(e){error(e.name==="NotAllowedError"?"اسمح بالمايك من إعدادات الموقع، أو جرّب الاتصال النصي.":e.message);await stopCall()}
  finally{starting=false;$("callBtn").disabled=false;if(!ws)$("textCall").disabled=false}
}
async function stopCall(){
  if(closing)return;closing=true;
  if(ws){ws.onclose=null;ws.close();ws=null}
  stopAudio();if(timer)clearInterval(timer);timer=null;
  if(worklet){worklet.port.onmessage=null;worklet.disconnect();worklet=null}
  source?.disconnect();silent?.disconnect();source=null;silent=null;
  stream?.getTracks().forEach(t=>t.stop());stream=null;
  if(ctx){try{await ctx.close()}catch{}ctx=null}
  $("muteBtn").textContent="كتم المايك";muted=false;$("captureOptIn").checked=false;$("captureInfo").textContent="غير مفعّل."; $("micLevel").hidden=true;$("micMeter").value=0;$("micDb").textContent="—";uiCall(false);$("callTimer").textContent="00:00";$("connectionText").textContent="جاهز للاتصال";state("idle");closing=false;
}
$("callBtn").onclick=()=>ws?stopCall():startCall(true);$("textCall").onclick=()=>startCall(false);
$("muteBtn").onclick=()=>{muted=!muted;$("muteBtn").textContent=muted?"تشغيل المايك":"كتم المايك";if(muted){send({type:"mic_muted"});$("micMeter").value=0;$("micDb").textContent="مكتوم"}};
$("captureOptIn").onchange=()=>send({type:"capture_opt_in",enabled:$("captureOptIn").checked});
$("finishBtn").onclick=()=>send({type:"end_utterance"});
$("interruptBtn").onclick=()=>{stopAudio();send({type:"interrupt"})};
$("textForm").onsubmit=e=>{e.preventDefault();const text=$("textInput").value.trim();if(!text||ws?.readyState!==WebSocket.OPEN)return;stopAudio();send({type:"text",text});$("textInput").value=""};
window.addEventListener("pagehide",()=>{if(ws)ws.close();stream?.getTracks().forEach(t=>t.stop())});
async function loadDemo(){
  await refreshRuntime();
  try{render(await api("/api/profile"),true)}catch{}
  listDevices();
}
async function joinDemo(value){
  const invite=value.includes("#") ? new URLSearchParams(value.split("#")[1]).get("invite")||"" : value;
  $("inviteCode").value="";
  $("inviteForm").hidden=true;
  $("inviteMessage").textContent="بنتحقّق من رابط الدعوة…";
  try{
    await api("/api/join",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({invite})});
    joined=true;
    $("join").hidden=true;
    $("login").hidden=false;
    await loadDemo();
  }catch(e){
    $("inviteMessage").textContent=e.message;
    $("inviteForm").hidden=false;
    $("serverBadge").lastChild.textContent=" بانتظار الدعوة";
  }
}
if(meeting){
  const fragment=location.hash;
  if(fragment)window.history.replaceState(null,"",location.pathname);
  $("join").hidden=false;
  $("login").hidden=true;
  $("devMode").hidden=true;
  $("loginNote").textContent="استخدم اسم تجريبي وسماعات. الصوت بمرّ عبر Cloudflare لجهاز المضيف، وبعض النصوص بتروح لمزوّد الذكاء الاصطناعي عبر OpenRouter. التطبيق ما بحفظ تسجيلات الضيوف. المكالمة لشخص واحد كل مرة.";
  $("memoryLabel").textContent="خاصة بهالمتصفح خلال العرض";
  $("inviteForm").onsubmit=e=>{e.preventDefault();joinDemo($("inviteCode").value.trim())};
  joinDemo(fragment);
}else loadDemo();
window.addEventListener("focus",refreshRuntime);
setInterval(()=>{if(!document.hidden)refreshRuntime()},15000);
