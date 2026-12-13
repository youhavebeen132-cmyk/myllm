const $ = (id) => document.getElementById(id);
const STORE = "cj_rooms_v1";
let rooms = loadRooms();
let activeId = rooms[0].id;
let busy = false;

function loadRooms(){
  try { const saved = JSON.parse(localStorage.getItem(STORE)); if(saved && saved.length) return saved; } catch {}
  return [{id:crypto.randomUUID(),name:"General",messages:[]}];
}
function save(){ localStorage.setItem(STORE, JSON.stringify(rooms)); }
function activeRoom(){ return rooms.find(r=>r.id===activeId) || rooms[0]; }
function escapeHtml(s){return s.replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));}
function render(){
  $("rooms").innerHTML = rooms.map(r=>`<button class="room ${r.id===activeId?"active":""}" data-id="${r.id}"><span class="room-icon">▤</span><span>${escapeHtml(r.name)}</span></button>`).join("");
  $("rooms").querySelectorAll(".room").forEach(b=>b.onclick=()=>{activeId=b.dataset.id;render();$("sidebar").classList.remove("open");});
  const room=activeRoom(); $("roomTitle").textContent=room.name;
  $("messages").innerHTML=room.messages.map(m=>`<div class="message ${m.role}"><div class="avatar">${m.role==="user"?"Y":"CJ"}</div><div class="bubble">${escapeHtml(m.content)}</div></div>`).join("");
  $("welcome").style.display=room.messages.length?"none":"block";
  $("conversation").scrollTop=$("conversation").scrollHeight;
}
function toast(s){$("toast").textContent=s;$("toast").classList.add("show");setTimeout(()=>$("toast").classList.remove("show"),2600);}
function newRoom(){
  const r={id:crypto.randomUUID(),name:"New chat",messages:[]};rooms.unshift(r);activeId=r.id;save();render();
  const name=prompt("Name this chat room:","New chat");if(name&&name.trim())r.name=name.trim().slice(0,40);save();render();
}
async function send(text){
  text=(text||$("prompt").value).trim(); if(!text||busy)return;
  const room=activeRoom();
  if(room.name==="New chat"){room.name=text.slice(0,26)+(text.length>26?"…":"");}
  room.messages.push({role:"user",content:text});save();$("prompt").value="";resize();render();
  busy=true;$("sendBtn").disabled=true;
  const typing=document.createElement("div");typing.className="message assistant";typing.id="typing";typing.innerHTML='<div class="avatar">CJ</div><div class="bubble typing">CJ is thinking…</div>';$("messages").appendChild(typing);$("conversation").scrollTop=$("conversation").scrollHeight;
  try{
    const response=await fetch("/api/chat",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({messages:room.messages.slice(-20)})});
    const data=await response.json();
    if(!response.ok)throw new Error(data.error||"The AI request failed.");
    room.messages.push({role:"assistant",content:data.reply||"I couldn't generate a response. Please try again."});
  }catch(err){room.messages.push({role:"assistant",content:"I couldn't connect to the AI service. "+err.message+"\n\nCheck that the site is deployed and its OPENAI_API_KEY environment variable is set."});}
  finally{busy=false;$("sendBtn").disabled=false;save();render();}
}
function resize(){const t=$("prompt");t.style.height="auto";t.style.height=Math.min(t.scrollHeight,160)+"px";}
$("newRoom").onclick=newRoom;$("sendBtn").onclick=()=>send();
$("prompt").addEventListener("input",resize);
$("prompt").addEventListener("keydown",e=>{if(e.key==="Enter"&&!e.shiftKey){e.preventDefault();send();}});
$("menuBtn").onclick=()=>$("sidebar").classList.toggle("open");
document.querySelectorAll("[data-prompt]").forEach(b=>b.onclick=()=>send(b.dataset.prompt));
$("voiceBtn").onclick=()=>{
  const SR=window.SpeechRecognition||window.webkitSpeechRecognition;
  if(!SR){toast("Voice input isn't supported in this browser. You can still type.");return;}
  const rec=new SR();rec.lang=navigator.language||"en-US";rec.interimResults=false;
  $("voiceHint").textContent="Listening…";rec.onresult=e=>{$("prompt").value+=($("prompt").value?" ":"")+e.results[0][0].transcript;resize();};
  rec.onerror=()=>toast("Microphone unavailable. Check browser permission.");
  rec.onend=()=>$("voiceHint").textContent="Voice input";rec.start();
};
render();