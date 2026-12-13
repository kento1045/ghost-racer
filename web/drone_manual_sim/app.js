'use strict';
const $ = id => document.getElementById(id);
const names = ['Roll','Pitch','Yaw','Throttle'];
const zero = [0,0,0,0];
const defaults = [{axis:2,min:-1,max:1,reverse:false},{axis:3,min:-1,max:1,reverse:true},{axis:0,min:-1,max:1,reverse:false},{axis:1,min:-1,max:1,reverse:true}];
let mapping = defaults.map(x=>({...x})), pads=[], selected='', deviceKey='', calibrating=false, ranges=[];
let state = {position:[0,0,0],quaternion:[1,0,0,0],velocity:[0,0,0],angular_velocity:[0,0,0],control:zero,time:0,hz:100,dropped_steps:0,armed:false};
let control=zero.slice(), valid=false, socket, cameraMode='chase', lastSend=0, recording=false, log=[];
const clamp=(x,a,b)=>Math.max(a,Math.min(b,x));
function send(type,values){if(socket?.readyState===WebSocket.OPEN)socket.send(JSON.stringify({type,values}));}
function stop(){send('disarm');valid=false;control=zero.slice();}
let loggingFPV = false;
function fpvLogStatus(active, message) {
  loggingFPV = active;
  $('tilt').disabled = active;
  $('fpvLog').disabled = socket.readyState !== WebSocket.OPEN;
  $('fpvLog').textContent = active ? '記録終了・NPZ保存' : 'FPVログ記録開始';
  $('fpvStatus').textContent = message;
}
$('fpvLog').onclick = () => {
  $('fpvLog').disabled = true;
  send(loggingFPV ? 'fpv_stop' : 'fpv_start', clamp(Number($('tilt').value)||0, 0, 60));
};
function connect(){
  let appliedModelRevision = null;
  socket=new WebSocket(`${location.protocol==='https:'?'wss':'ws'}://${location.host}/ws`);
  socket.onopen=()=>{$('fpvLog').disabled=false;$('reloadModel').disabled=false;$('network').textContent='サーバー接続済み';$('network').className='status armed';};
  socket.onmessage=e=>{
    if (e.data instanceof Blob) {
      const url = URL.createObjectURL(e.data);
      const link = document.createElement('a');
      link.href = url;
      link.download = 'flight.npz';
      link.click();
      setTimeout(() => URL.revokeObjectURL(url), 1000);
      fpvLogStatus(false, 'FPVログをダウンロードしました。');
      return;
    }
    const data=JSON.parse(e.data);
    if (data.type === 'fpv_log') {
      const active = data.status === 'recording';
      fpvLogStatus(active, active ? 'FPVログ記録中（ARM中のみ）' : '飛行データがありません。');
      return;
    }
    if(data.type==='course'){
      gateFaces = buildGateFaces(data.course);
      return;
    }
    if(data.type!=='state')return;
    if(Number.isFinite(data.camera_tilt_deg) && appliedModelRevision !== data.model_revision){
      $('tilt').value = data.camera_tilt_deg;
      appliedModelRevision = data.model_revision;
    }
    state=data;updateTelemetry();if(recording){if(log.length>=30000){finishRecording();return;}log.push([state.time,...state.control,...state.position,...state.quaternion,...state.velocity,...state.angular_velocity,Number(state.armed),state.dropped_steps].join(','));}};
  socket.onclose=()=>{if(loggingFPV)fpvLogStatus(false,'接続が切れたためFPVログを保存できませんでした。');$('fpvLog').disabled=true;$('reloadModel').disabled=true;state.armed=false;valid=false;$('network').textContent='切断 / 再接続中';$('network').className='status';setTimeout(connect,1000);};
  socket.onerror=()=>socket.close();
}
function readPads(){try{return Array.from(navigator.getGamepads?.()||[]).filter(Boolean);}catch{return [];}}
function loadMapping(pad){deviceKey=pad?`tinywhoop-map:${pad.id}`:'';mapping=defaults.map(x=>({...x}));if(deviceKey){try{const saved=JSON.parse(localStorage.getItem(deviceKey));if(Array.isArray(saved)&&saved.length===4&&saved.every(m=>Number.isInteger(m.axis)&&m.axis>=0&&Number.isFinite(m.min)&&Number.isFinite(m.max)&&m.max>m.min&&typeof m.reverse==='boolean'))mapping=saved;}catch{}}renderMapping(pad?.axes.length||4);}
function saveMapping(){if(deviceKey)try{localStorage.setItem(deviceKey,JSON.stringify(mapping));}catch{}}
function renderMapping(count){$('mapping').replaceChildren();names.forEach((name,i)=>{
  const row=document.createElement('div');row.className='mapping';const label=document.createElement('span');label.textContent=name;row.append(label);
  const select=document.createElement('select');select.setAttribute('aria-label',`${name} axis`);for(let a=0;a<Math.max(count,mapping[i].axis+1);a++){const o=new Option(String(a),String(a));select.add(o);}select.value=String(mapping[i].axis);select.onchange=()=>{stop();mapping[i].axis=Number(select.value);saveMapping();};row.append(select);
  for(const key of ['min','max']){const input=document.createElement('input');input.type='number';input.step='0.01';input.min='-1';input.max='1';input.value=mapping[i][key];input.setAttribute('aria-label',`${name} ${key}`);input.onchange=()=>{stop();const n=input.valueAsNumber;if(Number.isFinite(n))mapping[i][key]=clamp(n,-1,1);input.value=mapping[i][key];saveMapping();};row.append(input);}
  const rev=document.createElement('input');rev.type='checkbox';rev.checked=mapping[i].reverse;rev.setAttribute('aria-label',`${name} reverse`);rev.onchange=()=>{stop();mapping[i].reverse=rev.checked;saveMapping();};row.append(rev);$('mapping').append(row);
});}
function updateDevices(){const next=readPads();const signature=p=>p.map(x=>`${x.index}:${x.id}:${x.axes.length}`).join('|');if(signature(next)!==signature(pads)){pads=next;const old=selected;const existing=next.find(p=>String(p.index)===old);selected=existing?old:next.length?String(next[0].index):'';$('pad').replaceChildren(new Option('未接続',''));for(const p of next)$('pad').add(new Option(`${p.id} (${p.axes.length} axes)`,String(p.index)));$('pad').value=selected;stop();calibrating=false;$('calibrate').textContent='キャリブレーション開始';loadMapping(next.find(p=>String(p.index)===selected));}else pads=next;return pads.find(p=>String(p.index)===selected);}
$('pad').onchange=()=>{stop();selected=$('pad').value;calibrating=false;$('calibrate').textContent='キャリブレーション開始';loadMapping(pads.find(p=>String(p.index)===selected));};
$('calibrate').onclick=()=>{stop();const pad=pads.find(p=>String(p.index)===selected);if(!pad)return;if(!calibrating){ranges=Array.from(pad.axes,a=>[a,a]);calibrating=true;$('calibrate').textContent='キャリブレーション終了';}else{for(const m of mapping){const r=ranges[m.axis];if(r&&r[1]-r[0]>0.3){m.min=r[0];m.max=r[1];}}calibrating=false;$('calibrate').textContent='キャリブレーション開始';saveMapping();renderMapping(pad.axes.length);}};
for(let i=0;i<4;i++){const row=document.createElement('div');row.className='axis';const label=document.createElement('span');label.textContent=names[i];const bar=document.createElement('progress');bar.max=1;bar.id=`bar${i}`;const value=document.createElement('span');value.id=`val${i}`;value.textContent='0.000';row.append(label,bar,value);$('axes').append(row);}
function poll(now){const pad=updateDevices();const oldValid=valid;valid=false;control=zero.slice();if(pad){if(calibrating){pad.axes.forEach((a,i)=>{if(ranges[i]){ranges[i][0]=Math.min(a,ranges[i][0]);ranges[i][1]=Math.max(a,ranges[i][1]);}});}
  const usable=!calibrating&&document.visibilityState==='visible'&&new Set(mapping.map(m=>m.axis)).size===4&&mapping.every(m=>Number.isFinite(pad.axes[m.axis])&&m.max-m.min>0.1);
  if(usable){control=mapping.map((m,i)=>{let u=clamp((pad.axes[m.axis]-m.min)/(m.max-m.min),0,1);if(m.reverse)u=1-u;return i===3?u:2*u-1;});valid=true;}
  $('notice').textContent=calibrating?'各スティックを端まで動かしてください。':valid?'入力を認識しました。方向を確認してARMしてください。':'軸の割当・最小値・最大値を確認してください。';$('raw').textContent='Axes: '+pad.axes.map((a,i)=>`${i}:${a.toFixed(3)}`).join('  ');
}else{$('notice').textContent='USB Joystick モードで接続し、スティックを動かしてください。';$('raw').textContent='Axes: —';}
if(oldValid&&!valid)stop();
for(let i=0;i<4;i++){$(`bar${i}`).value=i===3?control[i]:(control[i]+1)/2;$(`val${i}`).textContent=control[i].toFixed(3);}
$('arm').disabled=!valid||state.armed||control[3]>0.05||socket?.readyState!==WebSocket.OPEN;
if(valid&&now-lastSend>=10){send('control',control);lastSend=now;}}
$('arm').onclick=()=>{if(valid&&control[3]<=0.05)send('arm',control);};$('disarm').onclick=stop;$('reset').onclick=()=>{stop();send('reset');};$('fpv').onclick=()=>cameraMode='fpv';$('chase').onclick=()=>cameraMode='chase';
document.addEventListener('visibilitychange',()=>{if(document.hidden)stop();});window.addEventListener('blur',stop);window.addEventListener('pagehide',stop);
$('reloadModel').onclick=()=>send('reload_model');
function updateTelemetry(){const s=state;if($('reloadStatus').textContent!==s.reload_status)$('reloadStatus').textContent=s.reload_status;$('flight').textContent=s.message+(s.armed&&s.ground?' / GROUND':'');$('flight').className=s.armed?'status armed':'status';$('alt').textContent=s.position[2].toFixed(2);$('speed').textContent=Math.hypot(...s.velocity).toFixed(2);$('elapsed').textContent=s.time.toFixed(2);$('position').textContent=s.position.map(x=>x.toFixed(2)).join(' / ');$('rates').textContent=s.angular_velocity.map(x=>(x*180/Math.PI).toFixed(0)).join(' / ');$('timing').textContent=`${s.hz} / ${s.dropped_steps}`;$('hover').textContent=`理論ホバースロットル: ${(s.hover_throttle*100).toFixed(1)}%`;$('recordStatus').textContent=recording?`記録中: ${log.length} samples`:'表示受信周期（最大50Hz）でCSV記録。';}
const header='time,roll,pitch,yaw,throttle,x,y,z,qw,qx,qy,qz,vx,vy,vz,wx,wy,wz,armed,dropped_steps';
function finishRecording(){recording=false;$('record').textContent='テレメトリ記録開始';const url=URL.createObjectURL(new Blob([[header,...log].join('\n')],{type:'text/csv'}));const a=document.createElement('a');a.href=url;a.download='flight_telemetry.csv';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);}
$('record').onclick=()=>{if(recording)finishRecording();else{log=[];recording=true;$('record').textContent='記録終了・CSV保存';}};
// Lightweight perspective renderer: all objects are defined in the simulator's FLU/ENU-like Z-up space.
const canvas=$('view'), ctx=canvas.getContext('2d');
const add=(a,b)=>a.map((x,i)=>x+b[i]), sub=(a,b)=>a.map((x,i)=>x-b[i]), mul=(a,k)=>a.map(x=>x*k), dot=(a,b)=>a.reduce((n,x,i)=>n+x*b[i],0), cross=(a,b)=>[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]], unit=a=>mul(a,1/(Math.hypot(...a)||1));
function rotate(q,v){const u=q.slice(1),t=mul(cross(u,v),2);return add(v,add(mul(t,q[0]),cross(u,t)));}
function camera(){const p=state.position,q=state.quaternion;const f=rotate(q,[1,0,0]);if(cameraMode==='fpv'){const t=clamp(Number($('tilt').value)||0,0,60)*Math.PI/180;return {p:add(p,rotate(q,[.04,0,.05])),f:rotate(q,[Math.cos(t),0,Math.sin(t)]),r:rotate(q,[0,-1,0]),u:rotate(q,[-Math.sin(t),0,Math.cos(t)])};}let h=unit([f[0],f[1],0]);if(Math.hypot(...h)<.01)h=[1,0,0];const eye=add(p,add(mul(h,-3.4),[0,0,1.8])), forward=unit(sub(add(p,mul(h,1.3)),eye)), right=unit(cross(forward,[0,0,1]));return {p:eye,f:forward,r:right,u:cross(right,forward)};}
let gateFaces = [];
function buildGateFaces(course) {
  const {opening, outer, depth} = course.gate_size;
  const corners = (size, x) => {
    const [w, h] = size.map(v => v / 2);
    return [[x,w,h], [x,-w,h], [x,-w,-h], [x,w,-h]];
  };
  const faces = [];
  for (const gate of course.gates) {
    // RaceEnv uses intrinsic yaw (+Z), pitch (-Y), roll (+X) in ENU.
    const [yaw, pitch, roll] = [gate.yaw_deg, gate.pitch_deg, gate.roll_deg]
      .map(deg => deg * Math.PI / 360);
    const rotations = [[Math.cos(roll), Math.sin(roll), 0, 0],
                       [Math.cos(pitch), 0, -Math.sin(pitch), 0],
                       [Math.cos(yaw), 0, 0, Math.sin(yaw)]];
    const ring = (size, x) => corners(size, x).map(point =>
      add(gate.center, rotations.reduce((v, q) => rotate(q, v), point)));
    const front = ring(outer, -depth/2), back = ring(outer, depth/2);
    const innerFront = ring(opening, -depth/2), innerBack = ring(opening, depth/2);
    for (let i = 0; i < 4; i++) {
      const j = (i+1) % 4;
      for (const [a,b,color] of [[front,innerFront,'#f5a43e'], [back,innerBack,'#f5a43e'],
                                 [front,back,'#b9762b'], [innerFront,innerBack,'#b9762b']]) {
        faces.push({points:[a[i],a[j],b[j],b[i]], color});
      }
    }
  }
  return faces;
}
function render(){const w=canvas.clientWidth,h=canvas.clientHeight,dpr=Math.min(devicePixelRatio||1,2);if(!w||!h)return;if(canvas.width!==Math.round(w*dpr)||canvas.height!==Math.round(h*dpr)){canvas.width=Math.round(w*dpr);canvas.height=Math.round(h*dpr);}ctx.setTransform(dpr,0,0,dpr,0,0);const cam=camera(),focal=h/(2*Math.tan(Math.PI/3.4)),near=.04;const toCam=p=>{const d=sub(p,cam.p);return [dot(d,cam.r),dot(d,cam.u),dot(d,cam.f)];};const project=p=>[w/2+focal*p[0]/p[2],h/2-focal*p[1]/p[2]];
  const sky=ctx.createLinearGradient(0,0,0,h);sky.addColorStop(0,'#45698a');sky.addColorStop(1,'#a4bdcb');ctx.fillStyle=sky;ctx.fillRect(0,0,w,h);
  const commands=[];
  function line(a,b,color,width=1){let x=toCam(a),y=toCam(b);if(x[2]<near&&y[2]<near)return;if(x[2]<near)x=add(x,mul(sub(y,x),(near-x[2])/(y[2]-x[2])));if(y[2]<near)y=add(y,mul(sub(x,y),(near-y[2])/(x[2]-y[2])));commands.push({z:(x[2]+y[2])/2,a:project(x),b:project(y),color,width});}
  function polygon(points,color){let p=points.map(toCam),out=[];for(let i=0;i<p.length;i++){const a=p[i],b=p[(i+1)%p.length],ain=a[2]>=near,bin=b[2]>=near;if(ain)out.push(a);if(ain!==bin)out.push(add(a,mul(sub(b,a),(near-a[2])/(b[2]-a[2]))));}if(out.length>=3)commands.push({z:out.reduce((n,x)=>n+x[2],0)/out.length,poly:out.map(project),color});}
  const cx=Math.floor(state.position[0]),cy=Math.floor(state.position[1]),span=35;
  // Render the ground first, then depth-sort foreground geometry.
  polygon([[cx-span,cy-span,0],[cx+span,cy-span,0],[cx+span,cy+span,0],[cx-span,cy+span,0]],'#3c4a46');
  const ground=commands.splice(0);for(const c of ground)draw(c);
  for(let i=-span;i<=span;i++){const x=cx+i,y=cy+i;line([x,cy-span,.003],[x,cy+span,.003],x%5===0?'#7d9189':'#52645e');line([cx-span,y,.003],[cx+span,y,.003],y%5===0?'#7d9189':'#52645e');}
  for (const face of gateFaces) polygon(face.points, face.color);
  // Fixed size visual model, independent of aerodynamic parameters.
  if(cameraMode==='chase'){const p=add(state.position,[0,0,.035]),q=state.quaternion,body=v=>add(p,rotate(q,v));const r=.020,offset=.023;
    polygon([body([.036,.015,0]),body([.036,-.015,0]),body([-.025,-.018,0]),body([-.025,.018,0])],'#e4e8eb');
    line(body([0,0,0]),body([.12,0,0]),'#ff6969',2);
    for(const x of [-offset,offset])for(const y of [-offset,offset]){const points=[];for(let i=0;i<20;i++){const a=i*Math.PI/10;points.push(body([x+r*Math.cos(a),y+r*Math.sin(a),0]));}for(let i=0;i<20;i++)line(points[i],points[(i+1)%20],x>0?'#f5a43e':'#d3e1e8',2);line(body([x-r,y,0]),body([x+r,y,0]),'#8ca5b8');}
    line(body([-.04,-.04,0]),body([.04,.04,0]),'#d3e1e8',2);line(body([-.04,.04,0]),body([.04,-.04,0]),'#d3e1e8',2);
  }
  commands.sort((a,b)=>b.z-a.z);for(const c of commands)draw(c);
  ctx.fillStyle='#111b29cc';ctx.fillRect(12,12,155,32);ctx.fillStyle='#edf6ff';ctx.font='bold 13px system-ui';ctx.fillText(`${cameraMode.toUpperCase()} / ${state.armed?'ARMED':'DISARMED'}`,23,32);
  function draw(c){ctx.beginPath();if(c.poly){ctx.moveTo(...c.poly[0]);for(const p of c.poly.slice(1))ctx.lineTo(...p);ctx.closePath();ctx.fillStyle=c.color;ctx.fill();}else{ctx.moveTo(...c.a);ctx.lineTo(...c.b);ctx.strokeStyle=c.color;ctx.lineWidth=c.width;ctx.stroke();}}
}
function frame(now){poll(now);render();requestAnimationFrame(frame);}
renderMapping(4);connect();requestAnimationFrame(frame);
