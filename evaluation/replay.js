const terminationReasons = {finished:'完走',collision:'衝突',lost_control:'制御不能',out_of_bounds:'範囲逸脱',time_limit:'時間上限',step_limit:'ステップ上限'};
function lapProgress(passed, gates, laps = 1) {
  return Math.floor(passed / gates)+'/'+laps+' 周 · '+passed+'/'+(gates*laps)+' 基';
}

function modelName(path) {
  return path === 'actor.pt' ? '標準モデル' : path.split('/')[1];
}

function chart(id) {
  const canvas = document.getElementById(id), w = canvas.clientWidth, h = canvas.clientHeight;
  const ratio = window.devicePixelRatio || 1;
  canvas.width = Math.round(w*ratio); canvas.height = Math.round(h*ratio);
  const ctx = canvas.getContext('2d');
  ctx.scale(ratio,ratio); ctx.font = '12px system-ui';
  return {ctx,w,h};
}
function line(ctx,points,color,dashed=false) {
  ctx.strokeStyle=color; ctx.lineWidth=2; ctx.setLineDash(dashed?[5,4]:[]);
  ctx.beginPath();
  points.forEach(([x,y],i)=>i===0?ctx.moveTo(x,y):ctx.lineTo(x,y));
  ctx.stroke(); ctx.setLineDash([]);
}
function tickSpacing(min, max, count) {
  const rough = (max - min) / Math.max(1, count);
  const magnitude = 10 ** Math.floor(Math.log10(rough));
  return [1, 2, 5, 10].find(n => n * magnitude >= rough) * magnitude;
}

function ticks(min, max, step) {
  const values = [];
  for (let i = Math.ceil(min / step); i <= Math.floor(max / step); i++) {
    values.push(Number((i * step).toPrecision(10)));
  }
  return values;
}

function axes(canvas, xRange, yRange, xLabel, yLabel, equalScale = false) {
  const {ctx, w, h} = canvas;
  const left = 56, right = w - 18, top = 18, bottom = h - 46;
  const width = right - left, height = bottom - top;
  let [xmin, xmax] = xRange, [ymin, ymax] = yRange;
  if (equalScale) {
    const scale = Math.min(width / (xmax - xmin), height / (ymax - ymin));
    const cx = (xmin + xmax) / 2, cy = (ymin + ymax) / 2;
    xmin = cx - width / (2 * scale); xmax = cx + width / (2 * scale);
    ymin = cy - height / (2 * scale); ymax = cy + height / (2 * scale);
  }
  const x = v => left + width * (v - xmin) / (xmax - xmin);
  const y = v => bottom - height * (v - ymin) / (ymax - ymin);
  ctx.save();
  ctx.strokeStyle = '#354145'; ctx.fillStyle = '#b9c5c7'; ctx.lineWidth = 1;
  ctx.textAlign = 'center';
  for (const value of ticks(xmin, xmax, equalScale ? 1 : tickSpacing(xmin, xmax, width / 72))) {
    const px = x(value);
    ctx.beginPath(); ctx.moveTo(px, top); ctx.lineTo(px, bottom); ctx.stroke();
    ctx.fillText(String(value), px, bottom + 16);
  }
  ctx.textAlign = 'right';
  for (const value of ticks(ymin, ymax, 1)) {
    const py = y(value);
    ctx.beginPath(); ctx.moveTo(left, py); ctx.lineTo(right, py); ctx.stroke();
    ctx.fillText(String(value), left - 6, py + 4);
  }
  ctx.strokeStyle = '#738184'; ctx.strokeRect(left, top, width, height);
  ctx.textAlign = 'center'; ctx.fillText(xLabel, (left + right) / 2, h - 6);
  ctx.translate(13, (top + bottom) / 2); ctx.rotate(-Math.PI / 2);
  ctx.fillText(yLabel, 0, 0); ctx.restore();
  return {x, y, top, bottom};
}

function drawCourse(gates) {
  const canvas = chart('courseMap');
  if (!gates?.length || canvas.w < 90) return;
  const range = axis => {
    const coords = gates.map(g => g.center[axis]);
    const pad = Math.max(1, ...gates.map(g => g.opening[0] / 2)) + 0.3;
    return [Math.min(...coords) - pad, Math.max(...coords) + pad];
  };
  const plane = axes(canvas, range(0), range(1), 'X (m)', 'Y (m)', true);
  const points = gates.map(g => [plane.x(g.center[0]), plane.y(g.center[1])]);
  line(canvas.ctx, points, '#637781', true);
  gates.forEach((gate, i) => {
    const [x, y] = points[i];
    const angle = gate.yaw_deg * Math.PI / 180;
    const radius = gate.opening[0] * (plane.x(1) - plane.x(0)) / 2;
    const dx = Math.sin(angle) * radius, dy = Math.cos(angle) * radius;
    line(canvas.ctx, [[x-dx, y-dy], [x+dx, y+dy]], '#90dfa8');
    canvas.ctx.fillStyle = '#edf1eb';
    canvas.ctx.fillText(String(i+1), x+5, y-6);
  });
}

function lastApproach(data) {
  if (data.result.reason === 'finished') return '';
  const last = data.frames.at(-1), gate = data.gates[last.target];
  const yaw = gate.yaw_deg * Math.PI / 180, c = Math.cos(yaw), s = Math.sin(yaw);
  let previous, nearest = Infinity;
  const label = '目標 G'+(last.target+1);
  for (const frame of data.frames) {
    if (frame.passed !== last.passed) continue;
    const [x,y,z] = frame.truth.map((v,k) => v - gate.center[k]);
    nearest = Math.min(nearest, Math.hypot(x,y,z));
    const depth = c*x+s*y, side = -s*x+c*y;
    if (previous && previous.depth < 0 && depth >= 0) {
      const fraction = -previous.depth/(depth-previous.depth);
      const lateral = previous.side+fraction*(side-previous.side);
      const height = previous.z+fraction*(z-previous.z);
      return label+' の面を横切った位置は中心から横 '+Math.abs(lateral).toFixed(2)+' m、上下 '+
        Math.abs(height).toFixed(2)+' m（開口 '+gate.opening.join(' × ')+' m、記録真値の補間）';
    }
    previous = {depth,side,z};
  }
  return label+' の中心まで最短 '+nearest.toFixed(2)+' m。記録真値に正方向の横断はありません。';
}

const observationLabels = [
  '目標基準の位置 X (m)', '目標基準の位置 Y (m)', '目標基準の位置 Z (m)',
  '目標基準の速度 X (m/s)', '目標基準の速度 Y (m/s)', '目標基準の速度 Z (m/s)',
  'ロール (rad)', 'ピッチ (rad)', '目標相対ヨー (rad)',
  '機体角速度 Roll (rad/s)', '機体角速度 Pitch (rad/s)', '機体角速度 Yaw (rad/s)',
  '次ゲート相対位置 X (m)', '次ゲート相対位置 Y (m)', '次ゲート相対位置 Z (m)',
  '次ゲート相対ヨー (rad)', '前回 Roll', '前回 Pitch', '前回 Yaw', '前回 Throttle',
];
const actionLabels = ['Roll', 'Pitch', 'Yaw', 'Throttle'];

function inferenceTable(id, labels, frames, key) {
  const body = document.getElementById(id);
  const rows = labels.map((label, index) => {
    const peak = key === 'action' ? 1 : frames.reduce((max, frame) => {
      const value = frame[key]?.[index];
      return Number.isFinite(value) ? Math.max(max, Math.abs(value)) : max;
    }, 0) || 1;
    const low = key === 'action' && index === 3 ? 0 : -peak, high = peak;
    const zero = -low / (high - low) * 100;
    const row = document.createElement('tr'), heading = document.createElement('th');
    const plot = document.createElement('td'), value = document.createElement('td');
    const track = document.createElement('div'), bar = document.createElement('span');
    heading.scope = 'row'; heading.textContent = label;
    track.className = 'inferenceTrack'; track.setAttribute('aria-hidden', 'true');
    track.style.setProperty('--zero', zero+'%');
    track.title = low+' ～ '+high;
    track.append(bar); plot.append(track);
    value.className = 'inferenceValue';
    row.append(heading, plot, value);
    return {row, value, bar, low, high, zero};
  });
  body.replaceChildren(...rows.map(item => item.row));
  return frame => rows.forEach(({value, bar, low, high, zero}, index) => {
    const values = frame[key], current = values?.[index];
    bar.hidden = !Number.isFinite(current);
    value.textContent = values === undefined ? '未記録' : values === null ? '推論なし' :
      Number.isFinite(current) ? current.toFixed(4) : '不正な値';
    value.title = Number.isFinite(current) ? String(current) : '';
    if (!bar.hidden) {
      const end = (current - low) / (high - low) * 100;
      bar.style.left = Math.min(zero, end)+'%';
      bar.style.width = Math.abs(end - zero)+'%';
    }
  });
}

// Playback uses recorded simulation timestamps, independently of the simulator.
const updateReplay = (() => {
  const element = id => document.getElementById(id);
  const select = element('record'), seek = element('seek');
  const blue = '#82b8dc', amber = '#ffc477', green = '#90dfa8';
  let flight, request = 0, playing = false, started = 0, timeOrigin = 0, filesKey = null;
  let drawInputs, drawOutputs;

  function draw() {
    if (!flight || element('replay').hidden) return;
    const i=Number(seek.value), frames=flight.frames, f=frames[i], past=frames.slice(0,i+1);
    const map = chart('flightMap'), ctx = map.ctx, b = flight.bounds;
    const plane = axes(map, [b.x0,b.x1], [b.y0,b.y1], 'X (m)', 'Y (m)', true);
    const xy = ([x,y]) => [plane.x(x), plane.y(y)];
    const scale = plane.x(1) - plane.x(0);
    flight.gates.forEach((g,n)=>{
      const [x,y]=xy(g.center), a=g.yaw_deg*Math.PI/180, c=Math.cos(a), s=Math.sin(a);
      const radius=g.opening[0]*scale/2, color=n===f.target?green:'#88969b';
      line(ctx,[[x-s*radius,y-c*radius],[x+s*radius,y+c*radius]],color);
      ctx.fillStyle=color;ctx.fillText(String(n+1),x+5,y-9);
      if(n===f.target){
        ctx.save();ctx.translate(x,y);ctx.rotate(-a);
        line(ctx,[[0,0],[18,0],[13,-4],[18,0],[13,4]],color);ctx.restore();
      }
    });
    for (const [key,color] of [['truth',blue],['estimate',amber]]) {
      line(ctx,past.map(p=>xy(p[key])),color,key==='estimate');
      const [x,y]=xy(f[key]);ctx.fillStyle=color;ctx.beginPath();ctx.arc(x,y,key==='truth'?5:3,0,2*Math.PI);ctx.fill();
    }
    const alt=chart('altitude'), g=alt.ctx, last=frames.at(-1).t;
    const profile = axes(alt, [0,last || 1], [b.z0,b.z1], '時間 (s)', 'Z (m)');
    const {x:ax, y:ay} = profile;
    for(const [key,col] of [['truth',blue],['estimate',amber]]) line(g,frames.map(p=>[ax(p.t),ay(p[key][2])]),col,key==='estimate');
    line(g,[[ax(f.t),profile.top],[ax(f.t),profile.bottom]],green);
    const values=f.action?.map(v=>v.toFixed(2)).join('  ') || '終了';
    element('readout').textContent='時刻 '+f.t.toFixed(2)+' s　入力の経過時間 '+Math.round((f.t-f.measured)*1000)+' ms　入力 '+(f.valid?'有効':'無効')+
      '\n目標 G'+(f.target+1)+'　通過 '+lapProgress(f.passed, flight.gates.length, flight.result.target_laps)+'　RPYT  '+values;
    drawInputs(f); drawOutputs(f);
    element('inferenceStatus').textContent = f.action === null ? '終了フレームでは推論を実行していません。' :
      f.observation === undefined ? 'この記録には推論入力が保存されていません。再評価すると表示されます。' : '';
  }
  function stop(){playing=false;element('play').textContent='再生';}
  function tick(now){
    if(!playing)return;
    const t=timeOrigin+(now-started)/1000;
    let i=Number(seek.value);
    while(i+1<flight.frames.length && flight.frames[i+1].t<=t)i++;
    seek.value=i;draw();
    if(i===flight.frames.length-1)stop();else requestAnimationFrame(tick);
  }
  element('play').onclick=()=>{
    if(playing){stop();return;}
    if(Number(seek.value)===flight.frames.length-1)seek.value=0;
    started=performance.now();timeOrigin=flight.frames[Number(seek.value)].t;
    playing=true;element('play').textContent='一時停止';requestAnimationFrame(tick);
  };
  seek.oninput=()=>{stop();draw();};
  for(const [id,step] of [['back',-1],['next',1]])element(id).onclick=()=>{
    stop();seek.value=Number(seek.value)+step;draw();
  };
  async function load() {
    const token=++request;
    stop();flight=null;element('player').hidden=true;element('empty').hidden=false;
    if(!select.value){element('empty').textContent='評価が終了すると、ここで飛行を再生できます。';return;}
    element('empty').textContent='記録を読み込み中…';
    try{
      const response=await fetch('/api/replay/'+encodeURIComponent(select.value));
      if(!response.ok)throw Error();
      const data=await response.json();
      if(token!==request)return;
      const points=data.gates.map(g=>g.center).concat(data.frames.flatMap(p=>[p.truth,p.estimate]));
      const extent=k=>points.reduce(([lo,hi],p)=>[Math.min(lo,p[k]),Math.max(hi,p[k])],[Infinity,-Infinity]);
      const [x0,x1]=extent(0),[y0,y1]=extent(1),[z0,z1]=extent(2);
      data.bounds={x0:x0-1,x1:x1+1,y0:y0-1,y1:y1+1,z0:Math.min(0,z0),z1:Math.max(1,z1+.2)};
      flight=data;seek.max=data.frames.length-1;seek.value=0;
      drawInputs = inferenceTable('modelInputs', observationLabels, data.frames, 'observation');
      drawOutputs = inferenceTable('modelOutputs', actionLabels, data.frames, 'action');
      element('player').hidden=false;element('empty').hidden=true;
      const r=data.result;
      const details = {floor:'床',ceiling:'天井',wall:'壁',gate_frame:'ゲート枠',angular_rate:'角速度超過',disarmed:'アーム解除'};
      const end = (terminationReasons[r.reason] || r.reason) + (details[r.detail] ? '（'+details[r.detail]+'）' : '');
      element('summary').textContent=data.course+'　'+(data.source==='mock'?'EKF モック':'真値入力')+'　Seed '+data.seed+
        '　'+end+' · '+r.elapsed.toFixed(2)+' 秒　通過 '+lapProgress(r.gates_passed, data.gates.length, r.target_laps)+'　累積報酬 '+r.reward.toFixed(2) +
        (r.reason === 'finished' ? '' : '。'+lastApproach(data));
      draw();
    }catch{if(token===request)element('empty').textContent='飛行記録を読み込めませんでした。';}
  }
  select.onchange=load;
  window.addEventListener('resize',draw);
  return (mode,files, results)=>{
    const pane=element('replay'), wasHidden=pane.hidden;
    pane.hidden=mode!=='evaluate';
    if(pane.hidden){stop();return;}
    const key=JSON.stringify(files);
    if(filesKey!==key){
      filesKey=key;select.replaceChildren(...files.map(name=>new Option(results?.get(name) || name.replace(/_[a-f0-9]{8}\.json$/,''),name)));
      load();
    }else if(wasHidden)draw();
  };
})();

// Completed evaluations have immutable reports. Older and interrupted runs
// remain available in the full replay list.
const updateReports = (() => {
  const get = id => document.getElementById(id), select = get('batch');
  let reportsKey, activeMode, snapshot, report, generation = 0;
  function showFlights() {
    const labels = report && new Map(report.results.map(r => [r.replay,
      'シード '+r.seed+' · '+lapProgress(r.gates_passed, report.conditions.layout.gates.length, report.conditions.laps)+' · '+terminationReasons[r.reason]]));
    updateReplay(activeMode, labels ? [...labels.keys()] : snapshot?.replays || [], labels);
  }
  function actorLabel(digest) {
    const path = Object.keys(snapshot?.models || {}).find(p => snapshot.models[p] === digest);
    return (path ? modelName(path)+' · ' : '')+digest.slice(0,8);
  }
  function metric(label, value) {
    const box = document.createElement('div'), number = document.createElement('strong'), caption = document.createElement('span');
    box.className = 'metric'; number.textContent = value; caption.textContent = label;
    box.append(number, caption); return box;
  }
  async function load() {
    const token = ++generation;
    report = null;
    get('reportSettings').hidden = true;
    get('metrics').replaceChildren();
    get('outcomes').textContent = get('comparison').textContent = '';
    if (!select.value) {
      get('recordMeta').textContent = '各走を下のリプレイで確認できます。評価が指定の走数まで終わると、ここに集計が追加されます。';
      showFlights(); return;
    }
    get('recordMeta').textContent = '評価結果を読み込み中…';
    updateReplay(activeMode, []);
    try {
      const response = await fetch('/api/report/'+encodeURIComponent(select.value));
      if (!response.ok) throw Error();
      const data = await response.json();
      if (token !== generation) return;
      report = data;
      const c = report.conditions, s = report.summary, n = s.episodes;
      get('reportSettings').hidden = false;
      const {layout, ...parameters} = c;
      get('parameters').textContent = JSON.stringify(parameters, null, 2);
      const rate = k => Math.round(100*k/n)+'%';
      get('recordMeta').textContent = c.course+' · '+(c.source==='mock'?'EKF モック':'真値')+' · '+(c.laps || 1)+'周 · シード '+c.seed+'〜'+(c.seed+n-1)+' · モデル '+actorLabel(report.actor);
      get('metrics').replaceChildren(metric('最初のゲートを通過',rate(s.first_gate)+' ('+s.first_gate+'/'+n+')'),
        metric('平均通過数 / 全ゲート',s.mean_gates.toFixed(1)+' / '+(c.layout.gates.length*(c.laps || 1))),
        metric('完走率',rate(s.finished)+' ('+s.finished+'/'+n+')'));
      get('outcomes').textContent = '終了理由　'+Object.entries(s.reasons).map(([why,k])=>(terminationReasons[why]||why)+' '+k+'走').join(' · ');
      const other = report.comparison;
      get('comparison').textContent = other
        ? '同条件の別モデル '+actorLabel(other.actor)+' の成績　初回通過 '+rate(other.summary.first_gate)+' · 平均 '+other.summary.mean_gates.toFixed(1)+' 基 · 完走 '+rate(other.summary.finished)
        : '同じ条件で別モデルを評価すると、ここに成績を並べて表示します。';
      showFlights();
    } catch {
      if (token === generation) get('recordMeta').textContent = '評価結果を読み込めませんでした。';
    }
  }
  select.onchange = load;
  function batchDate(filename) {
    const stamp = filename.slice(0,15);
    const iso = stamp.replace(/^(\d{4})(\d{2})(\d{2})T(\d{2})(\d{2})(\d{2})$/, '$1-$2-$3T$4:$5:$6Z');
    return new Date(iso).toLocaleString('ja-JP');
  }
  return (mode,state) => {
    activeMode = mode; snapshot = state;
    get('reports').hidden = mode !== 'evaluate';
    if (mode !== 'evaluate' || !state) { updateReplay(mode, []); return; }
    const model = state.models[get('model').value];
    const course = get('course').value, source = get('source').value;
    const seed = get('seed').valueAsNumber, episodes = get('count').valueAsNumber;
    const key = JSON.stringify([state.reports, model, course, source, seed, episodes, get('laps').value]);
    if (key !== reportsKey) {
      reportsKey = key;
      const batches = Object.entries(state.reports);
      const options = batches.map(([file, c]) => new Option(
        batchDate(file)+' · '+actorLabel(c.actor)+' · '+c.course+' · '+(c.source==='mock'?'モック':'真値')+' · '+(c.laps || 1)+'周 × '+c.episodes+'走', file));
      select.replaceChildren(...options, new Option('すべてのリプレイ（個別）',''));
      const sameModel = batches.filter(([, c]) => c.actor === model);
      const sameCourse = sameModel.filter(([, c]) => c.course === course && c.source === source);
      const matching = sameCourse.find(([, c]) => c.seed === seed && c.episodes === episodes && (c.laps || 1) === get('laps').valueAsNumber) || sameCourse[0] || sameModel[0];
      if (matching) select.value = matching[0];
      load();
    } else if (report || !select.value) showFlights();
  };
})();
