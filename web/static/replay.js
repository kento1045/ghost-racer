const terminationReasons = {finished:'完走',collision:'衝突',lost_control:'制御不能',out_of_bounds:'範囲逸脱',time_limit:'時間上限',step_limit:'ステップ上限'};
function lapProgress(passed, gates, laps = 1) {
  return Math.floor(passed / gates)+'/'+laps+' 周 · '+passed+'/'+(gates*laps)+' 基';
}

function modelName(path) {
  return path === 'actor.pt' ? '標準モデル' : path.split('/')[1];
}

const plotOptions = {responsive: true, displayModeBar: false};

function plotLayout(xTitle, yTitle) {
  return {
    margin: {l: 58, r: 20, t: 8, b: 48},
    xaxis: {title: {text: xTitle}}, yaxis: {title: {text: yTitle}},
    legend: {orientation: 'h'}, font: {size: 12},
  };
}

function gateTrace(gate, i) {
  const [x, y] = gate.center;
  const angle = gate.yaw_deg * Math.PI / 180;
  const radius = gate.opening[0] / 2;
  const dx = -Math.sin(angle) * radius, dy = Math.cos(angle) * radius;
  return {
    x: [x-dx, x, x+dx], y: [y-dy, y, y+dy], mode: 'lines+text',
    text: ['', 'G'+(i+1), ''], textposition: 'top center', line: {color: '#657169', width: 3},
    showlegend: false, hoverinfo: 'skip',
  };
}

function drawCourse(gates) {
  if (!gates?.length) return;
  const layout = plotLayout('X (m)', 'Y (m)');
  layout.yaxis.scaleanchor = 'x';
  const path = {
    x: gates.map(g => g.center[0]), y: gates.map(g => g.center[1]),
    mode: 'lines', line: {color: '#adb4bc', dash: 'dot'}, showlegend: false,
  };
  Plotly.react('courseMap', [path, ...gates.map(gateTrace)], layout, plotOptions);
}

function plotFlight({frames, gates}) {
  const paths = [], heights = [];
  for (const [key, name, color, dash] of [
    ['truth', '真値', '#2164a0', 'solid'], ['estimate', '推定値', '#b05b16', 'dash'],
  ]) {
    const trace = {name, mode: 'lines', line: {color, dash}};
    paths.push({...trace, x: frames.map(f => f[key][0]), y: frames.map(f => f[key][1])});
    heights.push({...trace, x: frames.map(f => f.t), y: frames.map(f => f[key][2])});
  }
  const marker = {mode: 'markers', showlegend: false, x: [], y: [], marker: {size: 9, color: '#172432'}};
  const target = {...marker, marker: {size: 13, symbol: 'triangle-up', color: '#348653'}};
  const layout = plotLayout('X (m)', 'Y (m)');
  layout.yaxis.scaleanchor = 'x';
  Plotly.react('flightMap', [...paths, marker, target, ...gates.map(gateTrace)], layout, plotOptions);
  Plotly.react('altitude', [...heights, marker], plotLayout('時間 (s)', '高度 (m)'), plotOptions);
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

function inferenceTable(id, labels, key) {
  const body = document.getElementById(id);
  body.replaceChildren();
  const cells = labels.map(label => {
    const row = body.insertRow();
    const heading = document.createElement('th');
    heading.scope = 'row';
    heading.textContent = label;
    row.append(heading);
    return row.insertCell();
  });
  return frame => cells.forEach((cell, index) => {
    const value = frame[key]?.[index];
    cell.textContent = Number.isFinite(value) ? value.toFixed(4) : '—';
    cell.title = Number.isFinite(value) ? String(value) : '';
  });
}

// Playback uses recorded simulation timestamps, independently of the simulator.
const updateReplay = (() => {
  const element = id => document.getElementById(id);
  const select = element('record'), seek = element('seek');
  let flight, request = 0, playing = false, started = 0, timeOrigin = 0, filesKey = null;
  let drawInputs, drawOutputs;

  function draw() {
    if (!flight || element('replay').hidden) return;
    const f = flight.frames[Number(seek.value)];
    const gate = flight.gates[f.target % flight.gates.length];
    Plotly.restyle('flightMap', {
      x: [[f.truth[0]], [gate.center[0]]], y: [[f.truth[1]], [gate.center[1]]],
      'marker.angle': [0, 90 - gate.yaw_deg],
    }, [2, 3]);
    Plotly.restyle('altitude', {x: [[f.t]], y: [[f.truth[2]]]}, [2]);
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
    if (i !== Number(seek.value)) { seek.value=i; draw(); }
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
      flight=data;seek.max=data.frames.length-1;seek.value=0;
      drawInputs = inferenceTable('modelInputs', observationLabels, 'observation');
      drawOutputs = inferenceTable('modelOutputs', actionLabels, 'action');
      element('player').hidden=false;element('empty').hidden=true;
      plotFlight(data);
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
  return (files, results)=>{
    const pane=element('replay'), wasHidden=pane.hidden;
    pane.hidden = !files.length;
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
  let reportsKey, snapshot, report, generation = 0;
  function showFlights() {
    const labels = report && new Map(report.results.map(r => [r.replay,
      'シード '+r.seed+' · '+lapProgress(r.gates_passed, report.conditions.layout.gates.length, report.conditions.laps)+' · '+terminationReasons[r.reason]]));
    updateReplay(labels ? [...labels.keys()] : snapshot?.replays || [], labels);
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
    updateReplay([]);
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
        : '';
      showFlights();
    } catch {
      if (token === generation) get('recordMeta').textContent = '評価結果を読み込めませんでした。';
    }
  }
  select.onchange = load;
  function batchDate(filename) {
    const stamp = filename.split('/').pop().slice(0,15);
    const iso = stamp.replace(/^(\d{4})(\d{2})(\d{2})T(\d{2})(\d{2})(\d{2})$/, '$1-$2-$3T$4:$5:$6Z');
    return new Date(iso).toLocaleString('ja-JP');
  }
  return (mode,state,profile) => {
    snapshot = state;
    get('reports').hidden = !state.replays.length && !Object.keys(state.reports).length;
    const model = state.models[get('model').value];
    const course = profile.course.split('/').pop().replace(/\.json$/, ''), source = profile.source;
    const seed = profile.seed, episodes = profile.episodes;
    const key = JSON.stringify([mode, state.reports, model, course, source, seed, episodes, profile.laps]);
    if (key !== reportsKey) {
      reportsKey = key;
      const batches = Object.entries(state.reports);
      const options = batches.map(([file, c]) => new Option(
        batchDate(file)+' · '+actorLabel(c.actor)+' · '+c.course+' · '+(c.source==='mock'?'モック':'真値')+' · '+(c.laps || 1)+'周 × '+c.episodes+'走', file));
      select.replaceChildren(...options, new Option('すべてのリプレイ（個別）',''));
      const sameModel = batches.filter(([, c]) => c.actor === model);
      const sameCourse = sameModel.filter(([, c]) => c.course === course && c.source === source);
      const matching = sameCourse.find(([, c]) => c.seed === seed && c.episodes === episodes && (c.laps || 1) === profile.laps) || sameCourse[0] || sameModel[0];
      if (mode === 'evaluate' && matching) select.value = matching[0];
      load();
    } else if (report || !select.value) showFlights();
  };
})();
