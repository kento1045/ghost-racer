const updateSimulation = (() => {
  const history = el('simHistory'), video = el('simVideo'), plot = el('simPlot');
  const labels = {model:'制御モデル', initial:'初期指令', invalid_estimate:'推定無効',
                  stale_estimate:'推定期限切れ', fixed_test:'固定試験'};
  let viewKey = null, generation = 0, timestamps = [], rows = [], origin = 0, fps = 60;

  function clear() {
    ++generation;
    previousFrame = -1;
    video.pause();
    video.removeAttribute('src');
    video.load();
    rows = [];
    timestamps = [];
    el('simPlayback').hidden = true;
  }

  let previousFrame = -1;
  function sync(mediaTime = video.currentTime) {
    if (!timestamps.length || !rows.length || el('simPlayback').hidden) return;
    const index = Math.min(timestamps.length - 1, Math.floor(mediaTime * fps + 1e-6));
    if (index === previousFrame) return;
    previousFrame = index;
    const capture = timestamps[index];
    const relative = capture - origin;
    Plotly.relayout(plot, {'shapes[0].x0':relative, 'shapes[0].x1':relative});
    el('simReadout').textContent = 'フレーム ' + (index + 1) + ' · 撮影時刻 ' + relative.toFixed(3) + ' 秒';
  }
  if (video.requestVideoFrameCallback) {
    const presented = (_now, frame) => {
      sync(frame.mediaTime);
      video.requestVideoFrameCallback(presented);
    };
    video.requestVideoFrameCallback(presented);
  } else {
    video.addEventListener('timeupdate', () => sync());
  }
  video.addEventListener('seeked', () => sync());
  video.addEventListener('error', () => {
    if (video.hasAttribute('src')) el('simMessage').textContent = '録画を再生できませんでした。';
  });

  async function load() {
    clear();
    const token = generation;
    if (!history.value) return;
    const base = '/api/simulations/' + encodeURIComponent(history.value) + '/';
    el('simMessage').textContent = '記録を読み込み中…';
    try {
      const [log, meta] = await Promise.all([fetch(base+'steps'), fetch(base+'summary')]);
      if (!log.ok || !meta.ok) throw Error('保存記録を取得できませんでした。');
      const [text, summary] = await Promise.all([log.text(), meta.json()]);
      if (token !== generation) return;
      rows = text.trim().split('\n').filter(Boolean).map(line => JSON.parse(line));
      timestamps = rows.flatMap(row => row.frames.map(frame => frame.timestamp));
      if (!timestamps.length) throw Error('録画フレームがありません。');
      origin = summary.start_time ?? rows[0].timestamp - .01;
      fps = summary.video_fps || 60;
      const time = rows.map(row => row.timestamp - origin);
      const sent = rows.map((row, i) => (row.command.timestamp ?? (i ? rows[i-1].timestamp : origin)) - origin);
      const traces = ['ロール','ピッチ','ヨー','スロットル'].map((name, i) => ({
        name, x:sent, y:rows.map(row => row.command.sticks[i]), mode:'lines', line:{shape:'hv'}
      }));
      traces.push({name:'推定状態', x:time, y:rows.map(row => row.estimate_valid ? '有効' : '無効'),
                   mode:'lines', line:{shape:'hv'}, yaxis:'y2'});
      traces.push({name:'指令元', x:sent, y:rows.map(row => labels[row.command.source] || row.command.source),
                   mode:'lines', line:{shape:'hv'}, yaxis:'y3'});
      const layout = plotLayout('シミュレーション時間 (秒)', '指令値');
      Object.assign(layout, {margin:{l:95,r:15,t:10,b:75},
        yaxis:{...layout.yaxis,domain:[.49,1],range:[-1.1,1.1]},
        yaxis2:{type:'category',domain:[.27,.41]}, yaxis3:{type:'category',domain:[0,.19]},
        shapes:[{type:'line',xref:'x',yref:'paper',x0:0,x1:0,y0:0,y1:1,line:{color:'#253440',width:1}}]});
      el('simPlayback').hidden = false;
      el('simStepsLink').href = base+'steps';
      el('simLogLink').href = base+'log';
      await Plotly.react(plot, traces, layout, plotOptions);
      if (token !== generation) return;
      el('simMessage').textContent = rows.length + ' ステップ · ' + timestamps.length + ' フレーム';
      video.src = base+'video';
      sync();
    } catch (error) {
      if (token === generation) el('simMessage').textContent = error.message;
    }
  }
  history.onchange = load;

  return async (state, selected) => {
    const running = state?.mode === 'sim' && ['running','stopping'].includes(state.status);
    const key = selected && state && !running ? (state.simRun || '') + state.status : null;
    if (key === viewKey) return;
    viewKey = key;
    clear();
    el('simResults').hidden = key === null;
    if (key === null) return;
    const token = generation;
    try {
      const response = await fetch('/api/simulations', {cache:'no-store'});
      if (!response.ok) throw Error('実行記録を取得できませんでした。');
      const runs = await response.json();
      if (token !== generation) return;
      history.replaceChildren(...runs.map(run => new Option(run.id + (run.status === 'interrupted' ? '（中断）' : ''), run.id)));
      if (runs.some(run => run.id === state.simRun)) history.value = state.simRun;
      if (runs.length) load();
      else el('simMessage').textContent = '保存されたシミュレーションはありません。';
    } catch (error) {
      if (token === generation) el('simMessage').textContent = error.message;
    }
  };
})();
