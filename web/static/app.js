const names = {train: '学習', evaluate: '評価', sim: 'シミュレーション'};
const states = {running: '実行中', stopping: '停止中', stopped: '停止済み', completed: '完了', failed: '失敗'};
const el = id => document.getElementById(id);
let state = null, busy = false;
let profile = null;
let profileRequest = 0;
let loadingProfile = false;
let profileError = '';
let connectionError = '';
let starting = false;
let requestVersion = 0;
const initialName = new URLSearchParams(location.search).get('config');

async function selectProfile() {
  const name = el('profile').value;
  const request = ++profileRequest;
  loadingProfile = Boolean(name);
  profileError = '';
  profile = null;
  coursePicked = false;
  el('editProfile').href = '/settings?config=' + encodeURIComponent(name);
  render();
  if (!name) return;
  try {
    const config = await readConfig('/' + encodeURIComponent(name));
    if (request !== profileRequest) return;
    // Keep a course the user picked while this profile was loading.
    if (!coursePicked) el('course').value = config.course;
    profile = config;
  } catch (error) {
    if (request !== profileRequest) return;
    profileError = name + '：' + error.message;
  }
  loadingProfile = false;
  render();
}
el('profile').onchange = selectProfile;

async function readConfig(suffix = '') {
  const response = await fetch('/api/configs' + suffix, {cache: 'no-store'});
  if (!response.ok) throw Error('設定を読み込めませんでした。');
  return response.json();
}

let coursePicked = false;
let catalogReady = false;

async function loadCatalog() {
  try {
    const catalog = await readConfig();
    const profiles = el('profile');
    const courses = el('course');
    profiles.replaceChildren(...catalog.files.map(name => new Option(name, name)));
    if (catalog.files.includes(initialName)) profiles.value = initialName;
    courses.replaceChildren(...catalog.courses.map(path => new Option(path.split('/').pop(), path)));
    courses.disabled = !courses.options.length;
    catalogReady = true;
    await selectProfile();
  } catch (error) {
    profileError = error.message;
    render();
    setTimeout(loadCatalog, 1000);
  }
}

function render() {
  const running = state && ['running', 'stopping'].includes(state.status);
  const sim = el('mode').value === 'sim';
  el('trainingResults').hidden = sim;
  el('mode').disabled = busy || Boolean(running);
  el('simModelField').hidden = el('simDurationField').hidden = !sim;
  el('simSeconds').disabled = !sim || Boolean(running);
  el('simModel').disabled = !sim || Boolean(running);
  el('start').textContent = names[el('mode').value] + 'を開始';
  if (state) {
    const models = Object.keys(state.models);
    el('simModelLabel').textContent = '制御モデル（' + models.length + '件）';
    if (JSON.stringify(models) !== el('simModel').dataset.models) {
      const selected = el('simModel').value;
      el('simModel').replaceChildren(...models.map(path => new Option(path, path)));
      if (models.includes(selected)) el('simModel').value = selected;
      el('simModel').dataset.models = JSON.stringify(models);
    }
  }
  let reason = '';
  if (!state) reason = connectionError || 'サーバーの状態を確認しています…';
  else if (running) reason = '現在のジョブが終了すると開始できます。';
  else if (busy) reason = 'リクエストを送信しています…';
  else if (!profile) reason = profileError || (!catalogReady || el('profile').options.length ? '設定を読み込んでいます…' : '保存済み設定がありません。');
  else if (!el('course').value) reason = 'コースレイアウトを選択してください。';
  else if (sim && !el('simModel').value) reason = '制御モデルを選択してください。';
  else if (sim && (!el('simSeconds').value || !el('simSeconds').validity.valid)) reason = '実行時間は1〜600の整数で指定してください。';
  el('startReason').textContent = reason;
  el('start').disabled = Boolean(reason);
  el('stop').disabled = busy || state?.status !== 'running';
  renderProgress();
  if (typeof updateSimulation === 'function') updateSimulation(state, sim);
}

function renderProgress() {
  const log = el('simErrorLog');
  log.hidden = !(state?.mode === 'sim' && state.simRun && state.status === 'failed');
  if (!log.hidden) log.href = '/api/simulations/' + encodeURIComponent(state.simRun) + '/log';
  const bar = el('jobProgress');
  let status = state ? '待機中' : 'サーバーに接続できません';
  bar.hidden = !starting && !state?.mode;
  if (starting) {
    bar.removeAttribute('value');
    status = names[el('mode').value] + 'の開始をリクエスト中…';
  } else if (state?.mode) {
    const phase = state.episode ? '評価' : names[state.mode];
    status = phase + ' · ' + states[state.status];
    if (state.mode === 'sim') {
      const phases = {preparing: '準備中', running: '実行中', saving: '保存中'};
      const label = state.status === 'running' ? phases[state.simPhase] : states[state.status];
      status = 'シミュレーション · ' + label + ' · ' + state.step + ' / ' + state.requested + ' ステップ';
      bar.max = state.requested;
      bar.value = state.step;
    } else if (state.episode) {
      bar.max = state.episodes;
      bar.value = state.status === 'completed' ? state.episodes : state.episode - 1;
      status += ' · 第 ' + state.episode + ' / ' + state.episodes + ' 走';
      status += ' · ' + state.step + ' ステップ · ゲート ' + state.passed + ' / ' + state.targetGates;
    } else if (state.status === 'running' && state.step === 0) {
      bar.removeAttribute('value');
      status = '学習を準備中 · 最初の環境ステップを待っています';
    } else {
      bar.max = state.requested;
      bar.value = Math.min(state.step, state.requested);
      const percent = Math.floor(100 * bar.value / bar.max);
      status += ' · ' + percent + '% · ' + state.step.toLocaleString() + ' / ';
      status += state.requested.toLocaleString() + ' ステップ';
    }
    if (state.error) status += ' · ' + state.error;
  }
  if (el('status').textContent !== status) el('status').textContent = status;
}

el('mode').onchange = render;
el('simModel').onchange = render;
el('simSeconds').oninput = render;
el('course').onchange = () => {
  coursePicked = true;
  render();
};

async function refresh() {
  const version = requestVersion;
  if (!busy) {
    try {
      const response = await fetch('/api/status', {cache:'no-store'});
      if (!response.ok) throw Error();
      const snapshot = await response.json();
      if (!busy && version === requestVersion) {
        if (!state && snapshot.mode === 'sim') el('mode').value = 'sim';
        state = snapshot;
        connectionError = '';
        if (catalogReady && profileError && !loadingProfile && el('profile').value) selectProfile();
      }
    } catch (error) {
      if (!busy && version === requestVersion) {
        state = null;
        connectionError = '接続を再試行しています。' + error.message;
      }
    }
    render();
  }
  setTimeout(refresh, 1000);
  if (state && el('mode').value !== 'sim' && typeof updateReports === 'function') updateReports(state);
}

async function send(path, data) {
  busy = true;
  requestVersion += 1;
  starting = path === 'start';
  el('error').textContent = '';
  render();
  if (starting) el('progressPanel').scrollIntoView({block: 'center'});
  try {
    const response = await fetch('/api/' + path, {
      method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(data),
    });
    const result = await response.json();
    if (!response.ok) throw Error(result.error || 'リクエストに失敗しました');
    state = result;
  } catch (error) {
    el('error').textContent = error.message;
  } finally {
    starting = false;
    busy = false;
    render();
  }
}

el('stop').onclick = () => send('stop', {});
el('settings').onsubmit = event => {
  event.preventDefault();
  if (el('start').disabled) return;
  const config = {...profile, course: el('course').value};
  const mode = el('mode').value;
  const options = mode === 'sim' ? {model: el('simModel').value, seconds: el('simSeconds').valueAsNumber} : {};
  send('start', {mode, config, ...options});
};

loadCatalog();
refresh();
