const el = id => document.getElementById(id);
const names = {train: '学習', evaluate: '評価'};
const states = {running: '実行中', stopping: '停止中', stopped: '停止済み', completed: '完了', failed: '失敗'};
let mode = 'train', state = null, busy = false;
let profile = null;
const initialName = new URLSearchParams(location.search).get('config');

async function selectProfile() {
  const name = el('profile').value;
  profile = null;
  el('editProfile').href = '/settings?config=' + encodeURIComponent(name);
  el('profileSummary').textContent = '';
  render();
  if (!name) return;
  try {
    const response = await fetch('/api/configs/' + encodeURIComponent(name), {cache:'no-store'});
    if (!response.ok) throw Error('設定を読み込めませんでした');
    const config = await response.json();
    if (name !== el('profile').value) return;
    profile = config;
    el('profileSummary').textContent = config.course + ' · 学習 ' + config.steps + ' ステップ · 評価 ' + config.episodes + ' 走';
    refreshCourse();
  } catch (error) {
    el('error').textContent = error.message;
  }
  render();
}
el('profile').onchange = selectProfile;

function render() {
  const evaluating = mode === 'evaluate';
  for (const id of Object.keys(names)) el(id).setAttribute('aria-pressed', String(id === mode));
  el('modelField').hidden = !evaluating;
  el('missingActor').hidden = !evaluating || !state || state.actor;
  if (state && el('profile').dataset.key !== JSON.stringify(state.configs)) {
    const selected = el('profile').value || initialName || 'hairpin.json';
    el('profile').replaceChildren(...state.configs.map(name => new Option(name, name)));
    if (state.configs.includes(selected)) el('profile').value = selected;
    el('profile').dataset.key = JSON.stringify(state.configs);
    selectProfile();
  }
  if (state && el('model').dataset.key !== JSON.stringify(state.models)) {
    const selected = el('model').value;
    el('model').replaceChildren(...Object.entries(state.models).map(([path, digest]) =>
      new Option(modelName(path)+' · '+digest.slice(0,8), path)));
    if (Object.hasOwn(state.models, selected)) el('model').value = selected;
    el('model').dataset.key = JSON.stringify(state.models);
  }
  const running = state && ['running', 'stopping'].includes(state.status);
  el('start').textContent = names[mode] + 'を開始';
  el('start').disabled = !state || !profile || busy || running || (evaluating && !state.actor);
  el('stop').disabled = busy || state?.status !== 'running';
  let status = state ? '待機中' : 'サーバーに接続できません';
  if (state?.mode) {
    const phase = state.episode ? '評価' : names[state.mode];
    const progress = state.episode
      ? '第 '+state.episode+' / '+state.episodes+' 走 · '+state.step+' ステップ · '+state.passed+'/'+state.targetGates+' 基'
      : state.step+' / '+state.requested+' ステップ';
    status = phase+' · '+states[state.status]+' · '+progress;
    if (state.error) status += ' · '+state.error;
  }
  el('status').textContent = status;
  if (state && profile) updateReports(mode, state, profile);
}

for (const id of Object.keys(names)) el(id).onclick = () => {
  mode = id;
  render();
};

function refreshCourse() {
  if (el('preview').open && profile && state) {
    const course = profile.course.split('/').pop().replace(/\.json$/, '');
    drawCourse(state.layouts[course]);
  }
}
el('preview').ontoggle = refreshCourse;

async function refresh() {
  if (!busy) {
    try {
      const response = await fetch('/api/status', {cache:'no-store'});
      if (!response.ok) throw Error();
      const snapshot = await response.json();
      if (!busy) state = snapshot;
    } catch { if (!busy) state = null; }
    render();
  }
  setTimeout(refresh, 1000);
}

async function send(path, data) {
  busy = true;
  el('error').textContent = '';
  render();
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
    busy = false;
    render();
  }
}

el('stop').onclick = () => send('stop', {});
el('settings').onsubmit = event => {
  event.preventDefault();
  if (el('start').disabled) return;
  send('start', {mode, config: el('profile').value, model: el('model').value});
};

if (location.hash === '#evaluate') el('evaluate').click();
refresh();
