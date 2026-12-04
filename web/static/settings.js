const el = id => document.getElementById(id);
const titles = {run:'実行条件', airframe:'機体', betaflight:'Betaflight', mock:'EKFモック', ppo:'PPO'};
let options;

function addField(container, group, key, value, spec) {
  const label = document.createElement('label');
  label.textContent = spec.label;
  const input = document.createElement(spec.choices ? 'select' : 'input');
  if (spec.choices) {
    for (const [id, text] of Object.entries(spec.choices)) input.add(new Option(text, id));
  } else if (typeof value === 'number') {
    input.type = 'number';
    input.required = true;
    input.step = spec.step ?? 'any';
    if (spec.min !== undefined) input.min = spec.min;
    if (spec.max !== undefined) input.max = spec.max;
  }
  input.id = group + '-' + key;
  input.value = spec.vector ? JSON.stringify(value) : value ?? '';
  label.append(input);
  container.append(label);
}

function draw(config) {
  el('groups').replaceChildren();
  for (const [group, title] of Object.entries(titles)) {
    const details = document.createElement('details');
    details.open = group === 'run';
    const summary = document.createElement('summary');
    summary.textContent = title;
    const grid = document.createElement('div');
    grid.className = 'configFields';
    if (group === 'run') {
      for (const [key, spec] of Object.entries(options.run)) {
        addField(grid, group, key, config[key], spec);
      }
    } else {
      for (const [key, spec] of Object.entries(options.schema[group])) {
        addField(grid, group, key, config.settings[group][key], spec);
      }
    }
    details.append(summary, grid);
    el('groups').append(details);
  }
}

async function read(name) {
  const response = await fetch('/api/configs' + (name ? '/' + encodeURIComponent(name) : ''), {cache:'no-store'});
  const data = await response.json();
  if (!response.ok) throw Error(data.detail || '設定を取得できませんでした');
  return data;
}

async function loadSelected() {
  const name = el('existing').value;
  el('save').disabled = true;
  el('message').textContent = '';
  try {
    const config = name ? await read(name) : options.defaults;
    if (name !== el('existing').value) return;
    draw(config);
    el('filename').value = name;
    el('save').disabled = false;
  } catch (error) {
    el('message').textContent = error.message;
  }
}

async function init() {
  try {
    options = await read('');
    options.run.course.choices = {};
    for (const path of options.courses) options.run.course.choices[path] = path;
    el('existing').add(new Option('新規作成', ''));
    for (const name of options.files) el('existing').add(new Option(name, name));
    const selected = new URLSearchParams(location.search).get('config');
    if (options.files.includes(selected)) el('existing').value = selected;
    await loadSelected();
  } catch (error) {
    el('message').textContent = error.message;
  }
}

function formConfig() {
  const config = {settings:{}};
  for (const key of Object.keys(options.run)) {
    const input = el('run-' + key);
    config[key] = input.type === 'number' ? input.valueAsNumber : input.value || null;
  }
  for (const [group, specs] of Object.entries(options.schema)) {
    config.settings[group] = {};
    for (const [key, spec] of Object.entries(specs)) {
      const input = el(group + '-' + key);
      let value = input.value;
      if (spec.vector) value = JSON.parse(value);
      if (input.type === 'number') value = input.valueAsNumber;
      config.settings[group][key] = value;
    }
  }
  return config;
}

async function save(event) {
  event.preventDefault();
  let name = el('filename').value.trim();
  if (!name.endsWith('.json')) name += '.json';
  el('save').disabled = true;
  try {
    const response = await fetch('/api/configs/' + encodeURIComponent(name), {
      method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(formConfig()),
    });
    const result = await response.json();
    if (!response.ok) throw Error(result.detail || result.error || '保存に失敗しました');
    location.assign('/?config=' + encodeURIComponent(result.name));
  } catch (error) {
    el('message').textContent = error.message;
    el('save').disabled = false;
  }
}
function revealInvalidField(event) {
  const group = event.target.closest('details');
  if (group) group.open = true;
}

el('editor').addEventListener('invalid', revealInvalidField, true);
el('existing').onchange = loadSelected;
el('editor').onsubmit = save;
init();
