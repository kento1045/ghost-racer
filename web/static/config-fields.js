const el = id => document.getElementById(id);
const titles = {delays_ms:'シミュレーション共通遅延', common:'共通', training:'学習', evaluation:'評価', airframe:'機体', betaflight:'Betaflight', mock:'EKFモック', reward:'報酬', ppo:'PPO'};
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
    if (key === 'thrust_coefficient_nn' && Number.isInteger(value)) input.step = '1';
    if (spec.min !== undefined) input.min = spec.min;
    if (spec.max !== undefined) input.max = spec.max;
  }
  input.id = group + '-' + key;
  input.value = spec.vector ? JSON.stringify(value) : value ?? '';
  label.append(input);
  container.append(label);
}

function drawFields(config) {
  el('groups').replaceChildren();
  for (const [group, title] of Object.entries(titles)) {
    const details = document.createElement('details');
    details.open = group in options.run;
    const summary = document.createElement('summary');
    summary.textContent = title;
    const grid = document.createElement('div');
    grid.className = 'configFields';
    if (group in options.run) {
      const values = group === 'common' ? config : config[group];
      for (const [key, spec] of Object.entries(options.run[group])) {
        addField(grid, group, key, values[key], spec);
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

async function readProfile(name) {
  const response = await fetch('/api/configs' + (name ? '/' + encodeURIComponent(name) : ''), {cache:'no-store'});
  const data = await response.json();
  if (!response.ok) throw Error(data.detail || '設定を取得できませんでした');
  return data;
}

function formConfig() {
  const config = {settings:{}};
  for (const [group, specs] of Object.entries(options.run)) {
    const values = group === 'common' ? config : (config[group] = {});
    for (const key of Object.keys(specs)) {
      const input = el(group + '-' + key);
      values[key] = input.type === 'number' ? input.valueAsNumber : input.value || null;
    }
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

function revealInvalidField(event) {
  const group = event.target.closest('details');
  if (group) group.open = true;
}

async function loadOptions() {
  options = await readProfile('');
  options.run.common.course.choices = {};
  for (const path of options.courses) options.run.common.course.choices[path] = path;
}
