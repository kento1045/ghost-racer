async function loadSelected() {
  const name = el('existing').value;
  el('save').disabled = true;
  el('message').textContent = '';
  try {
    const config = name ? await readProfile(name) : options.defaults;
    if (name !== el('existing').value) return;
    drawFields(config);
    el('filename').value = name;
    el('save').disabled = false;
  } catch (error) {
    el('message').textContent = error.message;
  }
}

async function init() {
  try {
    await loadOptions();
    el('existing').add(new Option('新規作成', ''));
    for (const name of options.files) el('existing').add(new Option(name, name));
    const selected = new URLSearchParams(location.search).get('config');
    if (options.files.includes(selected)) el('existing').value = selected;
    await loadSelected();
  } catch (error) {
    el('message').textContent = error.message;
  }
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
el('editor').addEventListener('invalid', revealInvalidField, true);
el('existing').onchange = loadSelected;
el('editor').onsubmit = save;
init();
