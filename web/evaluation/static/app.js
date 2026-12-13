const $ = (id) => document.getElementById(id);
const reasons = {
  finished: "完走",
  ground_collision: "地面衝突",
  gate_collision: "ゲート衝突",
  out_of_bounds: "範囲外",
  time_limit: "時間切れ",
  takeoff_failure: "離陸失敗",
};
const pct = (value) => (100 * value).toFixed(0) + "%";
let scene,
  angles,
  data,
  current,
  filtered,
  tab = "操縦指令",
  playing = false,
  last,
  clock;
const hidden = new Set();
const seek = $("seek"),
  plot = $("plot");
async function request(url, options) {
  const response = await fetch(url, options);
  if (!response.ok) throw Error((await response.json()).detail || response.statusText);
  return response.json();
}

async function load(evaluate = false) {
  stop();
  $("run").disabled = $("saved").disabled = true;
  $("status").textContent = evaluate ? "50試行を評価中…" : "評価結果を読み込み中…";
  try {
    let name = $("saved").value;
    if (evaluate) {
      name = await request("/evaluate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ model: $("model").value, course: $("course").value }),
      });
      $("saved").prepend(new Option(name, name));
      $("saved").value = name;
    }
    data = await request("/results/" + encodeURIComponent(name));
    $("status").textContent =
      data.checkpoint + "　 /　" + data.course + "　 ·　" + data.runs.length + " 試行";
    $("report").hidden = false;
    const s = data.summary;
    const metrics = {
      離陸率: pct(s.takeoff_rate),
      第1ゲート通過率: pct(s.first_gate_rate),
      平均ゲート通過数: s.mean_gates.toFixed(2),
      完走率: pct(s.finish_rate),
      平均完走時間: s.mean_finish_seconds == null ? "—" : s.mean_finish_seconds.toFixed(2) + " s",
      平均報酬: s.mean_reward.toFixed(2),
      "衝突・範囲外率": pct(s.crash_rate),
    };
    $("metrics").innerHTML = Object.entries(metrics)
      .map(([k, v]) => `<div>${k}<b>${v}</b></div>`)
      .join("");
    $("filter").replaceChildren(new Option("全試行 (" + s.episodes + ")", ""));
    for (const [k, v] of Object.entries(s.reasons))
      $("filter").add(new Option(reasons[k] + " (" + v + ")", k));
    hidden.clear();
    scene.load(data);
    $("camera").selectedIndex = 0;
    filter();
  } catch (e) {
    $("status").textContent = e.message;
    $("report").hidden = true;
  } finally {
    $("run").disabled = false;
    $("saved").disabled = false;
  }
}

function filter() {
  filtered = data.runs.filter((r) => !$("filter").value || r.reason === $("filter").value);
  $("rows").replaceChildren();
  for (const r of filtered) {
    const row = $("rows").insertRow();
    const check = document.createElement("input");
    check.type = "checkbox";
    check.checked = !hidden.has(r);
    check.ariaLabel = "Seed " + r.seed;
    check.onchange = () => {
      check.checked ? hidden.delete(r) : hidden.add(r);
      show();
    };
    row.insertCell().append(check);
    for (const v of [r.seed, r.gates_passed, r.elapsed_s.toFixed(2), reasons[r.reason]])
      row.insertCell().textContent = v;
    row.onclick = (e) => {
      if (e.target !== check) select(r);
    };
    row.tabIndex = 0;
    row.onkeydown = (e) => {
      if (e.key === "Enter") select(r);
    };
  }
  $("list").scrollTop = 0;
  select(filtered[0]);
}
function show() {
  const runs = $("all").checked ? filtered : [current];
  scene.show(new Set(runs.filter((r) => !hidden.has(r))), current);
}
function select(r) {
  stop();
  current = r;
  Array.from($("rows").rows).forEach((row, i) => row.classList.toggle("active", filtered[i] === r));
  seek.max = r.frames.length - 1;
  seek.value = 0;
  show();
  graph();
  frame(0);
}
function frame(i) {
  seek.value = i;
  const f = current.frames[+seek.value];
  scene.frame(f);
  $("time").textContent = f.t.toFixed(2) + " / " + current.elapsed_s.toFixed(2) + " s";
  $("hud").textContent = `Seed ${current.seed}　Gate ${f.target}　高度 ${f.p[2].toFixed(2)} m`;
  if (!statistics.includes(tab)) Plotly.relayout(plot, { "shapes[0].x0": f.t, "shapes[0].x1": f.t });
}
function stop() {
  playing = false;
  $("play").textContent = "▶";
}
function tick(now) {
  if (!playing) return;
  clock += ((now - last) * parseFloat($("speed").value)) / 1000;
  last = now;
  const i = Math.min(+seek.max, Math.floor(clock / current.frames[1].t));
  if (i !== +seek.value) frame(i);
  if (i === +seek.max) stop();
  else requestAnimationFrame(tick);
}
$("play").onclick = () => {
  if (playing) return stop();
  if (seek.value === seek.max) frame(0);
  playing = true;
  $("play").textContent = "Ⅱ";
  last = performance.now();
  clock = current.frames[+seek.value].t;
  requestAnimationFrame(tick);
};
seek.oninput = () => {
  stop();
  frame(+seek.value);
};
$("back").onclick = () => {
  stop();
  frame(+seek.value - 1);
};
$("next").onclick = () => {
  stop();
  frame(+seek.value + 1);
};
$("filter").onchange = filter;
$("all").onchange = show;
$("camera").onchange = () => {
  scene.view($("camera").selectedIndex);
  frame(+seek.value);
};

const statistics = ["ゲート別分析", "初期条件", "条件別成功率"];
const axis = ["X", "Y", "Z"];
const channels = {
  操縦指令: ["モデル出力", ["Roll", "Pitch", "Yaw", "Throttle"], (f) => f.action],
  姿勢: ["角度 (°)", ["Roll", "Pitch", "Yaw"], (f) => angles(f.q)],
  位置: ["位置 (m)", axis, (f) => f.p],
  速度: ["速度 (m/s)", [...axis, "合成速度"], (f) => [...f.v, Math.hypot(...f.v)]],
  加速度: ["m/s²", ["機体 Z"], (f) => [f.az]],
  ジャーク: ["m/s³", ["機体 Z"], (f, prev) => [prev ? (f.az - prev.az) / (f.t - prev.t) : null]],
  ゲート: ["番号 / 距離 (m)", ["ターゲット", "中心までの距離"], (f) => [f.target, f.distance]],
  報酬: ["報酬", ["ステップ", "累積"], (f, prev, total) => [f.reward, total]],
};
function graph() {
  for (const b of $("tabs").children) b.classList.toggle("active", tab === b.textContent);
  const traces = [];
  const layout = {
    margin: { t: 42, b: 50, l: 65, r: 60 },
    hovermode: "x unified",
    colorway: ["#1463cf", "#f08030", "#00a184", "#944ad4"],
    legend: { orientation: "h", y: 1.2 },
    xaxis: { gridcolor: "#edf2f7" },
    yaxis: { gridcolor: "#edf2f7" },
    font: { color: "#32445b" },
  };
  const title = (text) => ({ text });
  if (tab === "ゲート別分析") {
    const x = Array.from(
      { length: data.target_gates },
      (_, i) =>
        `${Math.floor(i / data.layout.gates.length) + 1}周 G${(i % data.layout.gates.length) + 1}`,
    );
    layout.barmode = "stack";
    layout.yaxis.title = title("未通過で終了 (件)");
    layout.yaxis2 = {
      overlaying: "y",
      side: "right",
      range: [0, 105],
      ticksuffix: "%",
      showgrid: false,
    };
    for (const reason of Object.keys(data.summary.reasons)) {
      if (reason !== "finished")
        traces.push({
          type: "bar",
          name: reasons[reason],
          x,
          y: x.map((_, i) => filtered.filter((r) => r.reason === reason && r.gates_passed === i).length),
        });
    }
    traces.push({
      name: "通過率",
      x,
      yaxis: "y2",
      y: x.map((_, i) => (100 * filtered.filter((r) => r.gates_passed > i).length) / filtered.length),
    });
  } else if (tab === "条件別成功率") {
    layout.barmode = "group";
    layout.yaxis.title = title("成功率 (%)");
    layout.yaxis.range = [0, 105];
    const groups = [];
    for (const [name, read] of [
      ["X (m)", (r) => r.start.position[0]],
      ["Y (m)", (r) => r.start.position[1]],
      ["Yaw (°)", (r) => angles(r.start.quaternion)[2]],
    ]) {
      const values = data.runs.map(read);
      const low = Math.min(...values),
        high = Math.max(...values);
      const count = high === low ? 1 : 3;
      const width = (high - low) / count;
      for (let i = 0; i < count; i++) {
        const a = low + i * width,
          b = low + (i + 1) * width;
        const runs = filtered.filter((r) => read(r) >= a && (i === count - 1 || read(r) < b));
        groups.push({
          runs,
          label: name + "<br>" + a.toFixed(2) + " ～ " + b.toFixed(2) + "<br>n=" + runs.length,
        });
      }
    }
    for (const [name, test] of [
      ["第1ゲート通過", (r) => r.gates_passed > 0],
      ["完走", (r) => r.reason === "finished"],
    ]) {
      traces.push({
        type: "bar",
        name,
        x: groups.map((g) => g.label),
        y: groups.map(({ runs }) =>
          runs.length ? (100 * runs.filter(test).length) / runs.length : null,
        ),
      });
    }
    layout.margin.b = 95;
  } else if (tab === "初期条件") {
    layout.hovermode = "closest";
    layout.xaxis.title = title("初期 X (m)");
    layout.yaxis.title = title("初期 Y (m)");
    for (const [name, test] of [
      ["完走", (r) => r.reason === "finished"],
      ["第1ゲート通過・未完走", (r) => r.gates_passed && r.reason !== "finished"],
      ["未通過", (r) => !r.gates_passed],
    ]) {
      const runs = filtered.filter(test);
      traces.push({
        name,
        mode: "markers",
        x: runs.map((r) => r.start.position[0]),
        y: runs.map((r) => r.start.position[1]),
        marker: {
          symbol: "arrow-up",
          size: 15,
          angle: runs.map((r) => 90 - angles(r.start.quaternion)[2]),
        },
        text: runs.map(
          (r) =>
            `Seed ${r.seed}　Yaw ${angles(r.start.quaternion)[2].toFixed(1)}°　${r.gates_passed} 通過`,
        ),
      });
    }
  } else {
    const [unit, names, values] = channels[tab];
    const frames = current.frames;
    let sum = 0;
    const y = frames.map((f, i) => values(f, frames[i - 1], (sum += f.reward)));
    names.forEach((name, i) =>
      traces.push({ name, x: frames.map((f) => f.t), y: y.map((row) => row[i]), mode: "lines" }),
    );
    layout.xaxis.title = title("時間 (s)　緑の破線はゲート通過");
    layout.yaxis.title = title(unit);
    const line = (t, color, dash) => ({
      type: "line",
      xref: "x",
      yref: "paper",
      x0: t,
      x1: t,
      y0: 0,
      y1: 1,
      line: { color, dash, width: 2 },
    });
    layout.shapes = [
      line(frames[+seek.value].t, "#24364f", "solid"),
      ...frames.filter((f) => f.passed).map((f) => line(f.t, "#00ad78", "dot")),
    ];
  }
  Plotly.react(plot, traces, layout, { responsive: true, displaylogo: false });
}

async function init() {
  const lib = await import("./scene.js");
  angles = lib.angles;
  scene = lib.viewer($("view"));
  for (const name of [...Object.keys(channels), ...statistics]) {
    const b = document.createElement("button");
    b.textContent = name;
    b.onclick = () => {
      tab = name;
      graph();
    };
    $("tabs").append(b);
  }
  const catalog = await request("/catalog");
  for (const [id, items] of Object.entries({
    model: catalog.models,
    course: catalog.courses,
    saved: catalog.results,
  })) {
    for (const item of items) $(id).add(new Option(item, item));
  }
  $("model").onchange = () => {
    const path = $("model").value.replace(/[^/]+$/, "course.json");
    if (catalog.courses.includes(path)) $("course").value = path;
  };
  $("model").onchange();
  $("run").onclick = () => load(true);
  $("saved").onchange = () => load();
  $("run").disabled = false;
  if (catalog.results.length) await load();
  else
    $("status").textContent =
      "モデルとコースを選択して評価を実行してください。固定の50条件で地上からスタートします。";
}
init().catch((e) => ($("status").textContent = "初期化エラー　" + e.message));
