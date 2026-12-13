import * as T from "three";
import { OrbitControls } from "/modules/orbit.js";

const vec = (a) => new T.Vector3(...a);
const quat = ([w, x, y, z]) => new T.Quaternion(x, y, z, w);
const deg = Math.PI / 180;
export function angles(q) {
  const e = new T.Euler().setFromQuaternion(quat(q), "ZYX");
  return [e.x / deg, -e.y / deg, e.z / deg];
}

export function viewer(host) {
  const renderer = new T.WebGLRenderer({ antialias: true });
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  host.append(renderer.domElement);
  const world = new T.Scene();
  world.background = new T.Color(0x101d30);
  const camera = new T.PerspectiveCamera(62, 1, 0.005, 1000);
  camera.up.set(0, 0, 1);
  const controls = new OrbitControls(camera, renderer.domElement);
  const draw = () => renderer.render(world, camera);
  controls.addEventListener("change", draw);
  new ResizeObserver(() => {
    renderer.setSize(host.clientWidth, host.clientHeight);
    camera.aspect = host.clientWidth / host.clientHeight;
    camera.updateProjectionMatrix();
    draw();
  }).observe(host);
  const light = new T.DirectionalLight(0xffffff, 2);
  light.position.set(-3, -5, 10);
  world.add(light, new T.AmbientLight(0xffffff, 1.7));
  function box(parent, size, position, color) {
    const mesh = new T.Mesh(new T.BoxGeometry(...size), new T.MeshStandardMaterial({ color }));
    mesh.position.set(...position);
    parent.add(mesh);
    return mesh;
  }
  const drone = new T.Group(),
    course = new T.Group();
  world.add(course, drone);
  box(drone, [0.09, 0.05, 0.03], [0, 0, 0], 0xffbc2c);
  for (const x of [-0.04, 0.04])
    for (const y of [-0.04, 0.04]) {
      const rotor = new T.Mesh(
        new T.CylinderGeometry(0.034, 0.034, 0.008, 24),
        new T.MeshStandardMaterial({ color: x > 0 ? 0xffaf22 : 0xe5efff }),
      );
      rotor.rotation.x = Math.PI / 2;
      rotor.position.set(x, y, 0.01);
      drone.add(rotor);
    }
  drone.add(new T.ArrowHelper(vec([1, 0, 0]), vec([0, 0, 0]), 0.19, 0xffce43, 0.05, 0.045));
  let paths, center, size, mode, focus;
  function load({ layout, runs }) {
    const gateRgb = layout.gate_rgb ?? [21, 122, 198];
    const gateColor = new T.Color(`rgb(${gateRgb.join(",")})`);
    course.traverse((obj) => {
      obj.geometry?.dispose();
      obj.material?.dispose();
    });
    course.clear();
    const bounds = new T.Box3(vec(layout.arena.min), vec(layout.arena.max));
    center = bounds.getCenter(new T.Vector3());
    size = bounds.getSize(new T.Vector3()).length();
    const grid = new T.GridHelper(Math.ceil(size * 2), Math.ceil(size * 4), 0x58728c, 0x263d55);
    grid.rotation.x = Math.PI / 2;
    course.add(grid, new T.Box3Helper(bounds, 0x40526b));
    const {
      opening: [w, h],
      outer: [W, H],
      depth: d,
    } = layout.gate_size;
    layout.gates.forEach((g) => {
      const gate = new T.Group();
      gate.position.set(...g.center);
      gate.rotation.set(g.roll_deg * deg, -g.pitch_deg * deg, g.yaw_deg * deg, "ZYX");
      for (const s of [-1, 1]) {
        box(gate, [d, (W - w) / 2, H], [0, (s * (W + w)) / 4, 0], gateColor);
        box(gate, [d, w, (H - h) / 2], [0, 0, (s * (H + h)) / 4], gateColor);
      }
      course.add(gate);
    });
    focus = new T.Box3();
    layout.gates.forEach((g) => focus.expandByPoint(vec(g.center)));
    paths = runs.map((r) => {
      const group = new T.Group();
      const points = r.frames.map((f) => vec(f.p));
      points.forEach((p) => focus.expandByPoint(p));
      const line = new T.Line(
        new T.BufferGeometry().setFromPoints(points),
        new T.LineBasicMaterial({ transparent: true }),
      );
      const heading = vec([1, 0, 0]).applyQuaternion(quat(r.start.quaternion));
      const arrow = new T.ArrowHelper(heading, points[0], 0.15, 0xabcaff, 0.06, 0.04);
      group.add(line, arrow);
      if (r.reason.endsWith("_collision")) {
        const dot = new T.Mesh(
          new T.SphereGeometry(0.026),
          new T.MeshBasicMaterial({ color: 0xff6377 }),
        );
        dot.position.copy(points.at(-1));
        group.add(dot);
      }
      course.add(group);
      return { r, group, line, arrow };
    });
    center = focus.getCenter(new T.Vector3());
    view(0);
  }
  function show(visible, current) {
    for (const { r, group, line, arrow } of paths) {
      group.visible = visible.has(r);
      const selected = r === current;
      line.material.color.set(selected ? 0xffcf38 : r.reason === "finished" ? 0x33de96 : 0xff6576);
      line.material.depthWrite = false;
      line.material.opacity = selected ? 1 : 0.38;
      line.renderOrder = selected ? 2 : 1;
      arrow.setColor(line.material.color);
    }
    draw();
  }
  function view(index) {
    mode = index;
    controls.enabled = mode < 3;
    drone.visible = mode !== 4;
    camera.up.set(0, 0, 1);
    // Frame the gates and actual trajectories, leaving room for the rails.
    const extent = focus.getSize(new T.Vector3());
    const aspect = host.clientWidth / host.clientHeight;
    const distance = Math.max((extent.x + 2) / aspect, extent.y + 2, extent.z + 2);
    controls.target.copy(center);
    camera.position.copy(center).addScaledVector(
      vec(
        [
          [-0.45, -0.8, 0.48],
          [0, -0.0001, 1],
          [0, -1, 0],
        ][mode] || [0, -1, 0],
      ),
      distance,
    );
    controls.update();
    draw();
  }
  function frame(f) {
    drone.position.set(...f.p);
    drone.quaternion.copy(quat(f.q));
    if (mode === 4) {
      camera.up.set(0, 0, 1).applyQuaternion(drone.quaternion);
      camera.position.copy(drone.position);
      camera.lookAt(vec([1, 0, 0]).applyQuaternion(drone.quaternion).add(drone.position));
    } else if (mode === 3) {
      camera.position.copy(drone.position).add(vec([-0.8, -0.55, 0.38]));
      camera.lookAt(drone.position);
    }
    draw();
  }
  return { load, show, view, frame };
}
