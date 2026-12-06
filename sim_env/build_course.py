"""Build one headless Gazebo world from the same geometry as the scorer."""
from math import radians
from pathlib import Path
import xml.etree.ElementTree as ET

from sim_env.circuit import RAIL, bounds

from sim_env.vision import GATE_RGB, HEIGHT, HFOV, OFFSET, WIDTH

ROOT = Path(__file__).resolve().parent
GATE_COLOR = " ".join(str(channel / 255) for channel in GATE_RGB) + " 1"


def numbers(values):
    return " ".join(f"{v:.6g}" for v in values)


def box(link, name, size, position, color):
    for kind in ("collision", "visual"):
        element = ET.SubElement(link, kind, name=name + "_" + kind)
        ET.SubElement(element, "pose").text = numbers((*position, 0, 0, 0))
        shape = ET.SubElement(ET.SubElement(element, "geometry"), "box")
        ET.SubElement(shape, "size").text = numbers(size)
        if kind == "visual":
            material = ET.SubElement(element, "material")
            ET.SubElement(material, "ambient").text = color
            ET.SubElement(material, "diffuse").text = color
            if color == GATE_COLOR:
                ET.SubElement(material, "emissive").text = "0.008 0.048 0.078 1"


def static_link(world, name, pose):
    model = ET.SubElement(world, "model", name=name)
    ET.SubElement(model, "static").text = "true"
    ET.SubElement(model, "pose").text = numbers(pose)
    return ET.SubElement(model, "link", name="frame")


def build_world(course, rng, randomize, airframe=None, camera=False):
    sdf = ET.fromstring(
        """<sdf version="1.9"><world name="race">
      <physics name="flight" type="ignored">
        <max_step_size>0.002</max_step_size><real_time_factor>1</real_time_factor>
      </physics>
      <gravity>0 0 -9.80665</gravity>
      <spherical_coordinates>
        <surface_model>EARTH_WGS84</surface_model><world_frame_orientation>ENU</world_frame_orientation>
        <latitude_deg>35</latitude_deg><longitude_deg>139</longitude_deg>
        <elevation>0</elevation><heading_deg>0</heading_deg>
      </spherical_coordinates>
      <plugin filename="gz-sim-physics-system" name="gz::sim::systems::Physics"/>
      <plugin filename="gz-sim-imu-system" name="gz::sim::systems::Imu"/>
      <plugin filename="gz-sim-user-commands-system" name="gz::sim::systems::UserCommands"/>
      <scene><ambient>0.55 0.55 0.55 1</ambient><background>0.65 0.72 0.80 1</background>
        <shadows>false</shadows></scene>
      <light name="ceiling_light" type="directional">
        <pose>0 0 6 0 0 0</pose><diffuse>0.8 0.8 0.8 1</diffuse>
        <specular>0.1 0.1 0.1 1</specular><direction>0.35 -0.2 -1</direction>
      </light></world></sdf>"""
    )
    world = sdf.find("world")
    (xmin, ymin, floor), (xmax, ymax, ceiling) = bounds(course)
    cx, cy = (xmin + xmax) / 2, (ymin + ymax) / 2
    length, width = xmax - xmin, ymax - ymin
    room = static_link(world, "room", (0, 0, 0, 0, 0, 0))
    box(room, "floor", (length + 0.2, width + 0.2, 0.1), (cx, cy, floor - 0.05), "0.23 0.28 0.32 1")
    for name, y in (("left", ymax + 0.05), ("right", ymin - 0.05)):
        box(
            room,
            name,
            (length, 0.1, ceiling - floor),
            (cx, y, (ceiling + floor) / 2),
            "0.025 0.03 0.035 1",
        )
    for name, x in (("far", xmax + 0.05), ("near", xmin - 0.05)):
        box(
            room,
            name,
            (0.1, width + 0.2, ceiling - floor),
            (x, cy, (ceiling + floor) / 2),
            "0.025 0.03 0.035 1",
        )
    box(room, "ceiling", (length, width, 0.1), (cx, cy, ceiling + 0.05), "0.5 0.5 0.5 1")
    for index, gate in enumerate(course["gates"]):
        w, h = gate["opening"]
        link = static_link(
            world, f"gate_{index}", (*gate["center"], 0, 0, radians(gate["yaw_deg"]))
        )
        for sign in (-1, 1):
            box(
                link,
                f"post_{sign}",
                (RAIL, RAIL, h + 2 * RAIL),
                (0, sign * (w + RAIL) / 2, 0),
                GATE_COLOR,
            )
            box(link, f"bar_{sign}", (RAIL, w, RAIL), (0, 0, sign * (h + RAIL) / 2), GATE_COLOR)

    model = ET.parse(ROOT / "models/whoop/model.sdf").getroot().find("model")
    tilt = radians((airframe or {}).get("camera_tilt_deg", 0.0))
    model.find("link[@name='body']/visual[@name='camera_housing']/pose").text = numbers(
        (0.011, 0, 0.010, 0, -tilt, 0))
    if camera:
        rendering = ET.SubElement(world, "plugin", filename="gz-sim-sensors-system",
                                  name="gz::sim::systems::Sensors")
        ET.SubElement(rendering, "render_engine").text = "ogre2"
        sensor = ET.SubElement(model.find("link[@name='body']"), "sensor", name="fpv", type="camera")
        ET.SubElement(sensor, "pose").text = numbers((*OFFSET, 0, -tilt, 0))
        ET.SubElement(sensor, "topic").text = "/whoop/image"
        ET.SubElement(sensor, "update_rate").text = "60"
        ET.SubElement(sensor, "always_on").text = "true"
        lens = ET.SubElement(sensor, "camera")
        ET.SubElement(lens, "horizontal_fov").text = str(HFOV)
        ET.SubElement(lens, "visibility_mask").text = "1"
        image = ET.SubElement(lens, "image")
        ET.SubElement(image, "width").text = str(WIDTH)
        ET.SubElement(image, "height").text = str(HEIGHT)
        ET.SubElement(image, "format").text = "R8G8B8"
        clip = ET.SubElement(lens, "clip")
        ET.SubElement(clip, "near").text = "0.025"
        ET.SubElement(clip, "far").text = "100"
    if airframe:
        body = model.find("link[@name='body']/inertial")
        rotor_mass = sum(float(link.findtext("inertial/mass")) for link in model.findall("link")
                         if link.get("name") != "body")
        body.find("mass").text = str(airframe["mass_g"] / 1000 - rotor_mass)
        for axis in ("ixx", "iyy", "izz"):
            body.find("inertia/" + axis).text = str(airframe[axis])
        rotors = model.find("plugin[@name='WhoopRotors']")
        for key in ("thrust_coefficient", "torque_arm", "drag_coefficient"):
            rotors.find(key).text = str(airframe[key])
    # The FC calibrates level on the floor before the sampled launch is applied.
    ET.SubElement(model, "pose").text = numbers((cx, cy, 0.02, 0, 0, 0))
    if randomize:
        body = model.find("link/inertial")
        mass_scale = rng.uniform(0.92, 1.08)
        body.find("mass").text = str(float(body.findtext("mass")) * mass_scale)
        ET.SubElement(body, "pose").text = numbers((*rng.uniform(-0.001, 0.001, 3), 0, 0, 0))
        for axis in body.find("inertia"):
            axis.text = str(float(axis.text) * mass_scale * rng.uniform(0.95, 1.05))
        drag = model.find("plugin/drag_coefficient")
        drag.text = str(float(drag.text) * rng.uniform(0.8, 1.2))
        thrust = model.find("plugin/thrust_coefficient")
        thrust.text = str(float(thrust.text) * rng.uniform(0.9, 1.1))
        for gain in model.findall("plugin/rotor/vel_p_gain"):
            gain.text = str(float(gain.text) * rng.uniform(0.9, 1.1))
    world.append(model)
    return ET.tostring(sdf, encoding="unicode")
