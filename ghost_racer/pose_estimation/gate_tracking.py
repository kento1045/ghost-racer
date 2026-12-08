"""Associate visible image edges with mapped rails, including clipped gates."""
import cv2
import numpy as np

from ghost_racer.pose_estimation.pnp import ENU_NED, FLU_FRD, camera_in_world
from sim_env.circuit import frame_dimensions, gate_axes
from sim_env.vision import HEIGHT, K, OFFSET, WIDTH, corners, optical_axes, project


def match_gate_lines(mask, course, state, tilt):
    detected = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD).detect(mask)[0]
    if detected is None:
        return None
    segments = detected.reshape(-1, 2, 2).astype(float)
    lengths = np.linalg.norm(segments[:, 1] - segments[:, 0], axis=1)
    segments = segments[lengths >= 8]
    if not len(segments):
        return None
    vectors = segments[:, 1] - segments[:, 0]
    units = vectors / np.linalg.norm(vectors, axis=1)[:, None]
    perpendiculars = np.column_stack((-units[:, 1], units[:, 0]))
    probes = segments[:, :1] + np.array([.25, .5, .75])[None, :, None] * vectors[:, None]
    sides = []
    for sign in (-1, 1):
        pixels = (probes + sign * 1.5 * perpendiculars[:, None]).astype(np.float32)
        sides.append(cv2.remap(mask, pixels[:, :, 0], pixels[:, :, 1], cv2.INTER_LINEAR).mean(axis=1))
    contrast = sides[1] - sides[0]
    origin, axes = camera_in_world(state, tilt)
    candidates = []
    for gate_index, gate in enumerate(course["gates"]):
        normal, _ = gate_axes(gate)
        outer_size, thickness = frame_dimensions(gate)
        for outer in (False, True):
            opening = outer_size if outer else gate["opening"]
            rectangle = corners(dict(gate, opening=opening))
            for face in (-1, 1):
                vertices = rectangle + face * thickness / 2 * normal
                center, center_depth = project(vertices.mean(axis=0)[None], origin, axes)
                if center_depth[0] <= .025:
                    continue
                for edge in range(4):
                    points = vertices[[edge, (edge + 1) % 4]]
                    pixels, depth = project(points, origin, axes)
                    if depth.min() <= .025:
                        continue
                    vector = pixels[1] - pixels[0]
                    length = np.linalg.norm(vector)
                    if length < 8:
                        continue
                    direction = vector / length
                    perpendicular = np.array([-direction[1], direction[0]])
                    for index, segment in enumerate(segments):
                        if abs(contrast[index]) < 64:
                            continue
                        if (((segment[:, 0] <= 1).all() or (segment[:, 0] >= WIDTH - 2).all())
                                or ((segment[:, 1] <= 1).all() or (segment[:, 1] >= HEIGHT - 2).all())):
                            continue
                        unit = units[index]
                        if abs(unit @ direction) < np.cos(np.deg2rad(8)):
                            continue
                        # Inner and outer rail boundaries have opposite colour polarity.
                        blue_side = (center[0] - segment.mean(axis=0)) @ perpendiculars[index]
                        if np.sign(blue_side) * (1 if outer else -1) != np.sign(contrast[index]):
                            continue
                        error = np.abs((segment - pixels[0]) @ perpendicular).mean()
                        along = (segment - pixels[0]) @ direction
                        low, high = max(0., along.min()), min(length, along.max())
                        if error > 3 or high - low < 8:
                            continue
                        # Image overlap must be interpolated back along the 3-D edge in perspective.
                        fraction = np.array([low * .75 + high * .25, low * .25 + high * .75]) / length
                        t = fraction * depth[0] / ((1 - fraction) * depth[1] + fraction * depth[0])
                        samples = points[0] + t[:, None] * (points[1] - points[0])
                        line = np.array([-unit[1], unit[0], 0.])
                        line[2] = -line[:2] @ segment[0]
                        candidates.append((error, index, (gate_index, outer, edge), samples, line))
    used_segments, used_edges = set(), set()
    points, normals, deviations = [], [], []
    camera_to_body = FLU_FRD @ optical_axes(tilt)
    for _, index, edge, samples, line in sorted(candidates, key=lambda candidate: candidate[0]):
        if index in used_segments or edge in used_edges:
            continue
        used_segments.add(index)
        used_edges.add(edge)
        plane = K.T @ line
        scale = np.linalg.norm(plane)
        normal = camera_to_body @ (plane / scale)
        depth = ((samples - origin) @ axes)[:, 2]
        points.extend(samples @ ENU_NED.T)
        normals.extend([normal, normal])
        # One pixel of line uncertainty, expressed as distance to its bearing plane.
        deviations.extend(depth / scale)
        if len(used_segments) == 20:
            break
    if len(used_segments) < 3:
        return None
    return dict(points=np.array(points), normals=np.array(normals),
                offset=FLU_FRD @ OFFSET, deviations=np.array(deviations))
