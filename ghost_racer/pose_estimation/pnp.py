"""Resolve gate and corner correspondence with the estimated camera pose."""
import cv2
import numpy as np

from ghost_racer.pose_estimation.ekf import _rot
from sim_env.vision import HEIGHT, K, OFFSET, WIDTH, corners, opening_unoccluded, optical_axes, project

ENU_NED = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])
FLU_FRD = np.diag([1.0, -1.0, -1.0])


def camera_in_world(state, tilt):
    body = ENU_NED @ _rot(state.orientation) @ FLU_FRD
    return ENU_NED @ state.position + body @ OFFSET, body @ optical_axes(tilt)


def match_pose(detections, course, state, tilt):
    origin, axes = camera_in_world(state, tilt)
    matches = [[] for _ in detections]
    for gate in course["gates"]:
        points = corners(gate)
        expected, depth = project(points, origin, axes)
        if (depth.min() <= 0.025 or not ((expected > 0) & (expected < [WIDTH - 1, HEIGHT - 1])).all()
                or not opening_unoccluded(points, origin, course)):
            continue
        for index, detection in enumerate(detections):
            if not detection.visible.all() or detection.confidence.min() < 0.18:
                continue
            options = (
                np.roll(order, i, axis=0)
                for order in (detection.corners, detection.corners[::-1])
                for i in range(4)
            )
            error, pixels = min(
                ((np.linalg.norm(p - expected, axis=1).mean(), p) for p in options), key=lambda item: item[0]
            )
            # A distant tiny opening cannot reliably constrain depth.
            span = np.ptp(pixels, axis=0).min()
            if span >= 12 and error < max(8, 0.30 * span):
                matches[index].append((error / span, points, pixels))
    candidates = []
    for alternatives in matches:
        alternatives.sort(key=lambda item: item[0])
        if alternatives and (len(alternatives) == 1 or alternatives[0][0] + 0.025 < alternatives[1][0]):
            candidates.append(alternatives[0])
    candidates.sort(key=lambda item: item[0])
    if not candidates:
        return None
    _, points, pixels = candidates[0]
    normal = np.cross(points[1] - points[0], points[3] - points[0])
    normal /= np.linalg.norm(normal)
    viewing_ray = points.mean(axis=0) - origin
    viewing_ray /= np.linalg.norm(viewing_ray)
    if np.ptp(pixels, axis=0).min() < 55 or abs(normal @ viewing_ray) > 0.9:
        # For small or nearly front-facing planar gates the two tilt solutions are poorly conditioned.
        # Use IMU attitude and solve translation from the four bearing lines.
        uv = (pixels - K[:2, 2]) / K[0, 0]
        rays = np.column_stack((uv, np.ones(4))) @ axes.T
        rays /= np.linalg.norm(rays, axis=1)[:, None]
        planes = np.eye(3) - rays[:, :, None] * rays[:, None, :]
        camera_position = np.linalg.solve(planes.sum(axis=0), np.einsum("nij,nj->i", planes, points))
        fitted, depth = project(points, camera_position, axes)
        if depth.min() <= 0 or np.linalg.norm(fitted - pixels, axis=1).mean() > 3:
            return None
        if np.linalg.norm(camera_position - origin) > 1:
            return None
        return state.position + ENU_NED @ (camera_position - origin), None
    # Centre in a local plane for IPPE. Map the solution back into ENU.
    right = points[1] - points[0]
    down = points[3] - points[0]
    x, y = right / np.linalg.norm(right), down / np.linalg.norm(down)
    basis = np.column_stack((x, y, np.cross(x, y)))
    center = points.mean(axis=0)
    local = (points - center) @ basis
    _, rotations, translations, _ = cv2.solvePnPGeneric(local, pixels, K, None, flags=cv2.SOLVEPNP_IPPE)
    best = None
    for r, t in zip(rotations, translations):
        rotation = cv2.Rodrigues(r)[0]
        if ((local @ rotation.T + t.ravel())[:, 2] <= 0).any():
            continue
        camera_axes = basis @ rotation.T
        camera_position = center - camera_axes @ t.ravel()
        reproj, _ = project(points, camera_position, camera_axes)
        pixel_error = np.linalg.norm(reproj - pixels, axis=1).mean()
        if pixel_error > 4:
            continue
        body = camera_axes @ optical_axes(tilt).T
        position = ENU_NED @ (camera_position - body @ OFFSET)
        distance = np.linalg.norm(position - state.position)
        rotation_error = np.linalg.norm(camera_axes - axes)
        if distance > 1.5 or rotation_error > 1:
            continue
        score = distance + rotation_error + pixel_error / 10
        if best is None or score < best[0]:
            rotvec = cv2.Rodrigues(ENU_NED @ body @ FLU_FRD)[0].ravel()
            angle = np.linalg.norm(rotvec)
            q = np.r_[np.cos(angle / 2), rotvec * (0.5 * np.sinc(angle / (2 * np.pi)))]
            best = score, position, q
    return None if best is None else best[1:]
