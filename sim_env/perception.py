"""The camera and IMU observation pipeline shared by the pilot and PPO."""
from collections import deque

from ghost_racer.pose_estimation.ekf import EKFConfig, EKFEstimator
from ghost_racer.pose_estimation.gate_detection import GateDetector
from ghost_racer.pose_estimation.gate_tracking import match_gate_lines


class SensorEstimator:
    def __init__(self, course, tilt, initial, detector=None):
        self.course = course
        self.tilt = tilt
        self.detector = detector or GateDetector()
        self.ekf = EKFEstimator(EKFConfig())
        self.ekf.reset(initial)
        self.pending = deque()
        self.last_imu = self.last_visual = None

    def update(self, sample):
        detections = corrections = 0
        for imu in sample.get("imu", ()):
            self.ekf.update_imu(imu["acceleration"], imu["gyro"], imu["timestamp"])
            self.last_imu = imu["timestamp"]
        for frame in sample.get("frames", ()):
            gates = self.detector.detect(frame["rgb"])
            detections += len(gates)
            self.pending.append((frame["timestamp"], self.detector.mask(frame["rgb"])))
        state = self.ekf.get_state()
        while self.pending and self.pending[0][0] <= state.timestamp:
            timestamp, mask = self.pending.popleft()
            prior = self.ekf.state_at(timestamp)
            lines = match_gate_lines(mask, self.course, prior, self.tilt) if prior else None
            if lines is not None:
                if self.ekf.update_gate_lines(**lines, timestamp=timestamp):
                    corrections += 1
                    self.last_visual = timestamp
                state = self.ekf.get_state()
        return state, detections, corrections
