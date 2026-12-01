"""Offline contract tests for the actual dual follower and its SDK command path."""

from pathlib import Path
from types import SimpleNamespace
import time
from unittest.mock import Mock

import numpy as np
import pytest
import yaml

from lerobot_robot_panthera import panthera_dual_follower as dual


JOINTS = ('shoulder', 'upper_arm', 'elbow', 'wrist_roll', 'wrist_pitch', 'wrist_yaw')
ALL_JOINTS = (*JOINTS, 'gripper')  # The adapter appends the gripper to six-joint configs.


class FakeBus:
    def __init__(self, path):
        side = Path(path).stem
        self.is_connected = False
        self.disconnect_count = 0
        self.motor_names = [f'{side}-servo-{i}' for i in range(7)]
        self.positions = np.arange(7, dtype=float) + (10 if side == 'left' else 30)
        self.target_positions = np.zeros(7)
        self.robot = SimpleNamespace(
            Motors=[Mock() for _ in self.motor_names],
            get_current_pos=self.positions.copy,
            get_Gravity=lambda: np.zeros(6),
            motor_send_cmd=Mock(),
        )

    def connect(self):
        self.is_connected = True

    def sync_read(self, register):
        assert self.is_connected and register == 'Present_Position'
        return dict(zip(self.motor_names, self.positions.tolist(), strict=True))

    def disconnect(self):
        self.is_connected = False
        self.disconnect_count += 1


class FakeCamera:
    def __init__(self):
        self.is_connected = False
        self.disconnect_count = 0
        self.use_depth = True
        self.rgb = np.arange(18, dtype=np.uint8).reshape(2, 3, 3)
        self.depth = np.arange(6, dtype=np.uint16).reshape(2, 3)

    def connect(self):
        self.is_connected = True

    def async_read(self):
        assert self.is_connected
        return self.rgb.copy()

    def read_depth(self):
        assert self.is_connected
        return self.depth.copy()

    def disconnect(self):
        self.is_connected = False
        self.disconnect_count += 1


@pytest.fixture
def robot(tmp_path, monkeypatch):
    paths = [tmp_path / f'{side}.yaml' for side in ('left', 'right')]
    for path in paths:
        path.write_text(yaml.safe_dump({'kinematics': {'joint_names': list(JOINTS)}}))
    camera = FakeCamera()
    monkeypatch.setattr(dual, 'PantheraMotorsBus', FakeBus)
    monkeypatch.setattr(dual, 'RealSenseCamera', FakeCamera)
    monkeypatch.setattr(dual, 'make_cameras_from_configs', lambda configs: {'top': camera})
    # Freeze elapsed time so idle compensation never overwrites a tested command.
    # The real control thread still starts, sleeps between ticks, and shuts down.
    monkeypatch.setattr(dual, 'time', SimpleNamespace(time=lambda: 0.0, sleep=lambda s: time.sleep(min(s, 0.001))))
    cfg = dual.PantheraDualFollowerConfig(
        id='offline', calibration_dir=tmp_path,
        left_param_path=str(paths[0]), right_param_path=str(paths[1]),
        cameras={'top': dual.RealSenseCameraConfig(serial_number_or_name='offline', width=3, height=2, fps=30, use_depth=True)},
    )
    robot = dual.PantheraDualFollower(cfg)
    robot.connect()
    try:
        yield robot
    finally:
        robot.disconnect()


def test_dual_arm_features_and_routing(robot):
    joints = {f'{side}_{name}.pos': float for side in ('left', 'right') for name in ALL_JOINTS}
    assert robot.action_features == joints
    assert robot.observation_features == {**joints, 'top': (2, 3, 3), 'top_depth': (2, 3, 1)}

    # Interleave sides and reverse joint order: routing must follow names, not input order.
    action = {f'{side}_{name}.pos': sign * (i + 0.5) for i, name in reversed(list(enumerate(ALL_JOINTS)))
              for side, sign in [('right', -1), ('left', 1)]}
    assert robot.send_action(action.copy()) == action
    for side, bus in [('left', robot.left_bus), ('right', robot.right_bus)]:
        bus.robot.motor_send_cmd.assert_called_once_with()
        for name, motor in zip(ALL_JOINTS, bus.robot.Motors, strict=True):
            assert motor.pos_vel_tqe_kp_kd.call_args.args[0] == action[f'{side}_{name}.pos']

    # Unspecified joints must retain the previous target, including on the other arm.
    assert robot.send_action({'right_elbow.pos': 8.5}) == {'right_elbow.pos': 8.5}
    for side, bus in [('left', robot.left_bus), ('right', robot.right_bus)]:
        expected = [8.5 if (side, name) == ('right', 'elbow') else action[f'{side}_{name}.pos'] for name in ALL_JOINTS]
        assert [m.pos_vel_tqe_kp_kd.call_args.args[0] for m in bus.robot.Motors] == expected

    obs = robot.get_observation()
    assert obs.keys() == robot.observation_features.keys()
    for side, origin in [('left', 10), ('right', 30)]:
        for i, name in enumerate(ALL_JOINTS):
            value = obs[f'{side}_{name}.pos']
            assert isinstance(value, float) and value == origin + i
    np.testing.assert_array_equal(obs['top'], robot.cameras['top'].rgb)
    np.testing.assert_array_equal(obs['top_depth'], robot.cameras['top'].depth[..., None])


def test_disconnect_stops_commands_and_releases_both_arms_and_camera(robot):
    thread = robot._thread
    assert robot.is_connected and thread.is_alive()
    robot.disconnect()
    robot.disconnect()  # No duplicate disconnect on a closed SDK handle.
    assert not robot.is_connected and not thread.is_alive()
    for device in (robot.left_bus, robot.right_bus, robot.cameras['top']):
        assert not device.is_connected and device.disconnect_count == 1
    for bus in (robot.left_bus, robot.right_bus):
        for motor in bus.robot.Motors:
            motor.pos_vel_tqe_kp_kd.assert_called_once_with(0, 0, 0, 0, 0)
        bus.robot.motor_send_cmd.assert_called_once_with()
    with pytest.raises(dual.DeviceNotConnectedError):
        robot.get_observation()
    with pytest.raises(dual.DeviceNotConnectedError):
        robot.send_action({'left_elbow.pos': 1.0})
