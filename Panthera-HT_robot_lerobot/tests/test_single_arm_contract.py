"""Offline contract: real Panthera bus/adapters -> LeRobot dataset features and frame.

From the repository root with the Python 3.12 environment active:
PYTHONPATH=lerobot/src:Panthera-HT_robot_lerobot/src python -m pytest -q Panthera-HT_robot_lerobot/tests/test_single_arm_contract.py
"""

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import yaml

from lerobot.cameras.realsense.configuration_realsense import RealSenseCameraConfig
from lerobot.utils.feature_utils import build_dataset_frame, hw_to_dataset_features
from lerobot_robot_panthera import PantheraFollower, PantheraFollowerConfig, PantheraLeader, PantheraLeaderConfig
from lerobot_robot_panthera import panthera_follower, panthera_leader
from lerobot_robot_panthera.motors import panthera_motors_bus


# Deliberately non-alphabetical: the file order, not a sort or an input dict's
# iteration order, determines the motor index and the dataset vector index.
JOINTS = ['yaw', 'lift', 'elbow', 'wrist_roll', 'wrist_pitch', 'tool']
NAMES = [f'{name}.pos' for name in [*JOINTS, 'gripper']]
LEADER_RAD = np.array([-.73, .19, -.41, 1.12, -.58, .37, 1.43])
FOLLOWER_RAD = np.array([.31, -.62, .83, -.24, .45, -.96, .67])


class SDKArm:
    """Only the SDK boundary is synthetic; observations don't echo requested targets."""

    def __init__(self, angles):
        self.angles = angles
        self.Motors = [Mock(spec_set=['get_current_motor_state', 'pos_vel_tqe_kp_kd']) for _ in angles]
        for motor, rad in zip(self.Motors, angles, strict=True):
            motor.get_current_motor_state.return_value = SimpleNamespace(position=rad)
        self.motor_count = len(angles)
        self.motor_send_cmd = Mock()
        self.send_get_motor_state_cmd = Mock()
        self.gripper_control_MIT = Mock()
        self.pos_vel_tqe_kp_kd = Mock()

    def get_current_pos(self):
        return self.angles[:-1]

    def get_current_pos_gripper(self):
        return self.angles[-1]

    def get_motors(self):
        return self.Motors

    def get_Gravity(self):
        return np.array([1., -2., 3., -4., 1., -2.])

    def get_current_vel(self):
        return np.zeros(6)

    def get_friction_compensation(self, **kwargs):
        return np.zeros(6)


@pytest.mark.parametrize('cached', [False, True], ids=['synchronous-read', 'control-loop-cache'])
def test_leader_to_follower_dataset_frame(tmp_path, monkeypatch, cached):
    config = tmp_path / 'arm.yaml'
    config.write_text(yaml.safe_dump({'kinematics': {'joint_names': JOINTS}}))
    leader_sdk, follower_sdk = SDKArm(LEADER_RAD), SDKArm(FOLLOWER_RAD)
    monkeypatch.setattr(panthera_motors_bus, 'htr', object())
    monkeypatch.setattr(panthera_motors_bus, 'Panthera', Mock(side_effect=[leader_sdk, follower_sdk]))
    monkeypatch.setattr(panthera_motors_bus, 'time', SimpleNamespace(
        sleep=lambda _: None, perf_counter=panthera_motors_bus.time.perf_counter))

    rgb = np.arange(4 * 6 * 3, dtype=np.uint8).reshape(4, 6, 3)
    depth_mm = np.arange(1000, 1024, dtype=np.uint16).reshape(4, 6)
    camera = Mock(spec=panthera_follower.RealSenseCamera)
    camera.is_connected = False
    camera.connect.side_effect = lambda: setattr(camera, 'is_connected', True)
    camera.async_read.return_value = rgb
    camera.read_depth.return_value = depth_mm
    camera.use_depth = True
    monkeypatch.setattr(panthera_follower, 'make_cameras_from_configs', lambda _: {'wrist': camera})
    cam_cfg = RealSenseCameraConfig(serial_number_or_name='offline', width=6, height=4, fps=30, use_depth=True)
    base = dict(param_path=str(config), calibration_dir=tmp_path)
    leader = PantheraLeader(PantheraLeaderConfig(**base))
    follower = PantheraFollower(PantheraFollowerConfig(**base, cameras={'wrist': cam_cfg}))

    # Keep real connect/motor mapping, but drive the control-loop sample explicitly.
    no_threads = SimpleNamespace(Thread=Mock())
    monkeypatch.setattr(panthera_leader, 'threading', no_threads)
    monkeypatch.setattr(panthera_follower, 'threading', no_threads)
    assert list(leader.action_features) == list(follower.action_features) == NAMES
    features = {**hw_to_dataset_features(follower.action_features, 'action'),
                **hw_to_dataset_features(follower.observation_features, 'observation')}
    leader.connect()
    follower.connect()
    try:
        if cached:
            # Run exactly one real control iteration, then make sure get_action
            # uses its output rather than quietly falling back to the bus read.
            leader_sdk.motor_send_cmd.side_effect = leader._stop_event.set
            leader._control_loop()
            leader_sdk.send_get_motor_state_cmd.reset_mock()
        action = leader.get_action()
        if cached:
            leader_sdk.send_get_motor_state_cmd.assert_not_called()
        assert action == dict(zip(NAMES, LEADER_RAD, strict=True))
        obs = follower.get_observation()
        assert set(obs) == {*NAMES, 'wrist', 'wrist_depth'}

        follower_sdk.motor_send_cmd.reset_mock()
        sent = follower.send_action(dict(reversed(action.items())))
        follower_sdk.motor_send_cmd.assert_called_once_with()
        assert sent == action
        # All six actual motor targets and the gripper use unscaled SDK radians,
        # with gravity feed-forward on the arm and zero feed-forward on the gripper.
        for motor, rad, torque in zip(follower_sdk.Motors, LEADER_RAD, [1,-2,3,-4,1,-2,0], strict=True):
            motor.pos_vel_tqe_kp_kd.assert_called_once()
            pos, vel, tau, kp, kd = motor.pos_vel_tqe_kp_kd.call_args.args
            assert (pos, vel, tau) == (rad, 0, torque)
            assert kp > 0 and kd > 0
        for key in ('action', 'observation.state'):
            assert features[key] == {'names': NAMES, 'shape': (7,), 'dtype': 'float32'}
        frame = {**build_dataset_frame(features, sent, 'action'), **build_dataset_frame(features, obs, 'observation')}
        for key, expected in [('action', LEADER_RAD), ('observation.state', FOLLOWER_RAD)]:
            np.testing.assert_array_equal(frame[key], expected.astype(np.float32), strict=True)
        for key, image in [('wrist', rgb), ('wrist_depth', depth_mm[..., None])]:
            field = f'observation.images.{key}'
            assert features[field]['shape'] == image.shape
            assert features[field]['info']['is_depth_map'] == (key == 'wrist_depth')
            np.testing.assert_array_equal(frame[field], image, strict=True)
    finally:
        # No worker was started. Release fake buses without an arm's 5s homing sequence.
        leader.bus.disconnect()
        follower.bus.disconnect()
        camera.is_connected = False
