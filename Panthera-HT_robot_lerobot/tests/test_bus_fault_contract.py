"""Exercise CAN failure handling without opening CAN or importing a device driver."""
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from lerobot_robot_panthera.motors import panthera_motors_bus as module


def test_invalid_reads_recover_then_latch_and_block_commands(monkeypatch, tmp_path):
    motor = Mock(spec_set=['get_current_motor_state', 'pos_vel_MAXtqe'])
    sdk = Mock(spec_set=['get_motors', 'send_get_motor_state_cmd', 'motor_send_cmd'])
    sdk.get_motors.return_value = [motor]
    monkeypatch.setattr(module, 'Panthera', lambda _: sdk)
    monkeypatch.setattr(module, 'htr', object())
    monkeypatch.setattr(module, 'time', SimpleNamespace(sleep=lambda _: None, perf_counter=module.time.perf_counter))
    bus = module.PantheraMotorsBus(tmp_path / 'fake.yaml')
    bus.connect()
    motor.get_current_motor_state.side_effect = [SimpleNamespace(position=v) for v in (float('nan'), 0.3, 999, 999, 999)]
    with pytest.raises(ValueError):
        bus.sync_read('Present_Position')
    assert bus.connection_health['status'] == 'degraded'
    assert bus.sync_read('Present_Position') == {'motor_0': 0.3}
    assert bus.connection_health['consecutiveFailures'] == 0
    for _ in range(2):
        with pytest.raises(ValueError):
            bus.sync_read('Present_Position')
    with pytest.raises(module.PantheraConnectionError) as fault:
        bus.sync_read('Present_Position')
    assert fault.value.hardware_health['consecutiveFailures'] == 3
    assert not bus.is_connected
    sdk.motor_send_cmd.reset_mock()
    with pytest.raises(module.PantheraConnectionError):
        bus.sync_write('Goal_Position', {'motor_0': 0.7})
    motor.pos_vel_MAXtqe.assert_not_called()
    sdk.motor_send_cmd.assert_not_called()
    bus.disconnect()
