import time
import numpy as np
import os
import sys
import yaml
import logging
from datetime import datetime, timezone
from typing import Optional, Dict, List, Tuple, Any

from lerobot.motors.motors_bus import MotorsBusBase

# Try to import hightorque_robot
try:
    import hightorque_robot as htr
except ImportError:
    # Fallback for development if package is not installed in env
    curr_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(curr_dir))))
    if project_root not in sys.path:
        sys.path.append(project_root)
    try:
        import hightorque_robot as htr
    except ImportError:
        print("Warning: hightorque_robot not found")
        htr = None

# Try to import Panthera wrapper
Panthera = None
try:
    # Resolve the SDK from an explicit environment variable first, then from
    # the common sibling layouts used by this project.  The old implementation
    # assumed the SDK was directly under Desktop and missed the Panthera-HT
    # directory level.
    curr_file = os.path.abspath(__file__)
    sdk_candidates = []
    sdk_root = os.getenv("PANTHERA_SDK_ROOT")
    if sdk_root:
        sdk_candidates.append(os.path.join(sdk_root, "panthera_python", "scripts"))

    desktop_root = os.path.dirname(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(curr_file)))))
    )
    sdk_candidates.extend(
        [
            os.path.join(desktop_root, "Panthera-HT", "Panthera-HT_SDK", "panthera_python", "scripts"),
            os.path.join(desktop_root, "Panthera-HT_SDK", "panthera_python", "scripts"),
        ]
    )

    scripts_path = next((path for path in sdk_candidates if os.path.isdir(path)), sdk_candidates[0])
    if scripts_path not in sys.path:
        sys.path.append(scripts_path)

    from Panthera_lib.Panthera import Panthera
except ImportError as e:
    print(f"Warning: Failed to import Panthera from {scripts_path}: {e}")
except Exception as e:
    print(f"Warning: Unexpected error importing Panthera: {e}")

logger = logging.getLogger(__name__)


class PantheraConnectionError(RuntimeError):
    """Raised after repeated invalid reads from a Panthera motor bus."""

    code = "PANTHERA_CONNECTION_LOST"
    hardware_failure = True

    def __init__(self, message, health=None):
        super().__init__(message)
        self.hardware_health = health or {}


class PantheraMotorsBus(MotorsBusBase):
    """
    LeRobot MotorsBus implementation for Panthera Robot.
    """
    def __init__(self, config_path, port=None, motors=None):
        # We don't call super().__init__ because it requires specific arguments
        # and we manage our own state.
        # However, we must ensure we have attributes expected by consumers if any.

        self.config_path = config_path
        self.robot = None
        self.htr_motors = []
        self.motor_names = []
        self._is_connected = False
        self._faulted = False
        self._read_attempts = 0
        self._successful_reads = 0
        self._consecutive_read_failures = 0
        self._last_read_duration_ms = None
        self._last_read_at = None
        self._last_read_error = None

        # Buffer for writes
        self.target_positions = None
        self.target_velocities = None
        self.target_torques = None

        # Mock self.motors to avoid crashes if accessed (though we override usage)
        self.motors = {}
        self.calibration = {}

    @property
    def is_connected(self) -> bool:
        return self._is_connected

    @property
    def connection_health(self) -> dict:
        attempts = self._read_attempts
        success_rate = self._successful_reads / attempts if attempts else None
        if self._faulted:
            status = "failed"
        elif self._consecutive_read_failures:
            status = "degraded"
        elif attempts:
            status = "good"
        else:
            status = "unknown"
        return {
            "status": status,
            "readAttempts": attempts,
            "successfulReads": self._successful_reads,
            "successRate": success_rate,
            "consecutiveFailures": self._consecutive_read_failures,
            "lastReadDurationMs": self._last_read_duration_ms,
            "lastReadAt": self._last_read_at,
            "lastError": self._last_read_error,
            "motorCount": len(self.htr_motors),
        }

    def mark_fault(self, error) -> None:
        """Mark the bus unusable after a control-loop communication fault."""
        self._faulted = True
        self._is_connected = False
        self._last_read_error = str(error)
        self._consecutive_read_failures = max(self._consecutive_read_failures, 3)

    def connect(self, handshake=True):
        if self.is_connected:
            return

        if htr is None:
            raise ImportError("hightorque_robot module is required but not found.")

        if not os.path.exists(self.config_path):
             pass

        print(f"Connecting to Panthera Robot with config: {self.config_path}")

        if Panthera is None:
             raise ImportError("Panthera class could not be imported.")

        # Panthera class handles config parsing and motor config path resolution internally
        try:
            self.robot = Panthera(self.config_path)
        except Exception as e:
            raise RuntimeError(f"Failed to initialize Panthera robot: {e}")

        self.htr_motors = self.robot.get_motors()

        if not self.htr_motors:
            raise RuntimeError("No motors found after connection.")

        self.motor_names = [f"motor_{i}" for i in range(len(self.htr_motors))]

        # Initialize buffers
        num_motors = len(self.htr_motors)
        self.target_positions = np.zeros(num_motors)
        self.target_velocities = np.zeros(num_motors)
        self.target_torques = np.zeros(num_motors)
        self._faulted = False
        self._read_attempts = 0
        self._successful_reads = 0
        self._consecutive_read_failures = 0
        self._last_read_duration_ms = None
        self._last_read_at = None
        self._last_read_error = None

        # Initial read with delay to allow connection stabilization
        time.sleep(2.0)
        self.robot.send_get_motor_state_cmd()
        self.robot.motor_send_cmd()

        self._is_connected = True
        logger.info(f"Connected to {num_motors} motors.")

    def disconnect(self, disable_torque=True):
        if self.robot is None and not self.htr_motors:
            return
        self.robot = None
        self.htr_motors = []
        self.motor_names = []
        self._is_connected = False
        logger.info("Disconnected from Panthera Robot.")

    def read(self, data_name, motor_name, normalize=True, num_retry=0):
        # Read single motor (inefficient, use sync_read)
        try:
            motor_idx = self.motor_names.index(motor_name)
        except ValueError:
            raise ValueError(f"Motor {motor_name} not found")

        state = self.htr_motors[motor_idx].get_current_motor_state()

        if data_name == "Present_Position":
            return state.position
        elif data_name == "Present_Velocity":
            return state.velocity
        elif data_name == "Present_Torque":
            return state.torque
        else:
            raise ValueError(f"Unknown data_name: {data_name}")

    def write(self, data_name, motor_name, value, normalize=True, num_retry=0):
        try:
            motor_idx = self.motor_names.index(motor_name)
        except ValueError:
            raise ValueError(f"Motor {motor_name} not found")

        if data_name == "Goal_Position":
            self.target_positions[motor_idx] = value
        elif data_name == "Goal_Velocity":
            self.target_velocities[motor_idx] = value
        elif data_name == "Goal_Torque":
            self.target_torques[motor_idx] = value

        pass

    def sync_read(self, data_name, motors=None, normalize=True, num_retry=0):
        """
        Read data from all motors. Returns dict {motor_name: value}.
        """
        if not self.is_connected or self.robot is None:
            raise PantheraConnectionError("Panthera CAN 总线未连接", self.connection_health)

        started = time.perf_counter()
        self._read_attempts += 1
        try:
            self.robot.send_get_motor_state_cmd()
            # Panthera SDK queues the read request; motor_send_cmd() flushes it
            # onto CAN.  Without the flush, get_current_motor_state() may keep
            # returning the previous sample and hide a degraded link.
            self.robot.motor_send_cmd()

            values = {}
            for i, motor in enumerate(self.htr_motors):
                state = motor.get_current_motor_state()
                if data_name == "Present_Position":
                    val = state.position
                elif data_name == "Present_Velocity":
                    val = state.velocity
                elif data_name == "Present_Torque":
                    val = state.torque
                else:
                    val = 0.0
                if not np.isfinite(float(val)) or abs(float(val)) >= 998:
                    raise ValueError(f"电机 {i + 1} 返回了无效状态值：{val}")
                values[self.motor_names[i]] = val
            if len(values) != len(self.htr_motors):
                raise ValueError(f"电机状态数量不完整：{len(values)}/{len(self.htr_motors)}")
        except Exception as exc:
            self._consecutive_read_failures += 1
            self._last_read_error = str(exc)
            self._last_read_duration_ms = round((time.perf_counter() - started) * 1000, 3)
            self._last_read_at = datetime.now(timezone.utc).isoformat()
            if self._consecutive_read_failures >= 3:
                self._faulted = True
                self._is_connected = False
                raise PantheraConnectionError(
                    f"Panthera CAN 连续 {self._consecutive_read_failures} 次读取失败：{exc}",
                    self.connection_health,
                ) from exc
            raise

        self._successful_reads += 1
        self._consecutive_read_failures = 0
        self._last_read_error = None
        self._last_read_duration_ms = round((time.perf_counter() - started) * 1000, 3)
        self._last_read_at = datetime.now(timezone.utc).isoformat()

        if motors is None:
            return values

        selected = [motors] if isinstance(motors, str) else list(motors)
        return {name: values[name] for name in selected if name in values}

    def sync_write(self, data_name, values, normalize=True):
        """
        Write data to motors. values is dict {motor_name: value}.
        """
        if not self.is_connected or self.robot is None:
            raise PantheraConnectionError("Panthera CAN 总线未连接", self.connection_health)

        # Update buffers from dict
        for name, val in values.items():
            if name in self.motor_names:
                idx = self.motor_names.index(name)
                if data_name == "Goal_Position":
                    self.target_positions[idx] = val
                elif data_name == "Goal_Velocity":
                    self.target_velocities[idx] = val
                elif data_name == "Goal_Torque":
                    self.target_torques[idx] = val

        # Send commands
        for i in range(len(self.htr_motors)):
            p = self.target_positions[i]
            v = self.target_velocities[i]
            t = self.target_torques[i]

            if data_name == "Goal_Position":
                 if t == 0:
                     t = 20.0 # Default max torque

            self.htr_motors[i].pos_vel_MAXtqe(p, v, t)

        self.robot.motor_send_cmd()

    # --- Abstract Method Implementations ---

    def _assert_protocol_is_compatible(self, instruction_name: str) -> None:
        pass

    def _handshake(self) -> None:
        pass

    def _find_single_motor(self, motor: str, initial_baudrate: int | None) -> tuple[int, int]:
        # Not applicable
        raise NotImplementedError

    def configure_motors(self) -> None:
        pass

    def disable_torque(self, motors=None, num_retry=0) -> None:
        # Override to avoid super()'s reliance on self.motors
        # For Panthera, we might not need explicit torque disable or SDK handles it
        pass

    def _disable_torque(self, motor: int, model: str, num_retry: int = 0) -> None:
        pass

    def enable_torque(self, motors=None, num_retry=0) -> None:
        # Override to avoid super()'s reliance on self.motors
        pass

    @property
    def is_calibrated(self) -> bool:
        return True

    def read_calibration(self):
        return {}

    def write_calibration(self, calibration_dict, cache=True) -> None:
        pass

    def _get_half_turn_homings(self, positions):
        return {}

    def _encode_sign(self, data_name, ids_values):
        return ids_values

    def _decode_sign(self, data_name, ids_values):
        return ids_values

    def _split_into_byte_chunks(self, value, length):
        return []

    def broadcast_ping(self, num_retry=0, raise_on_error=False):
        if not self.is_connected:
             return None
        return {i: 0 for i in range(len(self.htr_motors))}
