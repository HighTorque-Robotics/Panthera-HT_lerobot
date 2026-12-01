# Copyright 2024 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Records teleoperation data, or on Panthera, manual teaching data without a teleoperator.
For legacy policy recording, pass ``--policy.path=...`` and an ``eval_`` dataset name.
Use ``lerobot-rollout`` for the upstream policy deployment workflow. Set
``--control_socket=/path/to/socket`` for HTStation episode control and observation previews.

Requires: pip install 'lerobot[core_scripts]'  (includes dataset + hardware + viz extras)

Example:

```shell
lerobot-record \\
    --robot.type=so100_follower \\
    --robot.port=/dev/tty.usbmodem58760431541 \\
    --robot.cameras="{laptop: {type: opencv, index_or_path: 0, width: 640, height: 480, fps: 30}}" \\
    --robot.id=black \\
    --teleop.type=so100_leader \\
    --teleop.port=/dev/tty.usbmodem58760431551 \\
    --teleop.id=blue \\
    --dataset.repo_id=<my_username>/<my_dataset_name> \\
    --dataset.num_episodes=2 \\
    --dataset.single_task="Grab the cube" \\
    --dataset.streaming_encoding=true \\
    --dataset.encoder_threads=2 \\
    --display_data=true
```

To stream the data to Foxglove instead of Rerun, add ``--display_mode=foxglove`` (then connect the
Foxglove app to ``ws://127.0.0.1:8765``; override the port with ``--display_port=<port>``).

Example recording with bimanual so100:
```shell
lerobot-record \\
  --robot.type=bi_so_follower \\
  --robot.left_arm_config.port=/dev/tty.usbmodem5A460822851 \\
  --robot.right_arm_config.port=/dev/tty.usbmodem5A460814411 \\
  --robot.id=bimanual_follower \\
  --robot.left_arm_config.cameras='{
    wrist: {"type": "opencv", "index_or_path": 1, "width": 640, "height": 480, "fps": 30},
    top: {"type": "opencv", "index_or_path": 3, "width": 640, "height": 480, "fps": 30},
  }' --robot.right_arm_config.cameras='{
    wrist: {"type": "opencv", "index_or_path": 2, "width": 640, "height": 480, "fps": 30},
    front: {"type": "opencv", "index_or_path": 4, "width": 640, "height": 480, "fps": 30},
  }' \\
  --teleop.type=bi_so_leader \\
  --teleop.left_arm_config.port=/dev/tty.usbmodem5A460852721 \\
  --teleop.right_arm_config.port=/dev/tty.usbmodem5A460819811 \\
  --teleop.id=bimanual_leader \\
  --display_data=true \\
  --dataset.repo_id=${HF_USER}/bimanual-so-handover-cube \\
  --dataset.num_episodes=25 \\
  --dataset.single_task="Grab and handover the red cube to the other arm" \\
  --dataset.streaming_encoding=true \\
  --dataset.encoder_threads=2
```

Example recording with custom video encoding parameters:
```shell
lerobot-record \\
    --robot.type=so100_follower \\
    --robot.port=/dev/tty.usbmodem58760431541 \\
    --robot.cameras="{laptop: {type: opencv, index_or_path: 0, width: 640, height: 480, fps: 30}}" \\
    --robot.id=black \\
    --teleop.type=so100_leader \\
    --teleop.port=/dev/tty.usbmodem58760431551 \\
    --teleop.id=blue \\
    --dataset.repo_id=<my_username>/<my_dataset_name> \\
    --dataset.num_episodes=2 \\
    --dataset.single_task="Grab the cube" \\
    --dataset.streaming_encoding=true \\
    --dataset.encoder_threads=2 \\
    --dataset.rgb_encoder.vcodec=h264 \\
    --dataset.rgb_encoder.preset=fast \\
    --dataset.rgb_encoder.extra_options={"tune": "film", "profile:v": "high", "bf": 2} \\
    --display_data=true
```
"""

import logging
import time
from dataclasses import asdict, dataclass
from pprint import pformat

from lerobot.cameras import CameraConfig  # noqa: F401
from lerobot.cameras.opencv import OpenCVCameraConfig  # noqa: F401
from lerobot.cameras.reachy2_camera import Reachy2CameraConfig  # noqa: F401
from lerobot.cameras.realsense import RealSenseCameraConfig  # noqa: F401
from lerobot.cameras.zmq import ZMQCameraConfig  # noqa: F401
from lerobot.common.control_utils import (
    predict_action,
    sanity_check_dataset_name,
    sanity_check_dataset_robot_compatibility,
)
from lerobot.configs import parser
from lerobot.configs.dataset import DatasetRecordConfig
from lerobot.configs.policies import PreTrainedConfig
from lerobot.datasets import (
    LeRobotDataset,
    VideoEncodingManager,
    aggregate_pipeline_dataset_features,
    create_initial_features,
    safe_stop_image_writer,
)
from lerobot.processor import (
    PolicyProcessorPipeline,
    RobotAction,
    RobotObservation,
    RobotProcessorPipeline,
    make_default_processors,
)
from lerobot.policies import make_policy, make_pre_post_processors, make_robot_action
from lerobot.policies.pretrained import PreTrainedPolicy
from lerobot.robots import (  # noqa: F401
    Robot,
    RobotConfig,
    bi_openarm_follower,
    bi_rebot_b601_follower,
    bi_so_follower,
    bi_yam_follower,
    earthrover_mini_plus,
    hope_jr,
    koch_follower,
    make_robot_from_config,
    omx_follower,
    openarm_follower,
    reachy2,
    rebot_b601_follower,
    sim_robot,
    so_follower,
    unitree_g1 as unitree_g1_robot,
    yam_follower,
)
from lerobot.robots.utils import check_control_rate, episode_ended, start_episode
from lerobot.teleoperators import (  # noqa: F401
    Teleoperator,
    TeleoperatorConfig,
    bi_openarm_leader,
    bi_openarm_mini,
    bi_rebot_102_leader,
    bi_so_leader,
    homunculus,
    koch_leader,
    make_teleoperator_from_config,
    omx_leader,
    openarm_leader,
    openarm_mini,
    reachy2_teleoperator,
    rebot_102_leader,
    so_leader,
    unitree_g1,
)
from lerobot.teleoperators.keyboard import KeyboardTeleop
from lerobot.utils.constants import ACTION, OBS_STR
from lerobot.utils.cycle_timer import CycleTimer
from lerobot.utils.feature_utils import build_dataset_frame, combine_feature_dicts
from lerobot.utils.import_utils import register_third_party_plugins
from lerobot.utils.keyboard_input import init_keyboard_listener
from lerobot.utils.record_control import RecordControlServer
from lerobot.utils.device_utils import get_safe_torch_device
from lerobot.utils.utils import init_logging, log_say
from lerobot.utils.visualization_utils import (
    init_visualization,
    log_visualization_data,
    shutdown_visualization,
)


@dataclass
class RecordConfig:
    robot: RobotConfig
    dataset: DatasetRecordConfig
    # Optional teleoperator to control the robot.
    teleop: TeleoperatorConfig | None = None
    # Display all cameras on screen
    display_data: bool = False
    # Visualization backend used when display_data is True: "rerun" or "foxglove".
    display_mode: str = "rerun"
    # For "rerun": IP of a remote server to send to. For "foxglove": interface to bind the WebSocket
    # server to (127.0.0.1 for local only, 0.0.0.0 for all interfaces).
    display_ip: str | None = None
    # For "rerun": port of the remote server. For "foxglove": port to bind the WebSocket server to.
    display_port: int | None = None
    # Whether to display compressed (JPEG) images instead of raw frames
    display_compressed_images: bool = False
    # Use vocal synthesis to read events.
    play_sounds: bool = True
    # Resume recording on an existing dataset.
    resume: bool = False
    # Compatibility with the Panthera policy recording workflow.
    policy: PreTrainedConfig | None = None
    # Optional local Unix socket for HTStation/Agent episode controls.
    control_socket: str | None = None

    def __post_init__(self):
        policy_path = parser.get_path_arg("policy")
        if policy_path:
            yaml_overrides = parser.get_yaml_overrides("policy")
            cli_overrides = parser.get_cli_overrides("policy") or []
            self.policy = PreTrainedConfig.from_pretrained(
                policy_path,
                revision=parser.get_pretrained_revision("policy"),
                cli_overrides=yaml_overrides + cli_overrides,
            )

        if self.teleop is None and self.policy is None:
            logging.info("No teleoperator or policy provided; using robot teaching mode when supported.")

    @classmethod
    def __get_path_fields__(cls) -> list[str]:
        return ["policy"]


""" --------------- record_loop() data flow --------------------------
       [ Robot ]
           V
     [ robot.get_observation() ] ---> raw_obs
           V
     [ robot_observation_processor ] ---> processed_obs
           V
     [ Teleoperator ]
     |
     |  [teleop.get_action] -> raw_action
     |          |
     |          V
     | [teleop_action_processor]
     |          |
     '---> processed_teleop_action
                               V
                  [ robot_action_processor ] --> robot_action_to_send
                               V
                    [ robot.send_action() ] -- (Robot Executes)
                               V
                    ( Save to Dataset )
                               V
                  ( Rerun Log / Loop Wait )
"""


@safe_stop_image_writer
def record_loop(
    robot: Robot,
    events: dict[str, bool],
    fps: int,
    teleop_action_processor: RobotProcessorPipeline[
        tuple[RobotAction, RobotObservation], RobotAction
    ],  # runs after teleop
    robot_action_processor: RobotProcessorPipeline[
        tuple[RobotAction, RobotObservation], RobotAction
    ],  # runs before robot
    robot_observation_processor: RobotProcessorPipeline[
        RobotObservation, RobotObservation
    ],  # runs after robot
    dataset: LeRobotDataset | None = None,
    teleop: Teleoperator | list[Teleoperator] | None = None,
    control_time_s: float | None = None,
    single_task: str | None = None,
    display_data: bool = False,
    display_mode: str = "rerun",
    display_compressed_images: bool = False,
    timer: CycleTimer | None = None,
    *,
    policy: PreTrainedPolicy | None = None,
    preprocessor: PolicyProcessorPipeline | None = None,
    postprocessor: PolicyProcessorPipeline | None = None,
    control: RecordControlServer | None = None,
) -> None:
    """Drive the robot from the teleoperator at *fps*, optionally recording each frame.

    *timer* lets a caller that runs several phases — :func:`record` records one episode
    per call, with an unrecorded reset phase in between — keep one
    :class:`~lerobot.utils.cycle_timer.CycleTimer` across all of them, so the cadence
    statistics span the whole session and are reported per episode.  Without it each
    call gets a private timer: identical pacing and identical slow-loop warnings, just
    no end-of-run summary, since a single phase has no run to summarise.
    """
    if dataset is not None and dataset.fps != fps:
        raise ValueError(f"The dataset fps should be equal to requested fps ({dataset.fps} != {fps}).")
    if control_time_s is None:
        raise ValueError("`control_time_s` is required: it is how long the loop runs.")

    # Multi-teleop is LeKiwi-only: one arm leader plus a keyboard that drives the base.
    multi_teleop: tuple[Teleoperator, KeyboardTeleop] | None = None
    if isinstance(teleop, list):
        teleop_keyboard = next((t for t in teleop if isinstance(t, KeyboardTeleop)), None)
        teleop_arm = next(
            (
                t
                for t in teleop
                if isinstance(
                    t,
                    (
                        so_leader.SO100Leader
                        | so_leader.SO101Leader
                        | koch_leader.KochLeader
                        | omx_leader.OmxLeader
                    ),
                )
            ),
            None,
        )

        if not (teleop_arm and teleop_keyboard and len(teleop) == 2 and robot.name == "lekiwi_client"):
            raise ValueError(
                "For multi-teleop, the list must contain exactly one KeyboardTeleop and one arm teleoperator. Currently only supported for LeKiwi robot."
            )
        multi_teleop = (teleop_arm, teleop_keyboard)

    if timer is None:
        timer = CycleTimer(fps, records_data=dataset is not None)

    no_action_count = 0
    timestamp = 0.0
    start_episode_t = time.perf_counter()

    def publish_hardware_health() -> None:
        if control is None or not hasattr(control, "publish_hardware_health"):
            return
        health = {}
        if hasattr(robot, "get_connection_health"):
            health["follower"] = robot.get_connection_health()
        if teleop is not None and hasattr(teleop, "get_connection_health"):
            health["leader"] = teleop.get_connection_health()
        if health:
            control.publish_hardware_health(health)

    def handle_hardware_error(exc: Exception) -> bool:
        """Return True when the current episode should be discarded and rerecorded."""
        if not getattr(exc, "hardware_failure", False):
            return False
        if control is not None and hasattr(control, "publish_hardware_error"):
            control.publish_hardware_error(exc, getattr(exc, "hardware_health", {}))
        if getattr(exc, "hardware_recovery_required", False):
            events["exit_early"] = True
            events["rerecord_episode"] = True
            return True
        events["hardware_fault"] = True
        raise exc

    while timestamp < control_time_s:
        if control is not None:
            control.apply_to_events(events)

        # Checked before `tick()`: this iteration is not a control tick, so it should not
        # be timed as one.
        if events["exit_early"]:
            events["exit_early"] = False
            break

        timer.tick()
        try:
            with timer.section("observe"):
                # Get robot observation
                obs = robot.get_observation()
                publish_hardware_health()

            with timer.section("process_obs"):
                # Applies a pipeline to the raw robot observation, default is IdentityProcessor
                obs_processed = robot_observation_processor(obs)
                if control is not None:
                    control.publish_observation(obs_processed)

                if dataset is not None:
                    observation_frame = build_dataset_frame(dataset.features, obs_processed, prefix=OBS_STR)

            with timer.section("teleop"):
                # Get action from teleop
                if policy is not None:
                    if dataset is None or preprocessor is None or postprocessor is None:
                        raise ValueError("Policy recording requires a dataset and policy processors.")
                    action_values = predict_action(
                        observation=observation_frame,
                        policy=policy,
                        device=get_safe_torch_device(policy.config.device),
                        preprocessor=preprocessor,
                        postprocessor=postprocessor,
                        use_amp=policy.config.use_amp,
                        task=single_task,
                        robot_type=robot.robot_type,
                    )
                    action_values = make_robot_action(action_values, dataset.features)
                    robot_action_to_send = robot_action_processor((action_values, obs))

                elif isinstance(teleop, Teleoperator):
                    act = teleop.get_action()
                    if robot.name == "unitree_g1":
                        teleop.send_feedback(obs)

                    # Applies a pipeline to the raw teleop action, default is IdentityProcessor
                    act_processed_teleop = teleop_action_processor((act, obs))
                    action_values = act_processed_teleop
                    robot_action_to_send = robot_action_processor((act_processed_teleop, obs))

                elif multi_teleop is not None:
                    arm_teleop, keyboard_teleop = multi_teleop
                    arm_action = arm_teleop.get_action()
                    arm_action = {f"arm_{k}": v for k, v in arm_action.items()}
                    keyboard_action = keyboard_teleop.get_action()
                    base_action = robot._from_keyboard_to_base_action(keyboard_action)  # type: ignore[attr-defined]
                    act = {**arm_action, **base_action} if len(base_action) > 0 else arm_action
                    act_processed_teleop = teleop_action_processor((act, obs))
                    action_values = act_processed_teleop
                    robot_action_to_send = robot_action_processor((act_processed_teleop, obs))
                elif dataset is not None and hasattr(robot, "enable_teaching_mode"):
                    # Single-arm manual teaching: use the current joint positions as
                    # the action while the robot's teaching controller provides
                    # gravity compensation.
                    act = {key: value for key, value in obs.items() if key.endswith(".pos")}
                    act_processed_teleop = teleop_action_processor((act, obs))
                    action_values = act_processed_teleop
                    robot_action_to_send = robot_action_processor((act_processed_teleop, obs))

                else:
                    robot_action_to_send = None
                    no_action_count += 1
                    if no_action_count == 1 or no_action_count % 10 == 0:
                        logging.warning(
                            "No teleoperator provided, skipping action generation. "
                            "This is likely to happen when resetting the environment without a teleop device. "
                            "The robot won't be at its rest position at the start of the next episode."
                        )

            # Nothing to send and nothing to record, but the phase still has to be paced and
            # still has to end: `continue`ing straight past the tail of the loop body used to
            # spin at full CPU speed on a `control_time_s` that never advanced.
            if robot_action_to_send is None:
                timer.wait()
                timestamp = time.perf_counter() - start_episode_t
                continue

            with timer.section("send"):
                # Send action to robot
                # Action can eventually be clipped using `max_relative_target`,
                # so action actually sent is saved in the dataset. action = postprocessor.process(action)
                # TODO(steven, pepijn, adil): we should use a pipeline step to clip the action, so the sent action is the action that we input to the robot.
                _sent_action = robot.send_action(robot_action_to_send)
        except Exception as exc:
            if handle_hardware_error(exc):
                return
            raise

        # Write to dataset
        if dataset is not None:
            with timer.section("record"):
                action_frame = build_dataset_frame(dataset.features, action_values, prefix=ACTION)
                frame = {**observation_frame, **action_frame, "task": single_task}
                dataset.add_frame(frame)

        if display_data:
            with timer.section("telemetry"):
                log_visualization_data(
                    display_mode,
                    observation=obs_processed,
                    action=action_values,
                    compress_images=display_compressed_images,
                )

        # End the recorded episode when the sim robot's episode ends (success, failure or step limit).
        if dataset is not None and episode_ended(robot):
            break

        timer.wait()

        timestamp = time.perf_counter() - start_episode_t


@parser.wrap()
def record(
    cfg: RecordConfig,
    teleop_action_processor: RobotProcessorPipeline | None = None,
    robot_action_processor: RobotProcessorPipeline | None = None,
    robot_observation_processor: RobotProcessorPipeline | None = None,
) -> LeRobotDataset:
    init_logging()
    logging.info(pformat(asdict(cfg)))
    if cfg.display_data:
        init_visualization(
            cfg.display_mode, session_name="recording", ip=cfg.display_ip, port=cfg.display_port
        )
    display_compressed_images = (
        True
        if (cfg.display_data and cfg.display_ip is not None and cfg.display_port is not None)
        else cfg.display_compressed_images
    )

    robot = make_robot_from_config(cfg.robot)
    if cfg.teleop is None and cfg.policy is None and not hasattr(robot, "enable_teaching_mode"):
        raise ValueError("Set --teleop.type or --policy.path; this robot does not support manual teaching.")
    check_control_rate(robot, cfg.dataset.fps, "--dataset.fps")
    teleop = make_teleoperator_from_config(cfg.teleop) if cfg.teleop is not None else None

    # Fall back to identity pipelines when the caller doesn't supply processors.
    if (
        teleop_action_processor is None
        or robot_action_processor is None
        or robot_observation_processor is None
    ):
        _t, _r, _o = make_default_processors()
        teleop_action_processor = teleop_action_processor or _t
        robot_action_processor = robot_action_processor or _r
        robot_observation_processor = robot_observation_processor or _o

    dataset_features = combine_feature_dicts(
        aggregate_pipeline_dataset_features(
            pipeline=teleop_action_processor,
            initial_features=create_initial_features(
                action=robot.action_features
            ),  # TODO(steven, pepijn): in future this should be come from teleop or policy
            use_videos=cfg.dataset.video,
        ),
        aggregate_pipeline_dataset_features(
            pipeline=robot_observation_processor,
            initial_features=create_initial_features(observation=robot.observation_features),
            use_videos=cfg.dataset.video,
        ),
    )

    dataset = None
    listener = None
    events = {"hardware_fault": False}
    control = RecordControlServer(cfg.control_socket)
    policy = None
    preprocessor = None
    postprocessor = None
    # One timer for the whole session, so its statistics describe the recording rather
    # than one episode's slice of it.  The reset phases below deliberately run on their
    # own private timers: they write no frames, so folding their ticks in would dilute
    # every number that answers "did I record at `fps`?".
    timer = CycleTimer(cfg.dataset.fps)

    control.start()
    try:
        if cfg.resume:
            num_cameras = len(robot.cameras) if hasattr(robot, "cameras") else 0
            dataset = LeRobotDataset.resume(
                cfg.dataset.repo_id,
                root=cfg.dataset.root,
                batch_encoding_size=cfg.dataset.video_encoding_batch_size,
                rgb_encoder=cfg.dataset.rgb_encoder,
                depth_encoder=cfg.dataset.depth_encoder,
                encoder_threads=cfg.dataset.encoder_threads,
                streaming_encoding=cfg.dataset.streaming_encoding,
                encoder_queue_maxsize=cfg.dataset.encoder_queue_maxsize,
                image_writer_processes=cfg.dataset.num_image_writer_processes if num_cameras > 0 else 0,
                image_writer_threads=cfg.dataset.num_image_writer_threads_per_camera * num_cameras
                if num_cameras > 0
                else 0,
            )
            sanity_check_dataset_robot_compatibility(dataset, robot, cfg.dataset.fps, dataset_features)
        else:
            sanity_check_dataset_name(cfg.dataset.repo_id, cfg.policy)
            cfg.dataset.stamp_repo_id()
            num_cameras = len(robot.cameras)  # type: ignore[attr-defined]
            dataset = LeRobotDataset.create(
                cfg.dataset.repo_id,
                cfg.dataset.fps,
                root=cfg.dataset.root,
                robot_type=robot.robot_type,
                features=dataset_features,
                use_videos=cfg.dataset.video,
                image_writer_processes=cfg.dataset.num_image_writer_processes,
                image_writer_threads=cfg.dataset.num_image_writer_threads_per_camera * num_cameras,
                batch_encoding_size=cfg.dataset.video_encoding_batch_size,
                rgb_encoder=cfg.dataset.rgb_encoder,
                depth_encoder=cfg.dataset.depth_encoder,
                encoder_threads=cfg.dataset.encoder_threads,
                streaming_encoding=cfg.dataset.streaming_encoding,
                encoder_queue_maxsize=cfg.dataset.encoder_queue_maxsize,
            )

        if cfg.policy is not None:
            policy = make_policy(cfg.policy, ds_meta=dataset.meta)
            preprocessor, postprocessor = make_pre_post_processors(
                policy_cfg=cfg.policy,
                pretrained_path=cfg.policy.pretrained_path,
                pretrained_revision=cfg.policy.pretrained_revision,
                dataset_stats=dataset.meta.stats,
                dataset_meta=dataset.meta,
            )

        # Connect the teleoperator before the robot so the robot isn't left idle (and possibly
        # tripping a firmware watchdog) during teleop init. Matches lerobot_teleoperate.py.
        if teleop is not None:
            teleop.connect()
        robot.connect()
        if control.stop_requested:
            raise InterruptedError("Recording stopped while connecting hardware")

        # Panthera adapters expose explicit safe-pose helpers.  Keep these
        # optional so the upstream recorder remains generic for other robots.
        if teleop is not None and hasattr(teleop, "move_to_initial_position"):
            logging.info("Moving teleoperator to its initial position")
            teleop.move_to_initial_position(duration_s=5.0)
        if hasattr(robot, "move_to_initial_position"):
            logging.info("Moving robot to its initial position")
            robot.move_to_initial_position(duration_s=5.0)
            time.sleep(2.0)

        if teleop is None and policy is None and hasattr(robot, "enable_teaching_mode"):
            robot.enable_teaching_mode()
            logging.info("Robot teaching mode enabled for single-arm recording")

        listener, events = init_keyboard_listener()
        control.announce_ready()

        if not cfg.dataset.streaming_encoding:
            logging.info(
                "Streaming encoding is disabled. If you have capable hardware, consider enabling it for way faster episode saving. --dataset.streaming_encoding=true --dataset.encoder_threads=2 # --dataset.rgb_encoder.vcodec=auto. More info in the documentation: https://huggingface.co/docs/lerobot/streaming_video_encoding"
            )

        with VideoEncodingManager(dataset):
            recorded_episodes = 0
            while recorded_episodes < cfg.dataset.num_episodes and not events["stop_recording"]:
                def publish_ready_preview():
                    if not control.has_client:
                        return
                    observation = robot_observation_processor(robot.get_observation())
                    control.publish_observation(observation)

                if not control.wait_for_start(events, on_wait=publish_ready_preview):
                    break
                control.begin_episode()
                episode_index = dataset.num_episodes
                start_episode(robot)
                if policy is not None:
                    policy.reset()
                    preprocessor.reset()
                    postprocessor.reset()
                log_say(f"Recording episode {episode_index}", cfg.play_sounds)
                record_loop(
                    robot=robot,
                    events=events,
                    fps=cfg.dataset.fps,
                    teleop_action_processor=teleop_action_processor,
                    robot_action_processor=robot_action_processor,
                    robot_observation_processor=robot_observation_processor,
                    teleop=teleop,
                    policy=policy,
                    preprocessor=preprocessor,
                    postprocessor=postprocessor,
                    dataset=dataset,
                    control_time_s=cfg.dataset.episode_time_s,
                    single_task=cfg.dataset.single_task,
                    display_data=cfg.display_data,
                    display_mode=cfg.display_mode,
                    display_compressed_images=display_compressed_images,
                    control=control,
                    timer=timer,
                )
                control.apply_to_events(events)

                # Execute a few seconds without recording to give time to manually reset the environment
                # Skip reset for the last episode to be recorded
                if not events["stop_recording"] and (
                    (recorded_episodes < cfg.dataset.num_episodes - 1) or events["rerecord_episode"]
                ):
                    control.send_status("resetting")
                    log_say("Reset the environment", cfg.play_sounds)

                    has_safe_pose = hasattr(robot, "move_to_initial_position") or (
                        teleop is not None and hasattr(teleop, "move_to_initial_position")
                    )
                    if has_safe_pose:
                        if teleop is not None and hasattr(teleop, "move_to_initial_position"):
                            teleop.move_to_initial_position(duration_s=5.0)
                        if hasattr(robot, "move_to_initial_position"):
                            robot.move_to_initial_position(duration_s=5.0)
                        time.sleep(2.0)
                        wait_start = time.time()
                        while time.time() - wait_start < cfg.dataset.reset_time_s:
                            control.apply_to_events(events)
                            publish_ready_preview()
                            if events["stop_recording"] or events["exit_early"]:
                                break
                            time.sleep(0.02)
                        events["exit_early"] = False
                    else:
                        record_loop(
                            robot=robot,
                            events=events,
                            fps=cfg.dataset.fps,
                            teleop_action_processor=teleop_action_processor,
                            robot_action_processor=robot_action_processor,
                            robot_observation_processor=robot_observation_processor,
                            teleop=teleop,
                            control_time_s=cfg.dataset.reset_time_s,
                            single_task=cfg.dataset.single_task,
                            display_data=cfg.display_data,
                            display_mode=cfg.display_mode,
                            display_compressed_images=display_compressed_images,
                            control=control,
                        )

                if events["rerecord_episode"]:
                    log_say("Re-record episode", cfg.play_sounds)
                    events["rerecord_episode"] = False
                    events["exit_early"] = False
                    dataset.clear_episode_buffer()
                    control.finish_episode(rerecord=True)
                    timer.log_episode_summary("discarded episode")
                    timer.restart()
                    continue

                control.send_status("saving")
                dataset.save_episode()
                recorded_episodes += 1
                control.finish_episode()
                # Close the window on the episode just saved.  The digest is emitted on
                # the next episode's first tick, so the reset phase, `save_episode` and
                # the spoken prompts in between are excluded from the cadence instead of
                # being charged to whichever episode they sit next to.  `restart()` then
                # exempts that first tick, whose cameras have been idle for seconds.
                timer.log_episode_summary(f"episode {episode_index}")
                timer.restart()
    finally:
        # First, and in `finally`: ^C is how most recording sessions end, and the summary
        # is most useful before the video encoding and the hub upload scroll it away.
        timer.log_run_summary()

        control.send_status("finalizing")
        log_say("Stop recording", cfg.play_sounds, blocking=True)

        if dataset:
            dataset.finalize()

        if teleop is None and policy is None and robot.is_connected and hasattr(robot, "disable_teaching_mode"):
            robot.disable_teaching_mode()

        try:
            if not events.get("hardware_fault"):
                if robot.is_connected and hasattr(robot, "move_to_zero_position"):
                    robot.move_to_zero_position(duration_s=5.0)
                if teleop is not None and teleop.is_connected and hasattr(teleop, "move_to_zero_position"):
                    teleop.move_to_zero_position(duration_s=5.0)
        except Exception as exc:
            logging.warning("Failed to move Panthera devices to zero position: %s", exc)

        try:
            if hasattr(robot, "disconnect"):
                robot.disconnect()
        except Exception as exc:
            logging.warning("Failed to disconnect robot cleanly: %s", exc)
        try:
            if teleop and hasattr(teleop, "disconnect"):
                teleop.disconnect()
        except Exception as exc:
            logging.warning("Failed to disconnect teleoperator cleanly: %s", exc)

        if listener is not None:
            listener.stop()
        control.close()

        if cfg.display_data:
            shutdown_visualization(cfg.display_mode)

        if cfg.dataset.push_to_hub:
            if dataset and dataset.num_episodes > 0:
                dataset.push_to_hub(tags=cfg.dataset.tags, private=cfg.dataset.private)
            else:
                logging.warning("No episodes saved — skipping push to hub")

        log_say("Exiting", cfg.play_sounds)
    return dataset


def main():
    register_third_party_plugins()
    record()


if __name__ == "__main__":
    main()
