"""grSim through TeamControl: vision input, command output and robot/ball placement.

Needs the TeamControl package, so it is not imported by ``ssl_strategy_api.adapters`` and
rSoccer users never load it. Import it explicitly: ``from ssl_strategy_api.adapters.grsim
import GrSimConnection``.
"""

import math
import socket
import time
from typing import Any, Optional, Sequence, Tuple

from TeamControl.network.proto2 import grSim_Packet_pb2, grSim_Replacement_pb2
from TeamControl.network.ssl_sockets import Vision, grSimSender
from TeamControl.SSL.vision.field import GeometryData
from TeamControl.SSL.vision.frame import Frame

from ssl_strategy_api import WorldState
from ssl_strategy_api.adapters.team_control import (
    FrameVelocityEstimator,
    field_geometry_from_team_control,
    to_team_control_commands,
    world_state_from_team_control_frame,
)
from ssl_strategy_api.helpers.exercise4_rules import (
    GOALKEEPER_CONFIG, INTERCEPTOR_CONFIG, PASSER_CONFIG, STRIKER_CONFIG, Layout,
)

CONFIGS = (PASSER_CONFIG, STRIKER_CONFIG, GOALKEEPER_CONFIG, INTERCEPTOR_CONFIG)
MAX_ROBOT_ID = 16                      # robots 0..15 exist in grSim; unused ones are switched off
SETTLE_TOLERANCE_M = 0.05


class GrSimConnection:
    """Vision input, command output and robot/ball placement for one grSim instance."""

    def __init__(self, command_port: int = 20011, vision_port: int = 10020,
                 camera_count: int = 4, address: str = "127.0.0.1") -> None:
        if camera_count < 1:
            raise ValueError("camera_count must be positive")
        self.camera_count = camera_count
        self.vision = Vision(port=vision_port)
        self.senders = {False: grSimSender(ip=address, port=command_port, is_yellow=False),
                        True: grSimSender(ip=address, port=command_port, is_yellow=True)}
        self.estimator = FrameVelocityEstimator()
        self._geometry = None
        self._frame = None
        self._frame_number: Optional[int] = None
        self._frame_time = 0.0
        self._last_processed: Optional[int] = None

    def close(self) -> None:
        self.vision.sock.close()
        for sender in self.senders.values():
            sender.sock.close()

    # ------------------------------------------------------------------ vision
    def read_state(self, timeout_seconds: float = 0.5) -> Optional[Tuple[WorldState, float]]:
        """Return the next complete (state, capture time in s), with velocities estimated."""
        deadline = time.monotonic() + timeout_seconds
        while time.monotonic() < deadline:
            self.vision.sock.settimeout(0.1)
            try:
                data, _ = self.vision.sock.recvfrom(6000)
            except socket.timeout:
                continue
            packet = self.vision.decoder.FromString(data)
            if packet.HasField("geometry"):
                self._geometry = GeometryData.from_proto(packet.geometry)
            if not packet.HasField("detection"):
                continue
            detection = packet.detection
            if self._frame_number is None or detection.frame_number > self._frame_number:
                self._frame_number = detection.frame_number
                self._frame_time = float(detection.t_capture)
                self._frame = Frame.from_proto(detection, self.camera_count)
            elif detection.frame_number == self._frame_number:
                self._frame.update(detection)
            else:
                continue
            if (self._geometry is None or not self._frame.is_completed
                    or self._last_processed == self._frame.frame_number):
                continue
            self._last_processed = self._frame.frame_number
            field = field_geometry_from_team_control(self._geometry.field)
            state = world_state_from_team_control_frame(self._frame, field,
                                                        timestamp_seconds=self._frame_time)
            return self.estimator.update(state), self._frame_time
        return None

    # --------------------------------------------------------------- placement
    def place(self, robots: Sequence[Tuple[bool, int, float, float, float]],
              ball: Tuple[float, float]) -> None:
        """Teleport robots ``(is_yellow, id, x_m, y_m, heading_deg)`` and the ball (at rest).

        Every other robot id is switched off so that only the exercise's robots are on the field.
        """
        replacement = grSim_Replacement_pb2.grSim_Replacement()
        replacement.ball.x, replacement.ball.y = ball
        replacement.ball.vx = replacement.ball.vy = 0.0
        wanted = {(yellow, robot_id): (x, y, heading) for yellow, robot_id, x, y, heading in robots}
        for yellow in (False, True):
            for robot_id in range(MAX_ROBOT_ID):
                message = replacement.robots.add()
                message.id, message.yellowteam = robot_id, yellow
                if (yellow, robot_id) in wanted:
                    message.x, message.y, message.dir = wanted[(yellow, robot_id)]
                    message.turnon = True
                else:
                    message.x, message.y, message.dir = -4.0 + 0.4 * robot_id, (-4.0 if yellow else 4.0), 0.0
                    message.turnon = False
        packet = grSim_Packet_pb2.grSim_Packet()
        packet.replacement.CopyFrom(replacement)
        sender = self.senders[False]
        sender.sock.sendto(packet.SerializeToString(), sender.destination)
        self.estimator.reset()           # positions jump, so the next velocities would be wrong

    def place_ball(self, ball: Tuple[float, float]) -> None:
        """Teleport only the ball (at rest); the robots are not touched and keep moving."""
        replacement = grSim_Replacement_pb2.grSim_Replacement()
        replacement.ball.x, replacement.ball.y = ball
        replacement.ball.vx = replacement.ball.vy = 0.0
        packet = grSim_Packet_pb2.grSim_Packet()
        packet.replacement.CopyFrom(replacement)
        sender = self.senders[False]
        sender.sock.sendto(packet.SerializeToString(), sender.destination)

    @staticmethod
    def ball_is_at(state: WorldState, point: Tuple[float, float]) -> bool:
        """True if vision shows the ball at ``point`` (frames from before a teleport do not)."""
        return state.ball is not None and math.hypot(state.ball.x_m - point[0],
                                                     state.ball.y_m - point[1]) < SETTLE_TOLERANCE_M

    def place_layout(self, layout: Layout) -> None:
        self.place([(False, 0, *layout.passer, Layout.PASSER_HEADING),
                    (False, 1, *layout.striker, Layout.STRIKER_HEADING),
                    (True, 0, *layout.goalkeeper, Layout.GOALKEEPER_HEADING),
                    (True, 1, *layout.interceptor, Layout.INTERCEPTOR_HEADING)], layout.ball)

    def settle(self, ball: Tuple[float, float], timeout_seconds: float = 1.5) -> Optional[float]:
        """Wait until vision shows the ball at ``ball`` (frames sent before the teleport are stale).

        Returns the capture time of that frame, or None if it never showed up.
        """
        deadline = time.monotonic() + timeout_seconds
        while time.monotonic() < deadline:
            result = self.read_state(0.2)
            if result is None:
                continue
            state, now = result
            if state.ball is not None and math.hypot(state.ball.x_m - ball[0],
                                                     state.ball.y_m - ball[1]) < SETTLE_TOLERANCE_M:
                self.estimator.reset()   # the next frame starts a fresh velocity estimate
                return now
        return None

    # ---------------------------------------------------------------- commands
    def send_intents(self, state: WorldState, strategies: Sequence[Any],
                     seen: Optional[WorldState] = None) -> None:
        """Ask every strategy for its intents and send them to grSim as robot commands.

        ``seen`` is the state given to the strategies' ``decide`` (a noisy copy of ``state``);
        by default it is ``state``. ``state`` is always used to turn the intents into robot
        commands, so noise in the headings does not make the robots drive in a wrong direction.
        """
        for strategy, config in zip(strategies, CONFIGS):
            intents = strategy.decide(state if seen is None else seen, config)
            sender = self.senders[config.team.value == "yellow"]
            for command in to_team_control_commands(state, config, intents):
                sender.GSC.kick_speed_x = intents[command.robot_id].kick_speed_mps
                sender.send_command(command)

    def stop_robots(self) -> None:
        from TeamControl.network.robot_command import RobotCommand
        for config in CONFIGS:
            sender = self.senders[config.team.value == "yellow"]
            for robot_id in config.controlled_robot_ids:
                sender.send_command(RobotCommand(robot_id=robot_id))
