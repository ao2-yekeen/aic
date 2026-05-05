import numpy as np
from geometry_msgs.msg import Pose, Point, Quaternion
from rclpy.duration import Duration
from aic_model.policy import (
    Policy,
    GetObservationCallback,
    MoveRobotCallback,
    SendFeedbackCallback,
)
from aic_task_interfaces.msg import Task
from aic_model_interfaces.msg import Observation
from aic_control_interfaces.msg import JointMotionUpdate
from aic_model.tf_lookup import TFLookup

# Stiffness/damping profiles
STIFF_TRANSIT  = [200., 200., 200., 60., 60., 60.]
STIFF_APPROACH = [120., 120., 120., 50., 50., 50.]
STIFF_INSERT   = [ 60.,  60., 180., 30., 30., 30.]
DAMP_DEFAULT   = [ 50.,  50.,  50., 20., 20., 20.]

# Force limits
FORCE_LIMIT_N   = 15.0
TORQUE_LIMIT_NM = 2.0

# Timing
HOVER_Z      = 0.08
STEP_SEC     = 0.05
SETTLE_SECS  = 1.5   # seconds to hold a pose target
APPROACH_SECS = 2.0
INSERT_STROKE = 0.025


class MyPolicy(Policy):

    def __init__(self, parent_node):
        super().__init__(parent_node)
        self._tf = TFLookup(parent_node)
        self.get_logger().info("MyPolicy initialised")

    def insert_cable(
        self,
        task: Task,
        get_observation: GetObservationCallback,
        move_robot: MoveRobotCallback,
        send_feedback: SendFeedbackCallback,
    ) -> bool:
        self.get_logger().info(
            f"insert_cable | cable={task.cable_name} plug={task.plug_name} "
            f"port={task.port_name} module={task.target_module_name}"
        )

        send_feedback(f"Looking up port pose for {task.port_name}")
        port_pose = self._tf.get_port_pose(task.target_module_name, task.port_name)

        if port_pose is None:
            send_feedback(f"TF lookup failed for port: {task.target_module_name}/{task.port_name}")
            return False

        self.get_logger().info(
            f"Port: x={port_pose.position.x:.3f} "
            f"y={port_pose.position.y:.3f} "
            f"z={port_pose.position.z:.3f}"
        )

        success = self._run_insertion_sequence(
            port_pose, get_observation, move_robot, send_feedback
        )

        send_feedback("Success!" if success else "Insertion failed")
        return success

    def _hold_pose(
        self,
        move_robot: MoveRobotCallback,
        get_observation: GetObservationCallback,
        pose: Pose,
        duration_sec: float,
        stiffness: list,
        label: str = "",
    ) -> None:
        """
        Send a pose target repeatedly for duration_sec of sim time.
        Mirrors WaveArm's while-loop pattern so sim time actually advances.
        """
        start = self.time_now()
        timeout = Duration(seconds=duration_sec)
        if label:
            self.get_logger().info(f"Holding pose: {label}")
        while (self.time_now() - start) < timeout:
            self.sleep_for(STEP_SEC)
            get_observation()   # consume observation to advance sim time
            self.set_pose_target(
                move_robot, pose, stiffness=stiffness, damping=DAMP_DEFAULT
            )

    def _run_insertion_sequence(
        self,
        port_pose: Pose,
        get_observation: GetObservationCallback,
        move_robot: MoveRobotCallback,
        send_feedback: SendFeedbackCallback,
    ) -> bool:

        hover_port = self._offset_pose(port_pose, dz=HOVER_Z)
        pre_insert = self._offset_pose(port_pose, dz=0.015)

        # 1. Move above port
        send_feedback("Moving above port")
        self._hold_pose(move_robot, get_observation, hover_port, SETTLE_SECS, STIFF_TRANSIT, "hover")

        # 2. Pre-insert approach
        send_feedback("Pre-insert approach")
        self._hold_pose(move_robot, get_observation, pre_insert, APPROACH_SECS, STIFF_APPROACH, "pre-insert")

        # 3. Force-guided insertion
        send_feedback("Inserting")
        success = self._force_guided_insert(port_pose, get_observation, move_robot, send_feedback)

        # 4. Retract on success
        if success:
            send_feedback("Inserted — retracting")
            self._hold_pose(move_robot, get_observation, hover_port, SETTLE_SECS, STIFF_TRANSIT, "retract")

        return success

    def _force_guided_insert(
        self,
        port_pose: Pose,
        get_observation: GetObservationCallback,
        move_robot: MoveRobotCallback,
        send_feedback: SendFeedbackCallback,
    ) -> bool:
        target_z  = port_pose.position.z
        current_z = port_pose.position.z + 0.015
        step_size = 0.001
        max_steps = int(INSERT_STROKE / step_size) + 20

        for step in range(max_steps):
            self.sleep_for(STEP_SEC)
            obs = get_observation()
            fz  = self._get_fz(obs)
            tz  = self._get_tz(obs)

            if abs(fz) > FORCE_LIMIT_N or abs(tz) > TORQUE_LIMIT_NM:
                send_feedback(f"Force limit exceeded: Fz={fz:.1f}N Tz={tz:.2f}Nm")
                return False

            if current_z <= target_z and fz > 2.0:
                send_feedback(f"Connector seated at step {step} | Fz={fz:.2f}N")
                return True

            current_z = max(current_z - step_size, target_z)
            p = Pose()
            p.position = Point(
                x=port_pose.position.x,
                y=port_pose.position.y,
                z=current_z,
            )
            p.orientation = port_pose.orientation
            self.set_pose_target(move_robot, p, stiffness=STIFF_INSERT, damping=DAMP_DEFAULT)

        return False

    @staticmethod
    def _offset_pose(pose: Pose, dx=0.0, dy=0.0, dz=0.0) -> Pose:
        p = Pose()
        p.position.x = pose.position.x + dx
        p.position.y = pose.position.y + dy
        p.position.z = pose.position.z + dz
        p.orientation = pose.orientation
        return p

    def _set_gripper(self, move_robot: MoveRobotCallback, width: float) -> None:
        jmu = JointMotionUpdate()
        jmu.target_state.positions  = [0.0] * 6 + [width]
        jmu.target_state.velocities = [0.0] * 7
        try:
            move_robot(joint_motion_update=jmu)
        except Exception as e:
            self.get_logger().warn(f"Gripper command failed: {e}")

    @staticmethod
    def _get_fz(obs: Observation) -> float:
        try:
            return obs.wrist_wrench.wrench.force.z
        except AttributeError:
            return 0.0

    @staticmethod
    def _get_tz(obs: Observation) -> float:
        try:
            return obs.wrist_wrench.wrench.torque.z
        except AttributeError:
            return 0.0

    def _check_forces(
        self,
        get_observation: GetObservationCallback,
        send_feedback: SendFeedbackCallback,
    ) -> bool:
        obs = get_observation()
        fz  = self._get_fz(obs)
        if abs(fz) > FORCE_LIMIT_N:
            send_feedback(f"Pre-contact force too high: {fz:.1f}N")
            return False
        return True