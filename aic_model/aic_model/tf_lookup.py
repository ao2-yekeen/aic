from geometry_msgs.msg import Pose
from rclpy.node import Node
from tf2_ros import Buffer, TransformListener
import rclpy.time
import rclpy.duration


class TFLookup:
    """
    Looks up TF frames during training (ground_truth:=true).
    Use this to get cable plug and port poses for data collection.
    Replace with your CV model output during evaluation.
    """

    def __init__(self, node: Node):
        self._tf_buffer   = Buffer()
        self._tf_listener = TransformListener(self._tf_buffer, node)
        self._node        = node

    def get_pose(self, target_frame: str, source_frame: str = "base_link") -> Pose | None:
        """
        Look up pose of target_frame relative to source_frame.
        Returns geometry_msgs/Pose or None if unavailable.
        """
        try:
            t = self._tf_buffer.lookup_transform(
                source_frame,
                target_frame,
                rclpy.time.Time(),
                timeout=rclpy.duration.Duration(seconds=1.0),
            )
            pose = Pose()
            pose.position.x    = t.transform.translation.x
            pose.position.y    = t.transform.translation.y
            pose.position.z    = t.transform.translation.z
            pose.orientation.x = t.transform.rotation.x
            pose.orientation.y = t.transform.rotation.y
            pose.orientation.z = t.transform.rotation.z
            pose.orientation.w = t.transform.rotation.w
            return pose
        except Exception as e:
            self._node.get_logger().warn(f"TF lookup failed for '{target_frame}': {e}")
            return None

    def get_plug_pose(self, cable_name: str, plug_name: str) -> Pose | None:
        """
        Get cable plug tip pose in base_link frame.

        Args:
            cable_name: e.g. 'cable_0', 'cable_1'
            plug_name:  e.g. 'sfp_tip', 'sc_tip', 'lc_plug'

        Frame pattern: <cable_name>/<plug_name>_link
        Examples:
            cable_0/sfp_tip_link
            cable_1/sc_tip_link
        """
        frame = f"{cable_name}/{plug_name}_link"
        pose  = self.get_pose(frame)
        if pose:
            self._node.get_logger().info(
                f"Plug pose [{frame}]: "
                f"x={pose.position.x:.3f} y={pose.position.y:.3f} z={pose.position.z:.3f}"
            )
        return pose

    def get_port_pose(self, target_module_name: str, port_name: str) -> Pose | None:
        """
        Get port entrance pose in base_link frame.

        Args:
            target_module_name: e.g. 'nic_card_mount_0', 'sc_port_0'
            port_name:          e.g. 'sfp_port_0', 'sc_port_base'

        Frame pattern: task_board/<target_module_name>/<port_name>_link_entrance
        Examples:
            task_board/nic_card_mount_0/sfp_port_0_link_entrance
            task_board/sc_port_0/sc_port_base_link_entrance
        """
        frame = f"task_board/{target_module_name}/{port_name}_link_entrance"
        pose  = self.get_pose(frame)
        if pose:
            self._node.get_logger().info(
                f"Port pose [{frame}]: "
                f"x={pose.position.x:.3f} y={pose.position.y:.3f} z={pose.position.z:.3f}"
            )
        return pose
