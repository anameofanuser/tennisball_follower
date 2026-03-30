#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import math
import rospy
from geometry_msgs.msg import Twist
from std_msgs.msg import String
from sensor_msgs.msg import CameraInfo
from darknet_ros_msgs.msg import BoundingBoxes


class TennisBallFollower:
    def __init__(self):
        rospy.init_node("tennis_ball_follower", anonymous=False)

        # ===== Topics =====
        self.bbox_topic = rospy.get_param("~bbox_topic", "/darknet_ros/bounding_boxes")
        self.cmd_vel_topic = rospy.get_param("~cmd_vel_topic", "/cmd_vel")
        self.camera_info_topic = rospy.get_param("~camera_info_topic", "/camera/rgb/camera_info")
        self.debug_topic = rospy.get_param("~debug_topic", "/tennis_ball_follower/debug_text")

        # ===== Detection settings =====
        self.target_class = rospy.get_param("~target_class", "sports ball")
        self.class_aliases = rospy.get_param("~class_aliases", ["sports ball", "sportsball", "tennis_ball", "ball"])
        self.prob_threshold = float(rospy.get_param("~prob_threshold", 0.50))

        # ===== Image size fallback =====
        self.image_width = int(rospy.get_param("~image_width", 640))
        self.image_height = int(rospy.get_param("~image_height", 480))
        self.got_camera_info = False

        # ===== Control params =====
        self.kp_ang = float(rospy.get_param("~kp_ang", 1.2))
        self.kp_lin = float(rospy.get_param("~kp_lin", 0.25))
        self.max_linear = float(rospy.get_param("~max_linear", 0.18))
        self.max_angular = float(rospy.get_param("~max_angular", 0.8))

        self.center_tolerance = float(rospy.get_param("~center_tolerance", 0.10))
        self.target_area_ratio = float(rospy.get_param("~target_area_ratio", 0.06))
        self.search_angular = float(rospy.get_param("~search_angular", 0.25))
        self.search_linear = float(rospy.get_param("~search_linear", 0.0))
        self.stop_distance_area_ratio = float(rospy.get_param("~stop_distance_area_ratio", 0.08))

        # ===== Filtering / target-lost =====
        self.error_filter_alpha = float(rospy.get_param("~error_filter_alpha", 0.30))
        self.lost_timeout = float(rospy.get_param("~lost_timeout", 0.8))
        self.cmd_rate_hz = float(rospy.get_param("~cmd_rate_hz", 10.0))

        # ===== State =====
        self.last_detection_time = rospy.Time(0)
        self.filtered_error = 0.0
        self.latest_target = None
        self.state = "SEARCH"

        # ===== Publishers / Subscribers =====
        self.cmd_pub = rospy.Publisher(self.cmd_vel_topic, Twist, queue_size=10)
        self.debug_pub = rospy.Publisher(self.debug_topic, String, queue_size=10)

        rospy.Subscriber(self.bbox_topic, BoundingBoxes, self.bbox_callback, queue_size=1)
        rospy.Subscriber(self.camera_info_topic, CameraInfo, self.camera_info_callback, queue_size=1)

        self.timer = rospy.Timer(rospy.Duration(1.0 / self.cmd_rate_hz), self.control_loop)

        rospy.loginfo("tennis_ball_follower started")
        rospy.loginfo("bbox_topic=%s", self.bbox_topic)
        rospy.loginfo("cmd_vel_topic=%s", self.cmd_vel_topic)
        rospy.loginfo("target_class=%s", self.target_class)

    def camera_info_callback(self, msg):
        if msg.width > 0 and msg.height > 0:
            self.image_width = msg.width
            self.image_height = msg.height
            if not self.got_camera_info:
                rospy.loginfo("CameraInfo received: width=%d height=%d", self.image_width, self.image_height)
            self.got_camera_info = True

    def clamp(self, x, lo, hi):
        return max(lo, min(hi, x))

    def publish_cmd(self, linear_x, angular_z):
        msg = Twist()
        msg.linear.x = linear_x
        msg.angular.z = angular_z
        self.cmd_pub.publish(msg)

    def publish_debug(self, text):
        self.debug_pub.publish(String(data=text))
        rospy.loginfo_throttle(0.5, text)

    def normalize_class_name(self, name):
        return str(name).strip().lower()

    def match_target_class(self, class_name):
        class_name = self.normalize_class_name(class_name)
        all_names = [self.normalize_class_name(self.target_class)] + [self.normalize_class_name(x) for x in self.class_aliases]
        return class_name in all_names

    def pick_best_target(self, boxes_msg):
        """
        Select best sports ball candidate.
        Score = area priority + confidence + center preference
        """
        best = None
        best_score = -1.0
        img_cx = self.image_width / 2.0

        for box in boxes_msg.bounding_boxes:
            cls_name = getattr(box, "Class", "")
            prob = float(getattr(box, "probability", 0.0))

            if not self.match_target_class(cls_name):
                continue
            if prob < self.prob_threshold:
                continue

            xmin = int(box.xmin)
            xmax = int(box.xmax)
            ymin = int(box.ymin)
            ymax = int(box.ymax)

            w = max(0, xmax - xmin)
            h = max(0, ymax - ymin)
            area = float(w * h)
            if area <= 1.0:
                continue

            cx = (xmin + xmax) / 2.0
            center_bonus = 1.0 - abs(cx - img_cx) / max(1.0, img_cx)

            # Area dominates, confidence assists, center helps
            score = area + prob * 2000.0 + center_bonus * 500.0

            if score > best_score:
                best_score = score
                best = {
                    "class_name": cls_name,
                    "prob": prob,
                    "xmin": xmin,
                    "xmax": xmax,
                    "ymin": ymin,
                    "ymax": ymax,
                    "cx": cx,
                    "cy": (ymin + ymax) / 2.0,
                    "width": w,
                    "height": h,
                    "area": area
                }

        return best

    def bbox_callback(self, msg):
        target = self.pick_best_target(msg)
        self.latest_target = target

        if target is not None:
            self.last_detection_time = rospy.Time.now()

    def control_loop(self, _event):
        now = rospy.Time.now()
        linear_x = 0.0
        angular_z = 0.0

        img_w = float(self.image_width)
        img_h = float(self.image_height)
        img_cx = img_w / 2.0

        target_visible = (
            self.latest_target is not None and
            (now - self.last_detection_time).to_sec() <= self.lost_timeout
        )

        if target_visible:
            t = self.latest_target
            error_x = t["cx"] - img_cx
            error_x_norm = error_x / max(1.0, img_cx)

            # low-pass filter
            self.filtered_error = (1.0 - self.error_filter_alpha) * self.filtered_error + self.error_filter_alpha * error_x_norm

            area_ratio = t["area"] / max(1.0, img_w * img_h)

            # angular control
            angular_z = -self.kp_ang * self.filtered_error
            angular_z = self.clamp(angular_z, -self.max_angular, self.max_angular)

            # state machine
            if area_ratio >= self.stop_distance_area_ratio:
                self.state = "STOP"
                linear_x = 0.0
                angular_z = 0.0
            else:
                self.state = "TRACK"

                if abs(self.filtered_error) < self.center_tolerance:
                    # proportional forward speed by distance proxy
                    linear_x = self.kp_lin * (self.target_area_ratio - area_ratio)
                    linear_x = self.clamp(linear_x, 0.0, self.max_linear)
                else:
                    # not aligned yet, turn first
                    linear_x = 0.0

            debug_text = (
                f"[{self.state}] cls={t['class_name']} prob={t['prob']:.2f} "
                f"cx={t['cx']:.1f}/{img_cx:.1f} "
                f"err={error_x_norm:.3f} ferr={self.filtered_error:.3f} "
                f"area_ratio={area_ratio:.4f} "
                f"cmd=({linear_x:.3f}, {angular_z:.3f})"
            )
            self.publish_debug(debug_text)

        else:
            self.state = "SEARCH"
            linear_x = self.search_linear
            angular_z = self.search_angular

            debug_text = (
                f"[{self.state}] target lost "
                f"cmd=({linear_x:.3f}, {angular_z:.3f}) "
                f"img=({self.image_width}x{self.image_height})"
            )
            self.publish_debug(debug_text)

        self.publish_cmd(linear_x, angular_z)

    def stop(self):
        self.publish_cmd(0.0, 0.0)
        rospy.sleep(0.1)
        self.publish_cmd(0.0, 0.0)


if __name__ == "__main__":
    node = None
    try:
        node = TennisBallFollower()
        rospy.spin()
    except rospy.ROSInterruptException:
        pass
    finally:
        if node is not None:
            node.stop()