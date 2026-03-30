# tennis_ball_follower

LIMO 网球跟随节点（ROS1）。

## 功能
- 订阅 YOLO 检测框
- 选择 `sports ball`
- 控制小车朝球前进
- 丢失目标时原地搜索
- 接近后停车
- 实时发布调试文本

---

## 依赖
- ROS1
- limo_base
- darknet_ros_msgs
- geometry_msgs
- sensor_msgs
- std_msgs
- rospy

---

## 目录放置
建议放到：

~/agilex_ws/src/tennis_ball_follower

然后编译：

```bash
cd ~/agilex_ws
catkin_make
source devel/setup.bash