# Copyright (c) 2026, Ryohei Sasaki
# All rights reserved.
#
# Software License Agreement (BSD License 2.0)
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
#  * Redistributions of source code must retain the above copyright notice,
#    this list of conditions and the following disclaimer.
#  * Redistributions in binary form must reproduce the above copyright notice,
#    this list of conditions and the following disclaimer in the documentation
#    and/or other materials provided with the distribution.
#  * Neither the name of the copyright holder nor the names of its contributors
#    may be used to endorse or promote products derived from this software
#    without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
# ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE
# LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
# CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
# SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
# INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
# CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
# ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
# POSSIBILITY OF SUCH DAMAGE.


"""Validate named multi-input pose/Twist fusion and full odometry fusion."""

from copy import deepcopy
from pathlib import Path
import signal
import subprocess
import time

from ament_index_python.packages import get_package_prefix
from geometry_msgs.msg import PoseStamped
from geometry_msgs.msg import PoseWithCovarianceStamped
from geometry_msgs.msg import TwistWithCovarianceStamped
from kalman_filter_localization_msgs.msg import EstimatorStatus
from kalman_filter_localization_msgs.msg import MeasurementQuality
from nav_msgs.msg import Odometry
import numpy as np
import pytest
import rclpy
from rclpy.context import Context
from rclpy.executors import SingleThreadedExecutor
from rclpy.qos import qos_profile_sensor_data
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import Imu
from test_state_output_ros import assign_quaternion
from test_state_output_ros import quaternion
from test_state_output_ros import rotation
from test_state_output_ros import stamp

NODE = 'multi_input_test'
BASE_PARAMETERS = {
    'reference_frame_id': 'map', 'robot_frame_id': 'base_link',
    'output_publish_mode': 'imu', 'output_stamp_source': 'imu',
    'input_qos_depth': 500, 'output_qos_depth': 500,
    'enable_measurement_replay': True, 'measurement_history_duration_sec': 2.0,
    'max_future_measurement_wait_sec': 0.1,
    'use_gnss': False, 'use_odom': False, 'use_flat_ground': False,
    'use_imu_orientation': False, 'propagation_model': 'fast',
    'use_sim_time': True,
}


def executable():
    return str(Path(get_package_prefix('kalman_filter_localization')) /
               'lib/kalman_filter_localization/ekf_localization_node')


def command_for(parameters):
    command = [executable(), '--ros-args', '-r', '__node:=' + NODE]
    for key, value in parameters.items():
        if isinstance(value, (list, tuple)):
            text = '[' + ','.join(str(item) for item in value) + ']'
        elif isinstance(value, bool):
            text = str(value).lower()
        else:
            text = str(value)
        command.extend(['-p', '{}:={}'.format(key, text)])
    return command


def run_fixture(parameters, tmp_path, publish_measurements):
    """Start the node, stream 1.5 s of stationary IMU and call the publisher hook."""
    context = Context()
    rclpy.init(context=context)
    node = rclpy.create_node('multi_input_fixture', context=context)
    executor = SingleThreadedExecutor(context=context)
    executor.add_node(node)
    odometry, quality, status = [], [], []
    subscriptions = [
        node.create_subscription(Odometry, '/{}/current_odometry'.format(NODE),
                                 odometry.append, 500),
        node.create_subscription(MeasurementQuality,
                                 '/{}/debug/measurement_quality_typed'.format(NODE),
                                 quality.append, 500),
        node.create_subscription(EstimatorStatus, '/{}/status'.format(NODE),
                                 status.append, 500),
    ]
    initial_pub = node.create_publisher(PoseStamped, '/{}/initial_pose'.format(NODE), 10)
    imu_pub = node.create_publisher(Imu, '/{}/imu'.format(NODE), qos_profile_sensor_data)
    clock_pub = node.create_publisher(Clock, '/clock', 10)
    publishers = {
        'pose_a': node.create_publisher(PoseWithCovarianceStamped, '/pose_a', 100),
        'pose_b': node.create_publisher(PoseWithCovarianceStamped, '/pose_b', 100),
        'twist_a': node.create_publisher(TwistWithCovarianceStamped, '/twist_a', 100),
        'odom': node.create_publisher(Odometry, '/odom_in', 100),
    }
    log_path = tmp_path / 'node.log'

    def spin(seconds):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            executor.spin_once(timeout_sec=0.005)

    try:
        with log_path.open('w') as log:
            process = subprocess.Popen(
                command_for(parameters), stdout=log, stderr=subprocess.STDOUT)
            try:
                deadline = time.monotonic() + 12
                while (initial_pub.get_subscription_count() == 0 or
                       imu_pub.get_subscription_count() == 0) and time.monotonic() < deadline:
                    assert process.poll() is None, log_path.read_text()
                    spin(0.05)
                spin(0.3)
                clock = Clock()
                stamp(clock.clock, 100_000_000_000)
                clock_pub.publish(clock)
                spin(0.1)
                initial = PoseStamped()
                initial.header.frame_id = 'map'
                stamp(initial.header.stamp, 100_000_000_000)
                initial.pose.orientation.w = 1.0
                initial_pub.publish(initial)
                spin(0.1)
                for index in range(151):
                    now = 100_000_000_000 + index * 10_000_000
                    stamp(clock.clock, now)
                    clock_pub.publish(clock)
                    imu = Imu()
                    imu.header.frame_id = 'base_link'
                    stamp(imu.header.stamp, now)
                    imu.orientation_covariance[0] = -1.0
                    imu.linear_acceleration.z = 9.80665
                    imu_pub.publish(imu)
                    if index == 0:
                        deadline = time.monotonic() + 5.0
                        while not odometry and time.monotonic() < deadline:
                            spin(0.05)
                            if not odometry:
                                imu_pub.publish(imu)
                        assert odometry, log_path.read_text()
                    else:
                        spin(0.01)
                    if index % 10 == 0 and index <= 140:
                        publish_measurements(publishers, now)
                    spin(0.01)
                spin(0.4)
                assert process.poll() is None, log_path.read_text()
                assert subscriptions
                return odometry, quality, status, log_path.read_text()
            finally:
                process.send_signal(signal.SIGINT)
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5)
    finally:
        executor.shutdown()
        node.destroy_node()
        context.shutdown()


def yaw_of(message):
    q = message.pose.pose.orientation
    r = rotation([q.x, q.y, q.z, q.w])
    return float(np.arctan2(r[1, 0], r[0, 0]))


def test_named_pose_and_twist_inputs_fuse_independently(tmp_path):
    """Two pose sources at identical stamps must both be fused, not deduplicated."""
    truth_q = quaternion([0, 0, 1], 0.25)
    truth_p = np.array([1.0, -0.5, 0.0])
    parameters = dict(BASE_PARAMETERS)
    parameters.update({
        'pose_measurement_input_names': ['ndt', 'camera'],
        'pose_measurement_inputs.ndt.topic': '/pose_a',
        'pose_measurement_inputs.ndt.max_nis': 1000.0,
        'pose_measurement_inputs.camera.topic': '/pose_b',
        'pose_measurement_inputs.camera.covariance_scale': 4.0,
        'twist_measurement_input_names': ['wheel'],
        'twist_measurement_inputs.wheel.topic': '/twist_a',
        'twist_measurement_inputs.wheel.linear_axes': ['x'],
    })
    pose = PoseWithCovarianceStamped()
    pose.header.frame_id = 'map'
    pose.pose.pose.position.x = float(truth_p[0])
    pose.pose.pose.position.y = float(truth_p[1])
    assign_quaternion(pose.pose.pose.orientation, truth_q)
    pose.pose.covariance = np.diag([0.01, 0.01, 0.01, 0.001, 0.001, 0.001]).ravel().tolist()
    twist = TwistWithCovarianceStamped()
    twist.header.frame_id = 'base_link'
    twist.twist.covariance = np.diag([0.01, 1, 1, 1, 1, 1]).ravel().tolist()

    def publish(publishers, now):
        for key in ('pose_a', 'pose_b'):
            sample = deepcopy(pose)
            stamp(sample.header.stamp, now)
            publishers[key].publish(sample)
        sample = deepcopy(twist)
        stamp(sample.header.stamp, now)
        publishers['twist_a'].publish(sample)

    odometry, quality, status, log = run_fixture(parameters, tmp_path, publish)
    by_source = {}
    for message in quality:
        by_source.setdefault(message.source, []).append(message)
    ndt = [m for m in by_source.get('pose_6d/ndt', []) if m.accepted]
    camera = [m for m in by_source.get('pose_6d/camera', []) if m.accepted]
    wheel = [m for m in by_source.get('twist_linear/wheel', []) if m.accepted]
    assert len(ndt) == 15, (sorted(by_source), log)
    assert len(camera) == 15, (sorted(by_source), log)
    assert len(wheel) == 15, (sorted(by_source), log)
    assert len({m.source_id for m in ndt + camera + wheel}) == 3
    # The scaled source has a larger innovation covariance for the same residual.
    assert camera[0].raw_nis < ndt[0].raw_nis
    assert 'duplicate' not in log
    result = odometry[-1]
    actual_p = result.pose.pose.position
    assert np.linalg.norm(np.array([actual_p.x, actual_p.y, actual_p.z]) - truth_p) < 0.05
    assert abs(yaw_of(result) - 0.25) < 0.01
    assert status[-1].pose_input_enabled and status[-1].pose_available
    assert status[-1].received_pose_measurements == 30
    assert status[-1].received_twist_measurements == 15


def make_odometry(truth_p, truth_q, covariance):
    message = Odometry()
    message.header.frame_id = 'map'
    message.child_frame_id = 'base_link'
    message.pose.pose.position.x = float(truth_p[0])
    message.pose.pose.position.y = float(truth_p[1])
    message.pose.pose.position.z = float(truth_p[2])
    assign_quaternion(message.pose.pose.orientation, truth_q)
    message.pose.covariance = covariance
    # Unknown twist covariance exercises the var_odom_linear_velocity fallback.
    message.twist.covariance = [0.0] * 36
    return message


@pytest.mark.parametrize('fuse_orientation', [False, True])
def test_absolute_odometry_orientation_and_velocity(tmp_path, fuse_orientation):
    """Yaw is unobservable from position-only odometry while stationary."""
    truth_q = quaternion([0, 0, 1], 0.3)
    truth_p = np.array([0.5, 0.2, 0.0])
    parameters = dict(BASE_PARAMETERS)
    parameters.update({
        'use_odom': True, 'odom_topic': '/odom_in', 'odom_input_mode': 'absolute',
        'odom_fuse_orientation': fuse_orientation, 'odom_fuse_linear_velocity': True,
    })
    covariance = np.diag([0.01, 0.01, 0.01, 0.001, 0.001, 0.001]).ravel().tolist()
    odom = make_odometry(truth_p, truth_q, covariance)

    def publish(publishers, now):
        sample = deepcopy(odom)
        stamp(sample.header.stamp, now)
        publishers['odom'].publish(sample)

    odometry, quality, _, log = run_fixture(parameters, tmp_path, publish)
    sources = {m.source for m in quality if m.accepted}
    assert 'odometry_twist_linear' in sources, (sources, log)
    result = odometry[-1]
    actual_p = result.pose.pose.position
    assert np.linalg.norm(np.array([actual_p.x, actual_p.y, actual_p.z]) - truth_p) < 0.05
    if fuse_orientation:
        accepted = [m for m in quality if m.source == 'odometry_pose_6d' and m.accepted]
        assert len(accepted) == 15, (sources, log)
        assert abs(yaw_of(result) - 0.3) < 0.01
    else:
        assert 'odometry_pose_6d' not in sources
        assert abs(yaw_of(result)) < 0.01
    body_velocity = result.twist.twist.linear
    assert np.linalg.norm([body_velocity.x, body_velocity.y, body_velocity.z]) < 0.05


@pytest.mark.parametrize('parameters', [
    {'odom_fuse_orientation': True, 'odom_input_mode': 'relative'},
    {'pose_measurement_input_names': ['a', 'a'],
     'pose_measurement_inputs.a.topic': '/pose_a'},
    {'pose_measurement_input_names': ['a'], 'pose_measurement_inputs.a.topic': '/pose_a',
     'pose_measurement_topic': '/pose_a'},
    {'pose_measurement_input_names': ['a']},
    {'twist_measurement_input_names': ['w'], 'twist_measurement_inputs.w.topic': '/w',
     'twist_measurement_inputs.w.linear_axes': ['q']},
    {'pose_measurement_input_names': ['a'], 'pose_measurement_inputs.a.topic': '/pose_a',
     'pose_measurement_inputs.a.covariance_scale': 0.0},
])
def test_invalid_input_configuration_rejects_startup(tmp_path, parameters):
    merged = dict(BASE_PARAMETERS)
    merged.update(parameters)
    result = subprocess.run(command_for(merged), capture_output=True, text=True, timeout=20)
    assert result.returncode != 0, result.stdout + result.stderr
