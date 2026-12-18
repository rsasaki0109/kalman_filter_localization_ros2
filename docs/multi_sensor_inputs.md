# Multiple pose/Twist inputs and full odometry fusion

The estimator can fuse any number of independently configured
`geometry_msgs/PoseWithCovarianceStamped` and
`geometry_msgs/TwistWithCovarianceStamped` streams, and can optionally fuse
orientation and linear velocity from a `nav_msgs/Odometry` input. Every stream
uses its own message covariance, its own NIS gate and an optional covariance
scale, and is reported under its own measurement-quality source.

The per-message contracts are unchanged and documented in
[pose measurements](pose_measurements.md) and [Twist measurements](twist_measurements.md).

## Named pose and Twist inputs

```yaml
ekf_localization:
  ros__parameters:
    pose_measurement_input_names: [ndt, camera]
    pose_measurement_inputs:
      ndt:
        topic: /localization/ndt_pose_with_covariance
        max_nis: 16.812          # 6-DoF chi-square 99%; 0 disables gating
      camera:
        topic: /localization/vpr_pose_with_covariance
        max_nis: 16.812
        covariance_scale: 4.0    # inflate this source's reported covariance
    twist_measurement_input_names: [wheel, radar]
    twist_measurement_inputs:
      wheel:
        topic: /vehicle/twist_with_covariance
        linear_axes: [x]         # forward speed only
        max_nis: 6.635
      radar:
        topic: /sensing/radar/ego_twist
        linear_axes: ["x", "y"]
        max_nis: 9.210
```

| Parameter | Default | Meaning |
|---|---|---|
| `pose_measurement_input_names` | `[]` | Names of additional pose inputs (`[A-Za-z0-9_]`, unique, at most 16). |
| `pose_measurement_inputs.<name>.topic` | required | `PoseWithCovarianceStamped` topic. |
| `pose_measurement_inputs.<name>.max_nis` | `0.0` | 6-dimensional NIS gate; `0` disables it. |
| `pose_measurement_inputs.<name>.covariance_scale` | `1.0` | Positive multiplier applied to the message covariance. |
| `twist_measurement_input_names` | `[]` | Names of additional Twist inputs (same rules). |
| `twist_measurement_inputs.<name>.topic` | required | `TwistWithCovarianceStamped` topic. |
| `twist_measurement_inputs.<name>.linear_axes` | `["x", "y", "z"]` | Observed source-frame linear axes. |
| `twist_measurement_inputs.<name>.max_nis` | `0.0` | NIS gate with one degree of freedom per selected axis. |
| `twist_measurement_inputs.<name>.covariance_scale` | `1.0` | Positive multiplier applied to the selected covariance. |

The legacy `pose_measurement_topic` / `twist_measurement_topic` parameters still
work and can be combined with named inputs. All configured topics must be
distinct; a topic listed twice would fuse every message twice and is rejected at
startup, as are missing topics, invalid names and non-positive scales.

Each named input gets its own replay source ID (pose: `32 + index`, Twist:
`48 + index`), so two sensors that publish at the **same** timestamp are both
fused rather than discarded as duplicates. The typed measurement-quality and
replay-timing topics report them as `pose_6d/<name>` and `twist_linear/<name>`.
The legacy inputs keep `source_id` 8 (`pose_6d`) and 9 (`twist_linear`).

The pose freshness watchdog (`pose_measurement_timeout_sec`) covers all pose
inputs together: `pose_available` is true while any of them delivered an
accepted pose recently. Per-input freshness/quarantine is not implemented.

### Independence

The Kalman update assumes every stream is an independent observation. Fusing
two sources that are derived from each other (for example a LiDAR odometry pose
and an NDT pose seeded by it, or a Twist that already integrates the same IMU)
double-counts information and makes the estimate overconfident. Use
`covariance_scale` to de-weight such sources, or fuse only one of them.

## Odometry orientation and velocity

The `nav_msgs/Odometry` input (`use_odom: true`) historically fused position
only. Two options extend it:

```yaml
use_odom: true
odom_input_mode: absolute       # required for orientation fusion
odom_fuse_orientation: true     # joint 6-DoF pose update instead of position-only
max_odom_pose_nis: 16.812
var_odom_rpy: 0.01              # rad^2 fallback when the 6x6 covariance is unusable
odom_fuse_linear_velocity: true # body linear velocity from Odometry.twist
odom_twist_linear_axes: ["x", "y", "z"]
max_odom_twist_nis: 11.345
var_odom_linear_velocity: 0.01  # (m/s)^2 fallback for the linear twist block
```

- **Orientation** (`odom_fuse_orientation`, absolute mode only). The full
  `Odometry.pose.covariance` is used when finite and positive definite;
  otherwise the diagonal `var_odom_xyz`/`var_odom_rpy` fallback is used, matching
  the position-only fallback. As in the position-only absolute mode, the pose
  must already be expressed in `reference_frame_id`. Reported as
  `odometry_pose_6d` (`source_id` 10). Relative mode rejects this option at
  startup: a relative odometry pose is not an absolute attitude observation.
- **Linear velocity** (`odom_fuse_linear_velocity`, both modes). Following the
  ROS convention, `Odometry.twist` is expressed in `child_frame_id` (the robot
  frame when empty); an offset/rotated child frame is transported through TF
  exactly like a Twist input. The linear 3×3 block falls back to
  `var_odom_linear_velocity` when unknown. Reported as `odometry_twist_linear`
  (`source_id` 11). In relative mode, the displacement and the velocity often
  come from the same wheel encoders; consider de-weighting one of them.

Both options default to `false`, so existing configurations are unchanged.

## Verification

`test_multi_input_ros` launches the node with two named pose inputs at identical
timestamps (one with `covariance_scale`) and a forward-only named Twist input,
and checks that all three are fused independently with distinct source IDs and
that the scaled source reports a smaller NIS. It also checks that absolute
odometry recovers a yaw offset only when `odom_fuse_orientation` is enabled,
that unknown odometry twist covariance uses the fallback, and that invalid
input configurations refuse to start.
