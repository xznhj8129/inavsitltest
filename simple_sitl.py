#!/usr/bin/env python3
from __future__ import annotations

import argparse
import math
import random
import time
from dataclasses import dataclass
from typing import List, Mapping, Optional, Sequence, Tuple

from lib import InavEnums, InavMSP
from msp_api import MSPApi


GRAVITY = 9.80665
METERS_PER_DEG_LAT = 111320.0
MOTOR_PWM_MIN = 1000.0
MOTOR_PWM_MAX = 2100.0
HOVER_PWM = 1500.0
RC_CHANNEL_COUNT = 16
RC_MID = 1500
RC_LOW = 910
RC_HIGH = 2099
SIM_UPDATE_HZ = 250.0
SIM_BATTERY_VOLTAGE = 15.4
SIM_MAX_RATE_DPS = 600.0
SIM_MAX_ATTITUDE_DEG = 45.0
SIM_ATTITUDE_LAG_S = 0.18
SIM_MAX_LIFT_ACCEL = 22.0  # m/s^2 at full collective (~2.2g of thrust)
SIM_LINEAR_DRAG = 0.35
SIM_VERTICAL_DRAG = 0.65
SIM_MAX_SPEED = 25.0
SIM_SENSOR_NOISE = 0.01
TAKEOFF_PWM_MARGIN = 0.03  # normalized PWM margin above hover before leaving ground
HOME_LATITUDE_DEG = 37.561
HOME_LONGITUDE_DEG = -122.269
HOME_ALTITUDE_MSL = 5.0
GROUND_ALTITUDE_MSL = 0.0
SERIAL_READ_TIMEOUT = 0.05
SERIAL_WRITE_TIMEOUT = 0.25
SIM_DEBUG = True
MAG_FIELD_NED = (0.18, 0.0, 0.42)  # simple reference vector (gauss-like)


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def wrap_pi(value: float) -> float:
    wrapped = (value + math.pi) % (2.0 * math.pi)
    if wrapped < 0.0:
        wrapped += 2.0 * math.pi
    return wrapped - math.pi


def standard_atmosphere_pressure(altitude_m: float) -> float:
    if altitude_m <= 0.0:
        return 101325.0
    temp = 288.15 - 0.0065 * altitude_m
    exponent = (GRAVITY * 0.0289644) / (8.3144598 * 0.0065)
    return 101325.0 * (temp / 288.15) ** exponent


def rotation_matrix_body_to_ned(roll: float, pitch: float, yaw: float) -> Tuple[Tuple[float, float, float], ...]:
    sr, cr = math.sin(roll), math.cos(roll)
    sp, cp = math.sin(pitch), math.cos(pitch)
    sy, cy = math.sin(yaw), math.cos(yaw)
    return (
        (cp * cy, cp * sy, -sp),
        (sr * sp * cy - cr * sy, sr * sp * sy + cr * cy, sr * cp),
        (cr * sp * cy + sr * sy, cr * sp * sy - sr * cy, cr * cp),
    )


def mat_vec_mul(matrix: Sequence[Sequence[float]], vec: Sequence[float]) -> Tuple[float, float, float]:
    return (
        matrix[0][0] * vec[0] + matrix[0][1] * vec[1] + matrix[0][2] * vec[2],
        matrix[1][0] * vec[0] + matrix[1][1] * vec[1] + matrix[1][2] * vec[2],
        matrix[2][0] * vec[0] + matrix[2][1] * vec[1] + matrix[2][2] * vec[2],
    )


def transpose(matrix: Sequence[Sequence[float]]) -> Tuple[Tuple[float, float, float], ...]:
    return (
        (matrix[0][0], matrix[1][0], matrix[2][0]),
        (matrix[0][1], matrix[1][1], matrix[2][1]),
        (matrix[0][2], matrix[1][2], matrix[2][2]),
    )


def meters_per_deg_lon(lat_deg: float) -> float:
    return METERS_PER_DEG_LAT * math.cos(math.radians(lat_deg))


def decode_signed_16(value: int) -> int:
    return value - 65536 if value > 32767 else value


def extract_motor_pwms(motors: object) -> List[float]:
    if isinstance(motors, Mapping):
        pwm_values = motors.get("motorOutputs", ())
    elif isinstance(motors, Sequence):
        pwm_values = motors
    else:
        pwm_values = ()

    extracted: List[float] = []
    limit = min(4, len(pwm_values))
    for idx in range(limit):
        extracted.append(float(pwm_values[idx]))
    return extracted


@dataclass
class SensorFrame:
    attitude_deg: Tuple[float, float, float]
    acc_g: Tuple[float, float, float]
    gyro_dps: Tuple[float, float, float]
    mag_counts: Tuple[int, int, int]
    altitude_m: float
    pressure_pa: float
    gps_lat: float
    gps_lon: float
    gps_alt: float
    vel_n: float
    vel_e: float
    vel_d: float
    groundspeed: float
    course_deg: float
    airspeed: float


class SimpleDynamics:
    def __init__(
        self,
        *,
        noise_std: float,
        base_lat: float,
        base_lon: float,
        base_alt: float,
        ground_alt: float,
    ) -> None:
        self.noise_std = noise_std
        self.base_lat = base_lat
        self.base_lon = base_lon
        self.base_alt = base_alt
        self.ground_alt = ground_alt
        self.pos_ned = [0.0, 0.0, 0.0]
        self.vel_ned = [0.0, 0.0, 0.0]
        self.attitude = [0.0, 0.0, 0.0]
        self.prev_attitude = [0.0, 0.0, 0.0]
        self.ang_vel = [0.0, 0.0, 0.0]
        self.last_acc_ned = (0.0, 0.0, GRAVITY)
        self.on_ground = True
        self.hover_norm = clamp(self._normalized_pwm(HOVER_PWM), 0.05, 0.95)
        self.takeoff_norm = clamp(self.hover_norm + TAKEOFF_PWM_MARGIN, 0.0, 0.98)
        self.last_target_deg: Tuple[float, float, float] = (0.0, 0.0, 0.0)
        self.last_step_info: Mapping[str, object] = {}
        self._stick_to_ground()

    def step(self, motor_pwms: Sequence[float], target_att_deg: Optional[Tuple[float, float, float]], dt: float) -> SensorFrame:
        dt = clamp(dt, 1e-3, 0.05)
        motors = self._sanitize_motors(motor_pwms)
        avg_pwm = sum(motors) / len(motors)
        normalized = self._normalized_pwm(avg_pwm)
        lift_accel = normalized * SIM_MAX_LIFT_ACCEL
        self._update_attitude(target_att_deg, dt)

        if self.on_ground and normalized <= self.takeoff_norm:
            self._stick_to_ground()
        else:
            self.on_ground = False
            self._integrate_motion(lift_accel, dt)

        altitude = self.base_alt - self.pos_ned[2]
        if not self.on_ground and altitude <= self.ground_alt and self.vel_ned[2] >= 0.0:
            self._stick_to_ground()
            altitude = self.ground_alt
        else:
            altitude = max(altitude, self.ground_alt)

        frame = self._build_sensor_frame(altitude)
        self.last_step_info = {
            "motor_pwms": motors,
            "avg_pwm": avg_pwm,
            "normalized_collective": normalized,
            "lift_accel": lift_accel,
            "target_att_deg": self.last_target_deg,
            "attitude_rad": tuple(self.attitude),
            "attitude_deg": tuple(math.degrees(a) for a in self.attitude),
            "ang_vel_dps": tuple(math.degrees(w) for w in self.ang_vel),
            "pos_ned": tuple(self.pos_ned),
            "vel_ned": tuple(self.vel_ned),
            "acc_ned": tuple(self.last_acc_ned),
            "on_ground": self.on_ground,
            "altitude_m": altitude,
            "takeoff_norm": self.takeoff_norm,
        }
        return frame

    def _update_attitude(self, target_att_deg: Optional[Tuple[float, float, float]], dt: float) -> None:
        if target_att_deg is None:
            target_att_deg = self.last_target_deg
        else:
            self.last_target_deg = target_att_deg

        # Blend toward the target at a configurable lag, emulating a stabilized craft.
        alpha = 1.0 - math.exp(-dt / SIM_ATTITUDE_LAG_S)
        self.prev_attitude = list(self.attitude)
        for axis in range(3):
            current_deg = math.degrees(self.attitude[axis])
            target_deg = target_att_deg[axis]
            if axis < 2:
                target_deg = clamp(target_deg, -SIM_MAX_ATTITUDE_DEG, SIM_MAX_ATTITUDE_DEG)
            else:
                target_deg = self._wrap_degrees(target_deg)
                current_deg = self._wrap_degrees(current_deg)
            delta = target_deg - current_deg
            if axis == 2:
                delta = self._wrap_degrees(delta)
            updated_deg = current_deg + delta * alpha
            updated_rad = math.radians(updated_deg)
            if axis < 2:
                updated_rad = clamp(updated_rad, math.radians(-SIM_MAX_ATTITUDE_DEG), math.radians(SIM_MAX_ATTITUDE_DEG))
            else:
                updated_rad = wrap_pi(updated_rad)
            self.attitude[axis] = updated_rad

        for axis in range(3):
            self.ang_vel[axis] = (self.attitude[axis] - self.prev_attitude[axis]) / dt

    def _integrate_motion(self, lift_accel: float, dt: float) -> None:
        roll, pitch = self.attitude[0], self.attitude[1]
        acc_n = lift_accel * math.sin(pitch)
        acc_e = -lift_accel * math.sin(roll)
        acc_d = GRAVITY - (lift_accel * math.cos(pitch) * math.cos(roll))

        acc_n_total = acc_n - SIM_LINEAR_DRAG * self.vel_ned[0]
        acc_e_total = acc_e - SIM_LINEAR_DRAG * self.vel_ned[1]
        acc_d_total = acc_d - SIM_VERTICAL_DRAG * self.vel_ned[2]
        self.last_acc_ned = (acc_n_total, acc_e_total, acc_d_total)

        self.vel_ned[0] = clamp(self.vel_ned[0] + acc_n_total * dt, -SIM_MAX_SPEED, SIM_MAX_SPEED)
        self.vel_ned[1] = clamp(self.vel_ned[1] + acc_e_total * dt, -SIM_MAX_SPEED, SIM_MAX_SPEED)
        self.vel_ned[2] = clamp(self.vel_ned[2] + acc_d_total * dt, -SIM_MAX_SPEED, SIM_MAX_SPEED)

        self.pos_ned[0] += self.vel_ned[0] * dt
        self.pos_ned[1] += self.vel_ned[1] * dt
        self.pos_ned[2] += self.vel_ned[2] * dt

    def _build_sensor_frame(self, altitude_m: float) -> SensorFrame:
        rot_body_to_ned = rotation_matrix_body_to_ned(*self.attitude)
        rot_ned_to_body = transpose(rot_body_to_ned)
        gravity_vec = (0.0, 0.0, GRAVITY)
        specific_force_ned = (
            self.last_acc_ned[0] - gravity_vec[0],
            self.last_acc_ned[1] - gravity_vec[1],
            self.last_acc_ned[2] - gravity_vec[2],
        )
        specific_force_body = mat_vec_mul(rot_ned_to_body, specific_force_ned)
        acc_g = tuple((value / GRAVITY) + random.gauss(0.0, self.noise_std) for value in specific_force_body)

        gyro_dps = tuple(math.degrees(value) + random.gauss(0.0, self.noise_std * 5.0) for value in self.ang_vel)

        mag_body = mat_vec_mul(rot_ned_to_body, MAG_FIELD_NED)
        mag_counts = tuple(
            int(clamp(round((component + random.gauss(0.0, self.noise_std * 0.1)) * 1000.0), -32760, 32760))
            for component in mag_body
        )

        pressure = standard_atmosphere_pressure(altitude_m)
        lat = self.base_lat + (self.pos_ned[0] / METERS_PER_DEG_LAT)
        lon_scale = max(1.0, meters_per_deg_lon(lat))
        lon = self.base_lon + (self.pos_ned[1] / lon_scale)
        vel_n = self.vel_ned[0]
        vel_e = self.vel_ned[1]
        vel_d = self.vel_ned[2]
        groundspeed = math.hypot(vel_n, vel_e)
        course = 0.0 if groundspeed < 0.1 else math.degrees(math.atan2(vel_e, vel_n)) % 360.0
        airspeed = math.sqrt(vel_n ** 2 + vel_e ** 2 + (-vel_d) ** 2)

        attitude_deg = tuple(math.degrees(value) for value in self.attitude)
        return SensorFrame(
            attitude_deg=attitude_deg,
            acc_g=acc_g,
            gyro_dps=gyro_dps,
            mag_counts=mag_counts,
            altitude_m=altitude_m,
            pressure_pa=pressure,
            gps_lat=lat,
            gps_lon=lon,
            gps_alt=altitude_m,
            vel_n=vel_n,
            vel_e=vel_e,
            vel_d=vel_d,
            groundspeed=groundspeed,
            course_deg=course,
            airspeed=airspeed,
        )

    def _stick_to_ground(self) -> None:
        self.pos_ned[2] = self.base_alt - self.ground_alt
        self.vel_ned = [0.0, 0.0, 0.0]
        self.attitude = [0.0, 0.0, 0.0]
        self.ang_vel = [0.0, 0.0, 0.0]
        self.last_acc_ned = (0.0, 0.0, GRAVITY)
        self.on_ground = True

    def _sanitize_motors(self, motor_pwms: Sequence[float]) -> List[float]:
        sanitized: List[float] = []
        for idx in range(4):
            value = motor_pwms[idx] if idx < len(motor_pwms) else HOVER_PWM
            sanitized.append(clamp(float(value), MOTOR_PWM_MIN, MOTOR_PWM_MAX))
        return sanitized

    @staticmethod
    def _normalized_pwm(pwm: float) -> float:
        span = MOTOR_PWM_MAX - MOTOR_PWM_MIN
        if span <= 0.0:
            return 0.0
        return clamp((pwm - MOTOR_PWM_MIN) / span, 0.0, 1.0)

    @staticmethod
    def _wrap_degrees(value: float) -> float:
        wrapped = (value + 180.0) % 360.0
        if wrapped < 0.0:
            wrapped += 360.0
        return wrapped - 180.0

    def debug_snapshot(self) -> Mapping[str, object]:
        return self.last_step_info


class SimpleSITLBridge:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.update_rate = SIM_UPDATE_HZ
        self.battery_voltage = SIM_BATTERY_VOLTAGE
        self.debug = SIM_DEBUG
        self.last_motor_pwms: List[float] = [HOVER_PWM] * 4
        self.target_att_deg: Tuple[float, float, float] = (0.0, 0.0, 0.0)
        self.dynamics = SimpleDynamics(
            noise_std=SIM_SENSOR_NOISE,
            base_lat=HOME_LATITUDE_DEG,
            base_lon=HOME_LONGITUDE_DEG,
            base_alt=HOME_ALTITUDE_MSL,
            ground_alt=GROUND_ALTITUDE_MSL,
        )

    def run(self) -> None:
        args = self.args
        poll_period = 1.0 / self.update_rate
        port = None if args.tcp else args.port
        with MSPApi(
            port=port,
            baudrate=args.baudrate,
            read_timeout=SERIAL_READ_TIMEOUT,
            write_timeout=SERIAL_WRITE_TIMEOUT,
            tcp_endpoint=args.tcp,
        ) as api:
            rc_channels = [RC_LOW] * RC_CHANNEL_COUNT
            rc_channels[0] = RC_MID
            rc_channels[1] = RC_MID
            rc_channels[3] = RC_MID

            try:
                print()
                print("Mode ranges:")
                for entry in api.get_mode_ranges():
                    print(entry)
            except Exception as exc:  # pragma: no cover - informational
                print(f"Failed to fetch mode ranges: {exc}")

            start_time = time.time()
            last_status_log = 0.0
            loop_prev = time.time()

            while True:
                loop_start = time.time()
                dt = loop_start - loop_prev
                loop_prev = loop_start

                motor_pwms = self._read_motors(api) or self.last_motor_pwms
                frame = self.dynamics.step(motor_pwms, self.target_att_deg, dt)
                self.last_motor_pwms = motor_pwms

                elapsed = loop_start - start_time
                # we use external rx
                #self._drive_rc(api, rc_channels, elapsed) 

                flags = (
                    int(InavEnums.simulatorFlags_t.HITL_ENABLE)
                    | int(InavEnums.simulatorFlags_t.HITL_USE_IMU)
                    | int(InavEnums.simulatorFlags_t.HITL_EXT_BATTERY_VOLTAGE)
                    | int(InavEnums.simulatorFlags_t.HITL_HAS_NEW_GPS_DATA)
                )
                if frame.airspeed > 0.5:
                    flags |= int(InavEnums.simulatorFlags_t.HITL_AIRSPEED)

                reply = api.set_simulator(
                    simulator_version=2,
                    flags=flags,
                    gps={
                        "fix_type": InavEnums.gpsFixType_e.GPS_FIX_3D,
                        "num_sat": 10,
                        "lat": frame.gps_lat,
                        "lon": frame.gps_lon,
                        "alt": frame.gps_alt,
                        "speed": frame.groundspeed,
                        "course": frame.course_deg,
                        "vel_n": frame.vel_n,
                        "vel_e": frame.vel_e,
                        "vel_d": frame.vel_d,
                    },
                    attitude={
                        "roll": frame.attitude_deg[0],
                        "pitch": frame.attitude_deg[1],
                        "yaw": frame.attitude_deg[2],
                    },
                    acc=frame.acc_g,
                    gyro=frame.gyro_dps,
                    baro_pressure=frame.pressure_pa,
                    mag=frame.mag_counts,
                    battery_voltage=self.battery_voltage,
                    airspeed=frame.airspeed,
                    ext_flags=0,
                )
                self._update_target_attitude(reply)
                if self.debug:
                    self._print_debug_state(frame)

                if loop_start - last_status_log >= 1.0:
                    status = api.get_inav_status()
                    attitude = api.get_attitude()
                    altitude = api.get_altitude()
                    ned = self.dynamics.pos_ned
                    print()
                    print(f"T: {elapsed:.2f} s")
                    print("INAV arming flags:", status.get("armingFlags", {}).get("decoded"))
                    print("Active modes:", status.get("activeModes"))
                    print(
                        f"World NED: N={ned[0]:.1f} m  E={ned[1]:.1f} m  D={ned[2]:.1f} m | GPS lat={frame.gps_lat:.6f} "
                        f"lon={frame.gps_lon:.6f} alt={frame.gps_alt:.1f} m"
                    )
                    print("Reported attitude:", attitude)
                    print("Reported altitude:", altitude)
                    if self.debug:
                        print("self.target_att_deg", self.target_att_deg)
                    last_status_log = loop_start

                loop_elapsed = time.time() - loop_start
                if poll_period > loop_elapsed:
                    time.sleep(poll_period - loop_elapsed)

    def _drive_rc(self, api: MSPApi, rc_channels: List[int], elapsed: float) -> None:
        rc_channels[api.chmap.index("ch6")] = RC_HIGH
        if elapsed > 2.0:
            rc_channels[api.chmap.index("ch5")] = RC_HIGH
        if elapsed > 4.0:
            rc_channels[api.chmap.index("throttle")] = RC_MID + 100
        if elapsed > 8.0:
            rc_channels[api.chmap.index("ch7")] = RC_HIGH
        api.set_rc_channels(rc_channels)
    
    def _update_target_attitude(self, reply: Optional[Mapping[str, int]]) -> None:
        if not reply:
            return
        try:
            roll = decode_signed_16(reply["stabilizedRoll"]) / 10.0
            pitch = decode_signed_16(reply["stabilizedPitch"]) / 10.0
            yaw = decode_signed_16(reply["stabilizedYaw"]) / 10.0
        except (KeyError, TypeError):
            return
        self.target_att_deg = (roll, pitch, yaw)
        if self.debug:
            print(f"Target attitude deg: roll={roll:.2f} pitch={pitch:.2f} yaw={yaw:.2f}")

    def _read_motors(self, api: MSPApi) -> Optional[List[float]]:
        try:
            motors_raw = api._request_unpack(InavMSP.MSP_MOTOR)
        except Exception:
            return None
        motor_pwms = extract_motor_pwms(motors_raw)
        return motor_pwms or None

    def _print_debug_state(self, frame: SensorFrame) -> None:
        snap = self.dynamics.debug_snapshot()
        if not snap:
            return
        print("---- SIMPLE_SITL DEBUG ----")
        for key, value in snap.items():
            print(f"{key}: {value}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Lightweight MSP HITL simulator with basic point-mass dynamics")
    parser.add_argument("--port", default="/dev/ttyACM0", help="Serial device path (ignored if --tcp is used)")
    parser.add_argument("--baudrate", type=int, default=115200, help="Serial baud rate")
    parser.add_argument(
        "--tcp",
        default=None,
        metavar="HOST:PORT",
        help="Connect using TCP socket instead of serial, e.g. localhost:5760",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    bridge = SimpleSITLBridge(args)
    try:
        bridge.run()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
