import numpy as np
import pytest
from scipy.spatial.transform import Rotation

import attipy as ap
from attipy._transforms import _matrix_from_euler_zyx, _matrix_from_euler_zyx_batch
from attipy.simulate._dof import DOF, Beat, Constant
from attipy.simulate._simulate import (
    _PACKAGE_PATH,
    Motion,
    _angular_acceleration_body,
    _angular_velocity_body,
    _load_csd,
    _sample_motion,
    _specific_force_body,
)

VESSEL_CSD_PATH = str(_PACKAGE_PATH.joinpath("_data", "supply_vessel_csd.npz"))
PRESETS = ("stationary", "beat-6dof", "beat-3dof", "vessel-6dof", "vessel-3dof")
NAMES = ("x", "y", "z", "roll", "pitch", "yaw")


def _eval_motion(motion, t):
    """
    Evaluate all DOFs of a motion. Returns an ndarray of shape (6, 3, n), with
    the DOFs ordered as in ``NAMES``, and (y, dydt, d2ydt2) along the second axis.
    """
    return np.array([getattr(motion, name)(t) for name in NAMES])


class _Ramp(DOF):
    """
    Constant rate DOF signal, y = rate * t.
    """

    def __init__(self, rate):
        self._rate = rate

    def _evaluate(self, t):
        return self._rate * t, self._rate * np.ones_like(t), np.zeros_like(t)


def _strapdown_euler(fs, euler0, f_b, w_b):
    """
    Integrate attitude from IMU signals using the MEKF without aiding. Returns
    the Euler angles, shape (n, 3).
    """
    q0 = ap.Attitude.from_euler(euler0, degrees=False).as_quaternion()
    mekf = ap.MEKF(fs, q0=q0)
    euler_est = [euler0]
    for f_i, w_i in zip(f_b[1:], w_b[1:]):
        mekf.update(f_i / fs, w_i / fs, gref=False)
        euler_est.append(mekf.attitude.as_euler())
    return np.array(euler_est)


class Test_load_csd:
    def test_round_trip(self, tmp_path):
        rng = np.random.default_rng(0)
        f = np.linspace(0.0, 1.0, 10)
        csd = rng.standard_normal((10, 2, 2)) + 1j * rng.standard_normal((10, 2, 2))
        path = tmp_path / "csd.npz"
        np.savez(path, f=f, csd=csd)

        f_out, csd_out = _load_csd(str(path))

        np.testing.assert_array_equal(f_out, f)
        np.testing.assert_array_equal(csd_out, csd)

    def test_casts_dtypes(self, tmp_path):
        path = tmp_path / "csd.npz"
        np.savez(path, f=np.arange(3), csd=np.ones((3, 1, 1)))

        f, csd = _load_csd(str(path))

        assert f.dtype == np.float64
        assert csd.dtype == np.complex128

    def test_vessel_data(self):
        f, csd = _load_csd(VESSEL_CSD_PATH)

        assert f.ndim == 1
        assert csd.shape == (f.size, 6, 6)
        assert np.all(np.diff(f) > 0.0)
        np.testing.assert_allclose(csd, np.conj(np.swapaxes(csd, 1, 2)))
        assert np.all(np.linalg.eigvalsh(csd) > -1e-12)


class Test_Motion:
    def test__init__(self):
        dofs = {name: Constant(float(i)) for i, name in enumerate(NAMES)}
        motion = Motion(**dofs)

        for name in NAMES:
            assert getattr(motion, name) is dofs[name]

    def test__init__default(self):
        t = np.linspace(0.0, 10.0, 100)
        motion = Motion()

        for name in NAMES:
            assert isinstance(getattr(motion, name), Constant)
        np.testing.assert_allclose(_eval_motion(motion, t), 0.0)

    def test__init__defaults_not_shared(self):
        assert Motion().x is not Motion().x

    def test__init__keyword_only(self):
        with pytest.raises(TypeError):
            Motion(Constant())

    @pytest.mark.parametrize("name", NAMES)
    def test__init__non_dof_raises(self, name):
        with pytest.raises(TypeError, match=f"'{name}'"):
            Motion(**{name: 1.0})

    @pytest.mark.parametrize("name", NAMES)
    def test_frozen(self, name):
        motion = Motion()

        with pytest.raises(AttributeError):
            setattr(motion, name, Constant())

    def test_not_iterable(self):
        with pytest.raises(TypeError):
            iter(Motion())

    def test_from_preset_stationary(self):
        t = np.linspace(0.0, 100.0, 1001)
        out = _eval_motion(Motion.from_preset("stationary"), t)

        np.testing.assert_array_equal(out, 0.0)

    def test_from_preset_beat_6dof(self):
        t = np.linspace(0.0, 100.0, 1001)
        amps = (1.0, 1.0, 1.0, 0.1, 0.1, 0.1)
        phases = np.linspace(0.0, 2.0 * np.pi, 6, endpoint=False)
        beat_kwargs = {"omega": 2 * np.pi * 0.1, "omega_beat": 2 * np.pi * 0.01}
        motion_expect = Motion(
            **{
                name: Beat(amp=amp, phase=phase, **beat_kwargs)
                for name, amp, phase in zip(NAMES, amps, phases)
            }
        )

        out = _eval_motion(Motion.from_preset("beat-6dof"), t)

        np.testing.assert_allclose(out, _eval_motion(motion_expect, t))

    def test_from_preset_vessel_6dof_all_dofs_excited(self):
        t = np.linspace(0.0, 100.0, 1001)
        out = _eval_motion(Motion.from_preset("vessel-6dof"), t)

        assert np.all(np.std(out, axis=-1) > 0.0)

    @pytest.mark.parametrize("preset", ["beat-3dof", "vessel-3dof"])
    def test_from_preset_3dof_matches_6dof_rotations(self, preset):
        t = np.linspace(0.0, 100.0, 1001)
        out_3dof = _eval_motion(Motion.from_preset(preset), t)
        out_6dof = _eval_motion(Motion.from_preset(preset.replace("3dof", "6dof")), t)

        np.testing.assert_allclose(out_3dof[:3], 0.0)
        np.testing.assert_allclose(out_3dof[3:], out_6dof[3:])

    def test_from_preset_vessel_6dof_deterministic(self):
        t = np.linspace(0.0, 100.0, 1001)
        out_a = _eval_motion(Motion.from_preset("vessel-6dof"), t)
        out_b = _eval_motion(Motion.from_preset("vessel-6dof"), t)

        np.testing.assert_array_equal(out_a, out_b)

    def test_from_preset_vessel_6dof_matches_csd(self):
        f, csd = _load_csd(VESSEL_CSD_PATH)
        motion = Motion.from_preset("vessel-6dof")
        dofs = [getattr(motion, name) for name in NAMES]

        omega = sorted({s._w for d in dofs for s in d._dofs})
        z = np.zeros((len(dofs), len(omega)), dtype=np.complex128)
        for i, d in enumerate(dofs):
            for s in d._dofs:
                z[i, omega.index(s._w)] = s._amp * np.exp(1j * s._phase)

        np.testing.assert_allclose(
            z.conj() @ z.T / 2.0, np.trapezoid(csd, f, axis=0), atol=1e-12
        )

    @pytest.mark.parametrize("preset", PRESETS)
    def test_from_preset_nav_frame_enu(self, preset):
        # ENU is a 180 degree rotation about x, which negates y, z, pitch and yaw
        t = np.linspace(0.0, 10.0, 101)
        signs = np.array([1.0, -1.0, -1.0, 1.0, -1.0, -1.0])[:, None, None]
        out_ned = _eval_motion(Motion.from_preset(preset, nav_frame="NED"), t)
        out_enu = _eval_motion(Motion.from_preset(preset, nav_frame="ENU"), t)

        np.testing.assert_allclose(out_enu, signs * out_ned)

    def test_from_preset_nav_frame_default_ned(self):
        t = np.linspace(0.0, 10.0, 101)
        out = _eval_motion(Motion.from_preset("beat-6dof"), t)
        out_expect = _eval_motion(Motion.from_preset("beat-6dof", nav_frame="NED"), t)

        np.testing.assert_array_equal(out, out_expect)

    @pytest.mark.parametrize(
        "preset, nav_frame", [("BEAT-6DOF", "ned"), ("Vessel-3dof", "Enu")]
    )
    def test_from_preset_case_insensitive(self, preset, nav_frame):
        t = np.linspace(0.0, 10.0, 101)
        out = _eval_motion(Motion.from_preset(preset, nav_frame=nav_frame), t)
        out_expect = _eval_motion(
            Motion.from_preset(preset.lower(), nav_frame=nav_frame.upper()), t
        )

        np.testing.assert_array_equal(out, out_expect)

    def test_from_preset_raises(self):
        with pytest.raises(ValueError, match="Unknown motion preset"):
            Motion.from_preset("invalid")

    @pytest.mark.parametrize("preset", [None, 1.0, np.array([1, 2])])
    def test_from_preset_non_str_raises(self, preset):
        with pytest.raises(TypeError, match="'preset' must be a string"):
            Motion.from_preset(preset)

    @pytest.mark.parametrize("nav_frame", ["invalid", "NEU"])
    def test_from_preset_nav_frame_raises(self, nav_frame):
        with pytest.raises(ValueError, match="Unknown navigation frame"):
            Motion.from_preset("beat-6dof", nav_frame=nav_frame)


class Test_specific_force_body:
    def test_at_rest_and_level(self):
        g = 9.81
        acc = np.zeros((5, 3))
        euler = np.zeros((5, 3))
        g_n = np.array([0.0, 0.0, g])

        f_b = _specific_force_body(acc, euler, g_n)

        np.testing.assert_allclose(f_b, np.tile([0.0, 0.0, -g], (5, 1)))

    def test_matches_per_sample_rotation(self):
        rng = np.random.default_rng(0)
        acc = rng.standard_normal((100, 3))
        euler = rng.uniform(-np.pi, np.pi, size=(100, 3))
        g_n = np.array([0.0, 0.0, 9.81])

        f_b = _specific_force_body(acc, euler, g_n)

        expected = np.array(
            [
                _matrix_from_euler_zyx(euler_i).T.dot(acc_i - g_n)
                for acc_i, euler_i in zip(acc, euler)
            ]
        )
        np.testing.assert_allclose(f_b, expected)


class Test_angular_velocity_body:
    @pytest.mark.parametrize(
        "euler, euler_dot, w_expect",
        [
            ([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 0.0]),
            ([0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 1.0, 0.0]),
            ([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0]),
            ([0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0]),  # yaw-invariant
            ([np.pi / 2, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0]),
            ([np.pi / 2, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]),
            ([0.0, np.pi / 2, 0.0], [0.0, 0.0, 1.0], [-1.0, 0.0, 0.0]),
        ],
    )
    def test_single_axis(self, euler, euler_dot, w_expect):
        w_b = _angular_velocity_body(np.array([euler]), np.array([euler_dot]))

        np.testing.assert_allclose(w_b, [w_expect], atol=1e-12)

    def test_matches_rotation_matrix_derivative(self):
        # Poisson's kinematic equation: dR_nb/dt = R_nb @ S(w_b)
        rng = np.random.default_rng(0)
        euler = rng.uniform(-np.pi / 2 + 0.1, np.pi / 2 - 0.1, size=(100, 3))
        euler_dot = rng.standard_normal((100, 3))
        h = 1e-6

        w_b = _angular_velocity_body(euler, euler_dot)

        R = _matrix_from_euler_zyx_batch(euler)
        R_dot = (
            _matrix_from_euler_zyx_batch(euler + h * euler_dot)
            - _matrix_from_euler_zyx_batch(euler - h * euler_dot)
        ) / (2.0 * h)
        S = np.einsum("nji,njk->nik", R, R_dot)
        expected = np.column_stack([S[:, 2, 1], S[:, 0, 2], S[:, 1, 0]])
        np.testing.assert_allclose(w_b, expected, atol=1e-8)


class Test_angular_acceleration_body:
    @pytest.mark.parametrize("axis", [0, 1, 2])
    def test_level(self, axis):
        # Level and at rest, the body and Euler angle accelerations coincide
        euler_ddot = np.zeros((1, 3))
        euler_ddot[0, axis] = 2.0

        dw_b = _angular_acceleration_body(
            np.zeros((1, 3)), np.zeros((1, 3)), euler_ddot
        )

        np.testing.assert_allclose(dw_b, euler_ddot, atol=1e-12)

    def test_matches_angular_velocity_derivative(self):
        rng = np.random.default_rng(0)
        euler = rng.uniform(-np.pi / 2 + 0.1, np.pi / 2 - 0.1, size=(100, 3))
        euler_dot = rng.standard_normal((100, 3))
        euler_ddot = rng.standard_normal((100, 3))
        h = 1e-5

        dw_b = _angular_acceleration_body(euler, euler_dot, euler_ddot)

        def w_b(dt):
            return _angular_velocity_body(
                euler + dt * euler_dot + 0.5 * dt**2 * euler_ddot,
                euler_dot + dt * euler_ddot,
            )

        expected = (w_b(h) - w_b(-h)) / (2.0 * h)
        np.testing.assert_allclose(dw_b, expected, atol=1e-8)


class Test_sample_motion:
    def test_dof_order_maps_to_columns(self):
        class SomeDOF(DOF):
            def __init__(self, value):
                self._value = value

            def _evaluate(self, t):
                ones = np.ones_like(t)
                return (
                    self._value * ones,
                    10.0 * self._value * ones,
                    100.0 * self._value * ones,
                )

        t = np.zeros(4)
        values = (1.0, 2.0, 3.0, 4.0, 5.0, 6.0)
        dofs = Motion(**{name: SomeDOF(v) for name, v in zip(NAMES, values)})

        pos, vel, acc, euler, euler_dot, euler_ddot = _sample_motion(dofs, t)

        np.testing.assert_allclose(pos, np.tile([1.0, 2.0, 3.0], (4, 1)))
        np.testing.assert_allclose(vel, np.tile([10.0, 20.0, 30.0], (4, 1)))
        np.testing.assert_allclose(acc, np.tile([100.0, 200.0, 300.0], (4, 1)))
        np.testing.assert_allclose(euler, np.tile([4.0, 5.0, 6.0], (4, 1)))
        np.testing.assert_allclose(euler_dot, np.tile([40.0, 50.0, 60.0], (4, 1)))
        np.testing.assert_allclose(euler_ddot, np.tile([400.0, 500.0, 600.0], (4, 1)))


class Test_trajectory:
    def test_default(self):
        t, *out = ap.simulate.trajectory()
        t_expect, *out_expect = ap.simulate.trajectory(
            fs=10.0,
            n=10_000,
            g=9.80665,
            nav_frame="NED",
            motion="beat-6dof",
            lever_arm=(0.0, 0.0, 0.0),
        )

        assert t.shape == (10_000,)
        assert t[0] == 0.0
        np.testing.assert_allclose(t[1:] - t[:-1], 0.1)
        np.testing.assert_array_equal(t, t_expect)
        for arr, arr_expect in zip(out, out_expect):
            assert arr.shape == (10_000, 3)
            np.testing.assert_array_equal(arr, arr_expect)

    @pytest.mark.parametrize("preset", PRESETS)
    def test_motion_preset(self, preset):
        fs = 10.0
        t, p_n, v_n, euler_nb, f_b, w_b = ap.simulate.trajectory(
            fs=fs, n=100, motion=preset
        )
        expect = _eval_motion(Motion.from_preset(preset), t)

        # Kinematics sampled from the preset
        np.testing.assert_allclose(p_n, expect[:3, 0].T)
        np.testing.assert_allclose(v_n, expect[:3, 1].T)
        np.testing.assert_allclose(euler_nb, expect[3:, 0].T)

        # Specific force rotated to the navigation frame, plus gravity, recovers
        # the acceleration
        R_nb = _matrix_from_euler_zyx_batch(euler_nb)
        a_n = np.einsum("nij,nj->ni", R_nb, f_b) + [0.0, 0.0, 9.80665]
        np.testing.assert_allclose(a_n, expect[:3, 2].T, atol=1e-12)

        # Angular rate validated by strapdown integration of attitude
        euler_est = _strapdown_euler(fs, euler_nb[0], f_b, w_b)
        np.testing.assert_allclose(euler_est, euler_nb, atol=3e-3)

    def test_fs_n(self):
        fs = 20.0
        n = 5000
        t, p_n, v_n, euler_nb, f_b, w_b = ap.simulate.trajectory(fs=fs, n=n)

        assert t.shape == (n,)
        assert p_n.shape == (n, 3)
        assert v_n.shape == (n, 3)
        assert euler_nb.shape == (n, 3)
        assert f_b.shape == (n, 3)
        assert w_b.shape == (n, 3)
        np.testing.assert_allclose(t[1:] - t[:-1], 1 / fs)

    def test_nav_frame_raise(self):
        with pytest.raises(ValueError, match="Unknown navigation frame"):
            ap.simulate.trajectory(nav_frame="invalid")

    def test_g(self):
        n = 100
        *_, f_b, _ = ap.simulate.trajectory(n=n, g=5.0, motion="stationary")

        np.testing.assert_allclose(f_b, np.tile([0.0, 0.0, -5.0], (n, 1)))

    def test_motion_custom(self):
        n = 100
        x = Beat(amp=2.0, omega=2 * np.pi * 0.2, omega_beat=2 * np.pi * 0.02)
        motion = Motion(x=x, yaw=Constant(0.5))

        t, p_n, v_n, euler_nb, f_b, w_b = ap.simulate.trajectory(n=n, motion=motion)

        px, vx, ax = x(t)

        # Position and velocity along x only
        np.testing.assert_allclose(p_n[:, 0], px)
        np.testing.assert_allclose(v_n[:, 0], vx)
        np.testing.assert_allclose(p_n[:, 1:], np.zeros((n, 2)))
        np.testing.assert_allclose(v_n[:, 1:], np.zeros((n, 2)))

        # Constant yaw, level attitude
        np.testing.assert_allclose(euler_nb[:, :2], np.zeros((n, 2)))
        np.testing.assert_allclose(euler_nb[:, 2], 0.5)
        np.testing.assert_allclose(w_b, np.zeros((n, 3)))

        # Acceleration along x is rotated by yaw in the horizontal plane
        np.testing.assert_allclose(f_b[:, 0], np.cos(0.5) * ax, atol=1e-12)
        np.testing.assert_allclose(f_b[:, 1], -np.sin(0.5) * ax, atol=1e-12)
        np.testing.assert_allclose(f_b[:, 2], -9.80665)

    @pytest.mark.parametrize("motion", PRESETS)
    def test_motion_preset_enu(self, motion):
        kwargs = {"n": 100, "motion": motion}
        t_ned, *out_ned = ap.simulate.trajectory(nav_frame="NED", **kwargs)
        t_enu, *out_enu = ap.simulate.trajectory(nav_frame="ENU", **kwargs)

        # Presets are rotated 180 degrees about x, so y and z change sign
        np.testing.assert_allclose(t_enu, t_ned)
        for arr_enu, arr_ned in zip(out_enu, out_ned):
            np.testing.assert_allclose(arr_enu[:, 0], arr_ned[:, 0])
            np.testing.assert_allclose(arr_enu[:, 1:], -arr_ned[:, 1:], atol=1e-12)

    def test_motion_custom_enu(self):
        # Custom motions are used as given, also in ENU
        n = 100
        x = Beat(amp=2.0, omega=2 * np.pi * 0.2, omega_beat=2 * np.pi * 0.02)
        motion = Motion(x=x, y=x, pitch=Constant(0.1), yaw=Constant(0.5))

        t, p_n, v_n, euler_nb, f_b, w_b = ap.simulate.trajectory(
            n=n, motion=motion, nav_frame="ENU"
        )

        px, vx, _ = x(t)
        np.testing.assert_allclose(p_n, np.column_stack([px, px, np.zeros(n)]))
        np.testing.assert_allclose(v_n, np.column_stack([vx, vx, np.zeros(n)]))
        np.testing.assert_allclose(euler_nb, np.tile([0.0, 0.1, 0.5], (n, 1)))
        np.testing.assert_allclose(w_b, np.zeros((n, 3)))

        # Same kinematics as in NED, only gravity changes direction
        *_, f_ned, _ = ap.simulate.trajectory(n=n, motion=motion, nav_frame="NED")
        R_nb = _matrix_from_euler_zyx(np.array([0.0, 0.1, 0.5]))
        g_b = R_nb.T @ np.array([0.0, 0.0, 9.80665])
        np.testing.assert_allclose(f_b, f_ned + 2.0 * g_b, atol=1e-12)

    def test_motion_raises(self):
        with pytest.raises(ValueError, match="Unknown motion preset"):
            ap.simulate.trajectory(motion="invalid")

    @pytest.mark.parametrize("motion", [None, 1.0, np.array([1, 2])])
    def test_motion_non_str_raises(self, motion):
        with pytest.raises(TypeError, match="'preset' must be a string"):
            ap.simulate.trajectory(motion=motion)

    @pytest.mark.parametrize("fs", [0.0, -10.0])
    def test_fs_raises(self, fs):
        with pytest.raises(ValueError, match="'fs' must be positive"):
            ap.simulate.trajectory(fs=fs)

    @pytest.mark.parametrize(
        "n, match",
        [
            (0, "'n' must be positive"),
            (-5, "'n' must be positive"),
            (10.7, "'n' must be a whole number"),
        ],
    )
    def test_n_raises(self, n, match):
        with pytest.raises(ValueError, match=match):
            ap.simulate.trajectory(n=n)

    def test_n_accepts_whole_valued_float(self):
        t, *_ = ap.simulate.trajectory(n=100.0)

        assert len(t) == 100

    def test_lever_arm_constant_attitude(self):
        n = 100
        motion = Motion(
            x=Beat(amp=2.0, omega=2 * np.pi * 0.2, omega_beat=2 * np.pi * 0.02),
            roll=Constant(0.1),
            pitch=Constant(-0.2),
            yaw=Constant(0.5),
        )
        lever_arm = np.array([1.0, -2.0, 3.0])

        _, p_n, *out = ap.simulate.trajectory(n=n, motion=motion, lever_arm=lever_arm)
        _, p_n_ref, *out_ref = ap.simulate.trajectory(n=n, motion=motion)

        # Without rotation, only the position depends on the lever arm
        R_nb = _matrix_from_euler_zyx(np.array([0.1, -0.2, 0.5]))
        np.testing.assert_allclose(p_n - p_n_ref, np.tile(R_nb @ lever_arm, (n, 1)))
        for arr, arr_ref in zip(out, out_ref):
            np.testing.assert_allclose(arr, arr_ref, atol=1e-12)

    def test_lever_arm_constant_rotation(self):
        # Constant yaw rate, with the IMU on the x-axis -> circular motion
        rate = 0.5
        radius = 2.0
        t, p_n, v_n, euler_nb, f_b, w_b = ap.simulate.trajectory(
            n=200, motion=Motion(yaw=_Ramp(rate)), lever_arm=(radius, 0.0, 0.0)
        )

        c, s, zeros = np.cos(rate * t), np.sin(rate * t), np.zeros_like(t)
        p_expect = radius * np.column_stack([c, s, zeros])
        v_expect = radius * rate * np.column_stack([-s, c, zeros])
        f_expect = np.tile([-radius * rate**2, 0.0, -9.80665], (200, 1))
        np.testing.assert_allclose(p_n, p_expect, atol=1e-12)
        np.testing.assert_allclose(v_n, v_expect, atol=1e-12)
        np.testing.assert_allclose(f_b, f_expect, atol=1e-12)
        np.testing.assert_allclose(w_b, np.tile([0.0, 0.0, rate], (200, 1)))

    @pytest.mark.parametrize("nav_frame, g_z", [("NED", 9.80665), ("ENU", -9.80665)])
    @pytest.mark.parametrize("motion", ["beat-6dof", "vessel-6dof"])
    def test_lever_arm_kinematics(self, motion, nav_frame, g_z):
        fs = 1000.0
        kwargs = {"fs": fs, "n": 20_000, "motion": motion, "nav_frame": nav_frame}
        lever_arm = np.array([2.0, -3.0, 4.0])

        _, p_n, v_n, euler_nb, f_b, w_b = ap.simulate.trajectory(
            lever_arm=lever_arm, **kwargs
        )
        _, p_n_ref, _, euler_nb_ref, _, w_b_ref = ap.simulate.trajectory(**kwargs)

        # Rigid body -> same attitude and angular rate at all points
        np.testing.assert_array_equal(euler_nb, euler_nb_ref)
        np.testing.assert_array_equal(w_b, w_b_ref)

        R_nb = _matrix_from_euler_zyx_batch(euler_nb)
        np.testing.assert_allclose(p_n, p_n_ref + R_nb @ lever_arm)

        # Velocity and acceleration validated by numerical differentiation
        a_n = np.einsum("nij,nj->ni", R_nb, f_b) + [0.0, 0.0, g_z]
        v_expect = (p_n[2:] - p_n[:-2]) * fs / 2.0
        a_expect = (v_n[2:] - v_n[:-2]) * fs / 2.0
        np.testing.assert_allclose(v_n[1:-1], v_expect, atol=1e-6)
        np.testing.assert_allclose(a_n[1:-1], a_expect, atol=1e-6)

    @pytest.mark.parametrize("motion", ["beat-3dof", "vessel-3dof"])
    def test_lever_arm_pivot_point(self, motion):
        # Pure rotation with a lever arm -> rotation about a fixed pivot point
        lever_arm = np.array([1.0, -2.0, -10.0])
        _, p_n, v_n, euler_nb, *_ = ap.simulate.trajectory(
            n=1000, motion=motion, lever_arm=lever_arm
        )

        R_nb = _matrix_from_euler_zyx_batch(euler_nb)
        np.testing.assert_allclose(p_n - R_nb @ lever_arm, 0.0, atol=1e-12)
        np.testing.assert_allclose(
            np.linalg.norm(p_n, axis=1), np.linalg.norm(lever_arm)
        )
        assert np.abs(v_n).max() > 0.1

    @pytest.mark.parametrize("motion", PRESETS)
    def test_lever_arm_enu(self, motion):
        # The lever arm is used as given. Thus, it must be rotated 180 degrees about x,
        # just as the presets, to represent the same physical location in ENU.
        kwargs = {"n": 100, "motion": motion}
        _, *out_ned = ap.simulate.trajectory(
            nav_frame="NED", lever_arm=(1.0, 2.0, 3.0), **kwargs
        )
        _, *out_enu = ap.simulate.trajectory(
            nav_frame="ENU", lever_arm=(1.0, -2.0, -3.0), **kwargs
        )

        for arr_enu, arr_ned in zip(out_enu, out_ned):
            np.testing.assert_allclose(arr_enu[:, 0], arr_ned[:, 0], atol=1e-12)
            np.testing.assert_allclose(arr_enu[:, 1:], -arr_ned[:, 1:], atol=1e-12)

    @pytest.mark.parametrize("lever_arm", [1.0, (1.0, 2.0), np.zeros((1, 3))])
    def test_lever_arm_shape_raises(self, lever_arm):
        with pytest.raises(ValueError, match="'lever_arm' must have shape"):
            ap.simulate.trajectory(n=10, lever_arm=lever_arm)

    def test_lever_arm_non_finite_raises(self):
        with pytest.raises(ValueError):
            ap.simulate.trajectory(n=10, lever_arm=(0.0, np.nan, 0.0))


class Test_increments:
    @pytest.mark.parametrize("nav_frame, g_z", [("NED", 5.0), ("ENU", -5.0)])
    def test_stationary(self, nav_frame, g_z):
        fs = 20.0
        n = 10
        dv, dtheta = ap.simulate.increments(
            fs, np.zeros((n, 3)), np.zeros((n, 3)), g=5.0, nav_frame=nav_frame
        )

        np.testing.assert_allclose(dv, np.tile([0.0, 0.0, -g_z / fs], (n - 1, 1)))
        np.testing.assert_array_equal(dtheta, np.zeros((n - 1, 3)))

    def test_default(self):
        fs = 10.0
        _, _, v_n, euler_nb, *_ = ap.simulate.trajectory(fs, 100)

        out = ap.simulate.increments(fs, v_n, euler_nb)
        out_expect = ap.simulate.increments(
            fs, v_n, euler_nb, g=9.80665, nav_frame="NED"
        )

        for arr, arr_expect in zip(out, out_expect):
            assert arr.shape == (99, 3)
            np.testing.assert_array_equal(arr, arr_expect)

    @pytest.mark.parametrize("axis, name", enumerate(("roll", "pitch", "yaw")))
    def test_constant_rate(self, axis, name):
        # Fixed axis of rotation -> no coning. The rates are high enough for roll
        # and yaw to make several turns.
        fs = 10.0
        n = 200
        rate = 0.05 if name == "pitch" else 1.0
        motion = Motion(**{name: _Ramp(rate)})
        _, _, v_n, euler_nb, *_ = ap.simulate.trajectory(fs, n, motion=motion)
        euler_nb = (euler_nb + np.pi) % (2.0 * np.pi) - np.pi  # wrap to [-pi, pi)

        _, dtheta = ap.simulate.increments(fs, v_n, euler_nb)

        dtheta_expect = np.zeros((n - 1, 3))
        dtheta_expect[:, axis] = rate / fs
        np.testing.assert_allclose(dtheta, dtheta_expect, atol=1e-12)

    @pytest.mark.parametrize("nav_frame", ["NED", "ENU"])
    @pytest.mark.parametrize("motion", ["beat-6dof", "vessel-6dof"])
    def test_matches_integrated_imu_signals(self, motion, nav_frame):
        # Sculling and coning integrals evaluated numerically (midpoint rule) from
        # high-rate specific force and angular rate signals
        fs = 10.0
        n = 101
        oversampling = 200
        fs_high = fs * oversampling
        _, _, v_n, euler_nb, f_b, w_b = ap.simulate.trajectory(
            2.0 * fs_high,
            2 * oversampling * (n - 1) + 1,
            motion=motion,
            nav_frame=nav_frame,
            lever_arm=(1.0, -2.0, 3.0),
        )
        v_n, euler_nb = v_n[:: 2 * oversampling], euler_nb[:: 2 * oversampling]
        f_mid = f_b[1::2].reshape(n - 1, oversampling, 3)
        w_mid = w_b[1::2].reshape(n - 1, oversampling, 3)

        dv, dtheta = ap.simulate.increments(fs, v_n, euler_nb, nav_frame=nav_frame)

        dv_expect = np.zeros((n - 1, 3))
        R = Rotation.identity(n - 1)  # attitude relative to start of interval
        for i in range(oversampling):
            R_half = R * Rotation.from_rotvec(0.5 * w_mid[:, i] / fs_high)
            dv_expect += R_half.apply(f_mid[:, i]) / fs_high
            R = R * Rotation.from_rotvec(w_mid[:, i] / fs_high)
        np.testing.assert_allclose(dv, dv_expect, atol=1e-8)
        np.testing.assert_allclose(dtheta, R.as_rotvec(), atol=1e-8)

    @pytest.mark.parametrize("nav_frame, g_z", [("NED", 9.80665), ("ENU", -9.80665)])
    def test_strapdown(self, nav_frame, g_z):
        # Strapdown integration of the increments is exact, also at low sampling rates
        fs = 2.0
        _, _, v_n, euler_nb, *_ = ap.simulate.trajectory(
            fs, 1000, nav_frame=nav_frame, lever_arm=(1.0, -2.0, 3.0)
        )

        dv, dtheta = ap.simulate.increments(fs, v_n, euler_nb, nav_frame=nav_frame)

        v_est = v_n[0]
        R_est = Rotation.from_matrix(_matrix_from_euler_zyx(euler_nb[0]))
        for i, (dv_i, dtheta_i) in enumerate(zip(dv, dtheta), start=1):
            v_est = v_est + R_est.apply(dv_i) + np.array([0.0, 0.0, g_z]) / fs
            R_est = R_est * Rotation.from_rotvec(dtheta_i)
            R_expect = _matrix_from_euler_zyx(euler_nb[i])
            np.testing.assert_allclose(v_est, v_n[i], atol=1e-10)
            np.testing.assert_allclose(R_est.as_matrix(), R_expect, atol=1e-10)

    def test_array_like(self):
        _, _, v_n, euler_nb, *_ = ap.simulate.trajectory(10.0, 10)

        out = ap.simulate.increments(10.0, v_n.tolist(), euler_nb.tolist())
        out_expect = ap.simulate.increments(10.0, v_n, euler_nb)

        for arr, arr_expect in zip(out, out_expect):
            np.testing.assert_array_equal(arr, arr_expect)

    @pytest.mark.parametrize("fs", [0.0, -10.0])
    def test_fs_raises(self, fs):
        with pytest.raises(ValueError, match="'fs' must be positive"):
            ap.simulate.increments(fs, np.zeros((10, 3)), np.zeros((10, 3)))

    @pytest.mark.parametrize(
        "shape_v, shape_euler",
        [((10, 3), (9, 3)), ((3,), (3,)), ((10, 2), (10, 2)), ((1, 3), (10, 3))],
    )
    def test_shape_raises(self, shape_v, shape_euler):
        with pytest.raises(ValueError, match="must both have shape"):
            ap.simulate.increments(10.0, np.zeros(shape_v), np.zeros(shape_euler))

    @pytest.mark.parametrize("n", [0, 1])
    def test_too_few_samples_raises(self, n):
        with pytest.raises(ValueError, match="At least two samples"):
            ap.simulate.increments(10.0, np.zeros((n, 3)), np.zeros((n, 3)))

    def test_nav_frame_raises(self):
        with pytest.raises(ValueError, match="Unknown navigation frame"):
            ap.simulate.increments(
                10.0, np.zeros((10, 3)), np.zeros((10, 3)), nav_frame="invalid"
            )
