"""MPC для Go2.

Управление робособакой при неизменном положении задних конечностей.
Для малых углов модель линейная, поэтому MPC решается через do-mpc. Силы переводятся в моменты
суставов используя якобиан из pinnochio.

python go2_mpc.py --shape heart 
MUJOCO_GL=egl python go2_mpc.py --shape heart --video outputs/heart.mp4
"""

import argparse
import ctypes
import math
import sys
import time
import warnings
from pathlib import Path

# ROS (например Humble) подсовывает свои eigenpy через PYTHONPATH и LD_LIBRARY_PATH,
# с ними pinocchio из venv не импортируется. Убираем пути ROS и заранее грузим
# libeigenpy из venv: так работает и из терминала, и из Jupyter.
sys.path[:] = [p for p in sys.path if not p.startswith("/opt/ros")]
_EIGENPY = Path(sys.prefix) / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}" \
    / "site-packages/cmeel.prefix/lib/libeigenpy.so"
if _EIGENPY.is_file():
    ctypes.CDLL(str(_EIGENPY), mode=ctypes.RTLD_GLOBAL)

import casadi as ca
if hasattr(ca.GlobalOptions, "setNumpyMode"):
    ca.GlobalOptions.setNumpyMode(-1)  
warnings.filterwarnings("ignore", module="do_mpc")
import do_mpc  # noqa: E402
import mujoco
import numpy as np
import pinocchio as pin

from go2_sim import (
    CAMERA_NAME, CONTROL_SUBSTEPS, FPS, HEIGHT, SCENE_PATH, WIDTH,
    load_simulation, step_simulation,
)

MJCF_PATH = SCENE_PATH.parent / "models/unitree_go2/go2.xml"
LEGS = ["FL", "FR", "RL", "RR"]
FOOT_OFFSET = np.array([-0.002, 0.0, -0.213])  # центр стопы из go2.xml
SNOUT = np.array([0.36, 0.0, 0.0])

DT = 0.02        
HORIZON = 10     
COM_HEIGHT = 0.26  # желаемая высота центра масс
MU = 0.6         # коэффициент трения
FZ_MAX = 150.0   # сила на одну ногу
GRAVITY = np.array([0.0, 0.0, -9.81])


def shape_point(shape, s):
    """По форме возвращает траекторию движения в виде (u, v)"""
    a = 2 * math.pi * s
    if shape == "circle":
        return math.sin(a), math.cos(a)
    if shape == "heart":
        u = 16 * math.sin(a) ** 3
        v = 13 * math.cos(a) - 5 * math.cos(2 * a) - 2 * math.cos(3 * a) - math.cos(4 * a)
        return u / 17.0, (v + 2.5) / 17.0
    raise ValueError(shape)


class Reference:
    """
    Рисует фигуру в зависимости от ее формы из начального положения, если находится не в начальном
    то робот сначала возвращается в начальное положение.
    """
    def  __init__(self, shape, period=6.0, amp_yaw=0.25, amp_pitch=0.2, t_start=1.0):
        self.shape, self.period, self.t_start = shape, period, t_start
        self.amp_yaw, self.amp_pitch = amp_yaw, amp_pitch

    def __call__(self, t):
        if t < self.t_start:  
            k = 0.5 - 0.5 * math.cos(math.pi * max(t, 0.0) / self.t_start)
            u, v = shape_point(self.shape, 0.0)
            u, v = k * u, k * v
        else:
            u, v = shape_point(self.shape, ((t - self.t_start) / self.period) % 1.0)
        return -self.amp_pitch * v, self.amp_yaw * u

    def drawing(self, t):
        return t >= self.t_start


class StandingMPC:
    def __init__(self, model, data, reference):
        self.reference = reference
        self.calls = 0
        self.force = np.zeros(12)

        self.pm = pin.buildModelFromMJCF(str(MJCF_PATH), pin.JointModelFreeFlyer())
        self.pm.jointPlacements[1] = pin.SE3.Identity()
        
        for leg in LEGS:
            jid = self.pm.getJointId(f"{leg}_calf_joint")
            self.pm.addFrame(pin.Frame(f"{leg}_foot", jid, 0,
                                       pin.SE3(np.eye(3), FOOT_OFFSET), pin.FrameType.OP_FRAME))
        self.pd = self.pm.createData()
        self.foot_ids = [self.pm.getFrameId(f"{leg}_foot") for leg in LEGS]
        self.act_v = [self.pm.joints[self.pm.getJointId(
            model.joint(model.actuator_trnid[i, 0]).name)].idx_v for i in range(model.nu)]

        q, v = self.pin_state(data)
        pin.ccrba(self.pm, self.pd, q, v)           
        mass = self.pd.Ig.mass
        inertia = self.pd.Ig.inertia                 # оси
        com = pin.centerOfMass(self.pm, self.pd, q)
        pin.framesForwardKinematics(self.pm, self.pd, q)
        feet = [self.pd.oMf[i].translation.copy() for i in self.foot_ids]
        self.com0 = com.copy()

        A = np.eye(12)
        A[0:3, 6:9] = DT * np.eye(3)   
        A[3:6, 9:12] = DT * np.eye(3)  
        B = np.zeros((12, 12))
        inv_inertia = np.linalg.inv(inertia)
        for i, foot in enumerate(feet):
            B[6:9, 3 * i:3 * i + 3] = DT * inv_inertia @ pin.skew(foot - com)
            B[9:12, 3 * i:3 * i + 3] = DT * np.eye(3) / mass
        c = np.zeros(12)
        c[9:12] = DT * GRAVITY
        self.mass, self.inertia, self.feet, self.A, self.B = mass, inertia, feet, A, B

        # A, B выше — модель при yaw = 0 (для наглядности). В MPC учитываем поворот
        # корпуса по yaw: d(rpy)/dt ≈ Rz^T ω, I_мир = Rz I Rz^T. Yaw берём из
        # желаемой траектории (известный параметр), поэтому модель остаётся линейной.
        m = do_mpc.model.Model("discrete")
        x = m.set_variable("_x", "x", (12, 1))
        f = m.set_variable("_u", "f", (12, 1))
        ref = m.set_variable("_tvp", "ref", (12, 1))
        yaw = m.set_variable("_tvp", "yaw")
        cz, sz = ca.cos(yaw), ca.sin(yaw)
        Rz = ca.vertcat(ca.horzcat(cz, -sz, 0), ca.horzcat(sz, cz, 0), ca.horzcat(0, 0, 1))
        moment = ca.DM(np.hstack([pin.skew(foot - com) for foot in feet])) @ f  # Σ r_i × f_i
        x_next = ca.DM(A) @ x + ca.DM(B) @ f + ca.DM(c)
        x_next[0:3] = x[0:3] + DT * Rz.T @ x[6:9]
        x_next[6:9] = x[6:9] + DT * Rz @ ca.DM(inv_inertia) @ Rz.T @ moment
        m.set_rhs("x", x_next)
        Q = np.diag([200, 300, 300,  50, 50, 200,  1, 1, 1,  1, 1, 1])
        err = x - ref
        m.set_expression("lterm", err.T @ ca.DM(Q) @ err + 1e-5 * (f.T @ f))
        m.set_expression("mterm", err.T @ ca.DM(Q) @ err)
        m.setup()

        mpc = do_mpc.controller.MPC(m)
        mpc.settings.n_horizon = HORIZON
        mpc.settings.t_step = DT
        mpc.settings.store_full_solution = False
        mpc.settings.supress_ipopt_output()
        mpc.set_objective(lterm=m.aux["lterm"], mterm=m.aux["mterm"])
        mpc.set_rterm(f=1e-5)

        lower = np.tile([-np.inf, -np.inf, 0.0], 4)
        upper = np.tile([np.inf, np.inf, FZ_MAX], 4)
        mpc.bounds["lower", "_u", "f"] = lower
        mpc.bounds["upper", "_u", "f"] = upper
        fx, fy, fz = f[0::3], f[1::3], f[2::3]  
        mpc.set_nl_cons("friction", ca.vertcat(fx - MU * fz, -fx - MU * fz,
                                               fy - MU * fz, -fy - MU * fz), ub=0)

        tvp = mpc.get_tvp_template()

        def tvp_fun(t_now):
            t_now = float(np.squeeze(t_now))  # do-mpc передаёт время массивом
            for k in range(HORIZON + 1):
                pitch, yaw = self.reference(t_now + k * DT)
                tvp["_tvp", k, "ref"] = np.r_[0.0, pitch, yaw,
                                              self.com0[0], self.com0[1], COM_HEIGHT,
                                              np.zeros(6)]
                tvp["_tvp", k, "yaw"] = yaw
            return tvp

        mpc.set_tvp_fun(tvp_fun)
        mpc.setup()
        mpc.x0 = self.measure(data)
        mpc.set_initial_guess()
        self.mpc = mpc

    def pin_state(self, data):
        """Перевод форматов Mujoco в Pinochio"""
        qpos, qvel = data.qpos, data.qvel
        q = np.r_[qpos[0:3], qpos[4:7], qpos[3], qpos[7:]]
        R = pin.Quaternion(qpos[3], *qpos[4:7]).toRotationMatrix()
        v = np.r_[R.T @ qvel[0:3], qvel[3:6], qvel[6:]]  # в pinocchio лин. скорость локальная
        return q, v

    def measure(self, data):
        """Измерение состояния модели"""
        q, v = self.pin_state(data)
        R = pin.Quaternion(data.qpos[3], *data.qpos[4:7]).toRotationMatrix()
        com = pin.centerOfMass(self.pm, self.pd, q, v)
        return np.r_[pin.rpy.matrixToRpy(R), com, R @ data.qvel[3:6], self.pd.vcom[0]]

    def __call__(self, model, data):
        if self.calls % round(DT / (model.opt.timestep * CONTROL_SUBSTEPS)) == 0:
            self.force = np.asarray(self.mpc.make_step(self.measure(data))).ravel()
        self.calls += 1

        q, _ = self.pin_state(data)
        pin.computeJointJacobians(self.pm, self.pd, q)
        pin.framesForwardKinematics(self.pm, self.pd, q)
        tau_v = np.zeros(self.pm.nv)
        for i, fid in enumerate(self.foot_ids):
            J = pin.getFrameJacobian(self.pm, self.pd, fid, pin.LOCAL_WORLD_ALIGNED)[:3]
            tau_v -= J.T @ self.force[3 * i:3 * i + 3]
        return tau_v[self.act_v]


def snout_position(data):
    return data.body("base").xpos + data.body("base").xmat.reshape(3, 3) @ SNOUT


def draw_trail(scene, trail):
    for p in trail:
        if scene.ngeom >= scene.maxgeom:
            break
        mujoco.mjv_initGeom(scene.geoms[scene.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE,
                            np.array([0.004, 0, 0]), p, np.eye(3).ravel(),
                            np.array([1.0, 0.2, 0.2, 1.0], dtype=np.float32))
        scene.ngeom += 1


def run(shape, duration, video=None):
    model, data = load_simulation()
    reference = Reference(shape)
    controller = StandingMPC(model, data, reference)
    trail = []

    def step():
        step_simulation(model, data, controller)
        if reference.drawing(data.time) and data.time < reference.t_start + reference.period:
            trail.append(snout_position(data).copy())

    if video is None:
        from mujoco import viewer as mj_viewer  # окну нужен GLFW, импорт только здесь
        with mj_viewer.launch_passive(model, data, show_left_ui=False,
                                          show_right_ui=False) as viewer:
            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
            viewer.cam.fixedcamid = model.camera(CAMERA_NAME).id
            while viewer.is_running() and data.time < duration:
                started = time.perf_counter()
                with viewer.lock():
                    step()
                    viewer.user_scn.ngeom = 0
                    draw_trail(viewer.user_scn, trail)
                viewer.sync()
                delay = model.opt.timestep * CONTROL_SUBSTEPS
                time.sleep(max(0.0, delay - (time.perf_counter() - started)))
    else:
        import imageio.v2 as imageio
        video = Path(video)
        video.parent.mkdir(parents=True, exist_ok=True)
        with mujoco.Renderer(model, height=HEIGHT, width=WIDTH) as renderer, \
                imageio.get_writer(str(video), fps=FPS, codec="libx264") as writer:
            for frame in range(math.ceil(duration * FPS)):
                while data.time < frame / FPS - 1e-12:
                    step()
                renderer.update_scene(data, camera=CAMERA_NAME)
                draw_trail(renderer.scene, trail)
                writer.append_data(renderer.render())
        print(f"Видео: {video.resolve()}")
    rpy = pin.rpy.matrixToRpy(data.body("base").xmat.reshape(3, 3))
    print(f"t={data.time:.2f} с; rpy={np.round(rpy, 3)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shape", choices=["circle", "heart"], default="heart")
    parser.add_argument("--duration", type=float, default=8.0)
    parser.add_argument("--video", type=Path, help="Записать MP4 вместо окна")
    args = parser.parse_args()
    run(args.shape, args.duration, args.video)


if __name__ == "__main__":
    main()
