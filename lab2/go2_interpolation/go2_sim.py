"""Простой Unitree Go2: стойка, фиксированная камера, место для MPC.

python go2_sim.py                            # окно на 10 секунд
python go2_sim.py --headless --duration 10    # только физика
MUJOCO_GL=egl python go2_sim.py --video outputs/go2.mp4
"""

import argparse
import math
from pathlib import Path
import time

import mujoco
import numpy as np


SCENE_PATH = Path(__file__).resolve().parent / "scene.xml"
CAMERA_NAME = "fixed"
CONTROL_SUBSTEPS = 5  # Физика 500 Гц, контроллер 100 Гц (каждые 10 мс).
FPS = 30
WIDTH, HEIGHT = 960, 544


def load_simulation():
    """Загрузить сцену и поставить робота в исходную стойку home."""
    model = mujoco.MjModel.from_xml_path(str(SCENE_PATH))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
    mujoco.mj_forward(model, data)
    return model, data


def standing_controller(model, data):
    """ЗАМЕНИТЬ НА MPC: вернуть 12 моментов двигателей, единицы Н·м.

    Здесь только PD для удержания начальной стойки на ровном полу.
    Индексы получаем из модели: порядок суставов и приводов может различаться.
    """
    joint_ids = model.actuator_trnid[:, 0]
    q_indices = model.jnt_qposadr[joint_ids]
    v_indices = model.jnt_dofadr[joint_ids]
    q_reference = model.key("home").qpos[q_indices]
    q = data.qpos[q_indices]
    dq = data.qvel[v_indices]
    return 60.0 * (q_reference - q) - 3.0 * dq


def step_simulation(model, data, controller=standing_controller):
    """Вызвать контроллер один раз и пройти 10 мс физики.

    Пример подключения: step_simulation(model, data, controller=my_mpc).
    Возвращаемые моменты удерживаются между вызовами контроллера.
    """
    torque = np.asarray(controller(model, data), dtype=float)
    if torque.shape != (model.nu,) or not np.isfinite(torque).all():
        raise ValueError(f"Контроллер должен вернуть {model.nu} конечных моментов")
    data.ctrl[:] = np.clip(
        torque, model.actuator_ctrlrange[:, 0], model.actuator_ctrlrange[:, 1]
    )
    for _ in range(CONTROL_SUBSTEPS):
        mujoco.mj_step(model, data)
    # Обновить кинематику и контакты для нового состояния перед следующим MPC.
    mujoco.mj_forward(model, data)


def run_viewer(model, data, duration, controller=standing_controller):
    # Импорт внутри функции: headless-режиму окно и GLFW не нужны.
    import mujoco.viewer

    camera_id = model.camera(CAMERA_NAME).id
    with mujoco.viewer.launch_passive(
        model, data, show_left_ui=False, show_right_ui=False
    ) as viewer:
        while viewer.is_running() and data.time < duration:
            started = time.perf_counter()
            with viewer.lock():
                step_simulation(model, data, controller)
                viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
                viewer.cam.fixedcamid = camera_id
            viewer.sync()
            delay = model.opt.timestep * CONTROL_SUBSTEPS
            time.sleep(max(0.0, delay - (time.perf_counter() - started)))


def run_headless(model, data, duration, video=None, controller=standing_controller):
    """Работает без окна; видео пишется по кадрам, без накопления в памяти."""
    if video is None:
        while data.time < duration - 1e-12:
            step_simulation(model, data, controller)
        return

    import imageio.v2 as imageio

    video = Path(video)
    video.parent.mkdir(parents=True, exist_ok=True)
    with mujoco.Renderer(model, height=HEIGHT, width=WIDTH) as renderer:
        with imageio.get_writer(str(video), fps=FPS, codec="libx264") as writer:
            for frame in range(math.ceil(duration * FPS)):
                while data.time < frame / FPS - 1e-12:
                    step_simulation(model, data, controller)
                renderer.update_scene(data, camera=CAMERA_NAME)
                writer.append_data(renderer.render())
    while data.time < duration - 1e-12:
        step_simulation(model, data, controller)
    print(f"Видео: {video.resolve()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--duration", type=float, default=10.0, help="Время симуляции, с")
    parser.add_argument("--headless", action="store_true", help="Без окна")
    parser.add_argument("--video", type=Path, help="Записать MP4 без окна")
    args = parser.parse_args()
    if not math.isfinite(args.duration) or args.duration <= 0:
        parser.error("--duration должно быть положительным конечным числом")
    if not (SCENE_PATH.parent / "models/unitree_go2/go2.xml").is_file():
        parser.error("Сначала скачайте модель: python download_model.py")

    model, data = load_simulation()
    if args.headless or args.video:
        run_headless(model, data, args.duration, video=args.video)
    else:
        run_viewer(model, data, args.duration)
    print(f"t={data.time:.2f} с; высота корпуса={data.qpos[2]:.3f} м")


if __name__ == "__main__":
    main()
