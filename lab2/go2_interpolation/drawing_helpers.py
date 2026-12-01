import math
from pathlib import Path
import numpy as np
import mujoco
import imageio.v2 as imageio
from PIL import Image, ImageDraw
from scipy.spatial import Delaunay
from go2_sim import CAMERA_NAME
from go2_mpc import snout_position,draw_trail
from lab_helpers import W,H,nose_pixel


def checked_inverse(calibration, interpolator):
    """Проверить область запросов и диапазон команд готового интерполянта."""
    hull=Delaunay(calibration['pixel'])
    lower=calibration['command'].min(axis=0)
    upper=calibration['command'].max(axis=0)
    def inverse(points):
        points=np.asarray(points,dtype=float).reshape(-1,2)
        if not np.all(np.isfinite(points)) or np.any(hull.find_simplex(points)<0):
            raise ValueError('Траектория выходит за калиброванную область')
        result=np.asarray(interpolator(points),dtype=float)
        if result.shape!=points.shape or not np.all(np.isfinite(result)):
            raise ValueError('Интерполятор должен вернуть конечный массив Nx2')
        if np.any(result<lower-1e-6) or np.any(result>upper+1e-6):
            raise ValueError('Предсказанные команды вышли за калибровочный диапазон')
        return result
    return inverse


def screen_path(calibration,shape='heart',scale=.55,points=241):
    phase=np.linspace(0,2*np.pi,points)
    if shape=='heart':
        u=16*np.sin(phase)**3/17
        v=-(13*np.cos(phase)-5*np.cos(2*phase)-2*np.cos(3*phase)-np.cos(4*phase)+2.5)/17
    elif shape=='circle':
        u,v=np.cos(phase),np.sin(phase)
    else:
        raise ValueError('Используйте heart/circle или передайте свою траекторию Nx2')
    center=calibration['pixel'].mean(axis=0)
    half_range=np.ptp(calibration['pixel'],axis=0)/2
    return center+scale*np.column_stack([u,v])*half_range


def draw_frame(experiment,renderer,target_path=None,trail=None):
    renderer.update_scene(experiment.data,camera=CAMERA_NAME)
    draw_trail(renderer.scene,[snout_position(experiment.data)])
    frame=Image.fromarray(renderer.render())
    painter=ImageDraw.Draw(frame)
    if target_path is not None:
        painter.line([tuple(p) for p in target_path],fill=(0,230,255),width=2)
    if trail is not None and len(trail)>1:
        painter.line([tuple(p) for p in trail],fill=(255,70,70),width=2)
    return np.asarray(frame)


def follow_screen_path(experiment,target_path,inverse,period=16.,draw_start=2.1,
                        video_path='go2_drawing.mp4',fps=15):
    target_path=np.asarray(target_path,dtype=float)
    if target_path.ndim!=2 or target_path.shape[1]!=2 or len(target_path)<2:
        raise ValueError('Траектория должна иметь форму Nx2, N>=2')
    commands=inverse(target_path)
    times=np.linspace(0,period,len(target_path))
    def reference(t):
        if t<draw_start:
            blend=.5-.5*np.cos(np.pi*np.clip(t/.8,0,1))
            return commands[0]*blend
        return np.array([np.interp(t-draw_start,times,commands[:,j]) for j in range(2)])
    experiment.reset(reference)
    duration=draw_start+period
    log_time=[];log_pixels=[];log_target=[];log_command=[]
    video_path=Path(video_path);video_path.parent.mkdir(parents=True,exist_ok=True)
    # Запись идёт покадрово: кадры не накапливаются в памяти.
    with mujoco.Renderer(experiment.model,height=H,width=W) as renderer, \
         imageio.get_writer(video_path,fps=fps,codec='libx264',macro_block_size=1) as writer:
        for frame_time in np.arange(math.ceil(duration*fps))/fps:
            while experiment.data.time<frame_time-1e-10:
                experiment.step()
                t=experiment.data.time
                if draw_start<=t<=duration:
                    goal=np.array([np.interp(t-draw_start,times,target_path[:,j]) for j in range(2)])
                    log_time.append(t-draw_start)
                    log_pixels.append(nose_pixel(experiment.model,experiment.data))
                    log_target.append(goal)
                    log_command.append(reference(t))
            writer.append_data(draw_frame(experiment,renderer,target_path,log_pixels))
        while experiment.data.time<duration-1e-10:
            experiment.step()
            t=experiment.data.time
            if t>=draw_start:
                goal=np.array([np.interp(t-draw_start,times,target_path[:,j]) for j in range(2)])
                log_time.append(t-draw_start);log_pixels.append(nose_pixel(experiment.model,experiment.data))
                log_target.append(goal);log_command.append(reference(t))
    return dict(t=np.array(log_time),pixel=np.array(log_pixels),target=np.array(log_target),
                command=np.array(log_command),video_path=str(video_path))
