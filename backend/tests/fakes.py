"""Synthetic pose data for tests (no MediaPipe needed)."""
import math

from app.vision.pose import LANDMARKS, FrameResult, LandmarkObs


def frame(i, ts, points: dict, vis: float = 0.95, hidden=()):
    """FrameResult with the given named landmark pixel positions; others unreliable."""
    lms = [LandmarkObs(k, 0.0, 0.0, 0.0, 0.1, 0.1, False) for k in range(33)]
    for name, (x, y) in points.items():
        v = 0.1 if name in hidden else vis
        lms[LANDMARKS[name]] = LandmarkObs(LANDMARKS[name], x, y, 0.0, v, 0.99, v >= 0.5)
    return FrameResult(i, ts, True, lms)


def squat_pose(knee_deg, lean_deg=20.0, side="left", shin=400, thigh=400, torso=500):
    """Side-view squat: shin vertical, thigh rotated back so the knee angle is knee_deg."""
    ankle = (500.0, 1000.0)
    knee = (ankle[0], ankle[1] - shin)
    bend = math.radians(180 - knee_deg)
    hip = (knee[0] - thigh * math.sin(bend), knee[1] - thigh * math.cos(bend))
    lean = math.radians(lean_deg)
    shoulder = (hip[0] + torso * math.sin(lean), hip[1] - torso * math.cos(lean))
    return {f"{side}_ankle": ankle, f"{side}_knee": knee, f"{side}_hip": hip, f"{side}_shoulder": shoulder}


def squat_set(bottoms=(85, 85, 85), fps=15, lean_deg=20.0, rep_s=2.0, pause_s=0.6):
    """Frames for a set of squats reaching the given bottom knee angles."""
    frames, i = [], 0
    def add(knee):
        nonlocal i
        frames.append(frame(i, int(i * 1000 / fps), squat_pose(knee, lean_deg)))
        i += 1
    for _ in range(int(pause_s * fps)):
        add(175)
    for b in bottoms:
        n = int(rep_s * fps)
        for k in range(n):
            add(175 - (175 - b) * (1 - math.cos(2 * math.pi * k / n)) / 2)
        for _ in range(int(pause_s * fps)):
            add(175)
    return frames
