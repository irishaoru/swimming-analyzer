from .base import Exercise
from .lunge import Lunge
from .shoulder_press import ShoulderPress
from .squat import Squat

EXERCISES: dict[str, Exercise] = {e.id: e for e in (Squat(), Lunge(), ShoulderPress())}


def get_exercise(exercise_id: str) -> Exercise:
    try:
        return EXERCISES[exercise_id]
    except KeyError:
        raise ValueError(f"Unknown exercise '{exercise_id}'. Choose one of: {', '.join(EXERCISES)}") from None
