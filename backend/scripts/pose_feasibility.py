#!/usr/bin/env python3
"""Standalone entry point for the Phase 1 pose feasibility experiment.

    python backend/scripts/pose_feasibility.py analyze my_swim.mp4 --out out/run1
    python backend/scripts/pose_feasibility.py sweep   my_swim.mp4
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from swimiq.vision.feasibility import main  # noqa: E402

if __name__ == "__main__":
    main()
