#!/usr/bin/env python3
"""Analyze a local video without the app (handy for testing thresholds).

    python backend/scripts/analyze_video.py squat my_squat.mov --out out/squat1 [--feedback]
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.analysis import analyze_video  # noqa: E402
from app.exercises import EXERCISES  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("exercise", choices=list(EXERCISES))
p.add_argument("video")
p.add_argument("--out", default="out/analysis")
p.add_argument("--model", choices=["lite", "full", "heavy"], default="full")
p.add_argument("--fps", type=float, default=15, help="frames per second to analyze")
p.add_argument("--feedback", action="store_true", help="also call Gemini (needs GEMINI_API_KEY in .env)")
a = p.parse_args()

out = Path(a.out)
res = analyze_video(Path(a.video), a.exercise, out, model=a.model, target_fps=a.fps)
if a.feedback:
    from dotenv import load_dotenv

    from app.feedback import generate_feedback
    load_dotenv(Path(__file__).resolve().parents[2] / ".env")
    res["feedback"] = generate_feedback(res)
(out / "result.json").write_text(json.dumps(res, indent=1))

print(f"\n{res['exercise']}: {res['summary']['rep_count']} reps "
      f"({res['summary']['clean_reps']} without warnings)  side={res['side_used']}")
print("tracking:", {k: v for k, v in res["tracking"].items() if k != "plausibility"})
for r in res["reps"]:
    print(f"  rep {r['index']} @ {r['bottom_ms'] / 1000:.1f}s  {r['metrics']}")
    for f in r["flags"]:
        print(f"      [{f['severity']}] {f['message']}")
for f in res["set_flags"]:
    print(f"  set: {f['message']}")
if "feedback" in res:
    print("\nfeedback source:", res["feedback"]["source"], res["feedback"].get("note", ""))
    print(res["feedback"]["summary"])
print(f"\nWrote {out / 'annotated.mp4'} and {out / 'result.json'}")
