"""Turn measured rep data into coaching feedback with OpenAI.

Design choices:
* OpenAI receives only our measurements and analysis notices (not the video), and is
  told to use nothing else. The numbers come from the deterministic algorithm; the
  model's job is interpretation and coaching language.
* It references reps by number; the server maps rep numbers to timestamps from our
  own rep detection, so the model can't invent moments in the video.
* If no API key is configured or the call fails, a plain rule-based summary is returned
  instead and the response says so.
"""

from __future__ import annotations

import json
import os
from typing import Optional

DEFAULT_MODEL = "gpt-4.1-mini"

SYSTEM_PROMPT = """You are an experienced strength coach reviewing one set of an exercise.
You are given measurements computed by a computer-vision algorithm (2D joint angles from a
single phone camera) and analysis notices. Base every statement ONLY on this data.
Rules:
- Do not invent measurements, reps, or problems that are not in the data.
- If the rep count is unavailable, do not infer a count or comment on individual reps.
- Refer to reps by their number. Quote the relevant measured values.
- Respect the listed limitations (e.g. what can't be seen from this camera angle).
- Respect missing measurements and tracking notices. Assess squat ascent only when both the
  bottom and ascent were tracked reliably.
- If tracking quality is low or no reps were detected, say so plainly and suggest how to
  re-film (camera angle, distance, full body in frame) instead of guessing about form.
- Give one short, actionable cue and one corrective drill per issue.
- Write a brief summary of the set. List up to three short strengths and prioritize at most
  two distinct issues. Make next_focus one concrete action for the next set. Use an empty
  string for next_focus if the measurements do not support a useful action.
- Be encouraging and concise. This is not medical advice; if something suggests pain or
  injury risk, recommend consulting a qualified coach or physiotherapist."""

RESPONSE_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "summary": {"type": "string"},
        "strengths": {"type": "array", "items": {"type": "string"}},
        "issues": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "title": {"type": "string"},
                    "severity": {"type": "string", "enum": ["low", "medium", "high"]},
                    "explanation": {"type": "string"},
                    "reps": {"type": "array", "items": {"type": "integer"}},
                    "cue": {"type": "string"},
                    "drill": {"type": "string"},
                },
                "required": ["title", "severity", "explanation", "reps", "cue", "drill"],
            },
        },
        "next_focus": {"type": "string"},
    },
    "required": ["summary", "strengths", "issues", "next_focus"],
}


def build_prompt_data(analysis: dict) -> dict:
    """The subset of the analysis OpenAI sees (no per-frame series)."""
    return {
        "exercise": analysis["exercise"],
        "camera_view": analysis["camera_view"],
        "rep_count": analysis["summary"]["rep_count"],
        "joint_ranges_deg": {
            name: [min(a for _, a in samples), max(a for _, a in samples)]
            for name, samples in analysis.get("series", {}).items() if samples
        },
        "reps": [{"rep": r["index"], "metrics": r["metrics"],
                  "flags": [{k: f[k] for k in ("code", "message", "value", "threshold")} for f in r["flags"]]}
                 for r in analysis["reps"]],
        "set_flags": [f["message"] for f in analysis["set_flags"]],
        "tracking_quality": {k: v for k, v in analysis["tracking"].items() if k != "plausibility"},
        "limitations": analysis["notes"],
    }


def attach_timestamps(feedback: dict, analysis: dict) -> dict:
    """Keep only rep numbers that exist and add their timestamps for click-to-seek."""
    rep_times = {r["index"]: r["bottom_ms"] for r in analysis["reps"]}
    for issue in feedback.get("issues", []):
        issue["reps"] = [n for n in issue.get("reps", []) if n in rep_times]
        issue["timestamps_ms"] = [rep_times[n] for n in issue["reps"]]
    return feedback


def rule_based_feedback(analysis: dict) -> dict:
    """Fallback without AI: group analysis notices into issues."""
    issues: dict[str, dict] = {}
    for r in analysis["reps"]:
        for f in r["flags"]:
            it = issues.setdefault(f["code"], {"title": f["code"].replace("_", " ").capitalize(),
                                               "severity": "medium" if f["severity"] == "warning" else "low",
                                               "explanation": f["message"], "reps": [], "cue": "", "drill": ""})
            it["reps"].append(r["index"])
    n = analysis["summary"]["rep_count"]
    summary = ("Rep counting is unavailable for this exercise plan." if n is None else
               f"Detected {n} rep{'s' if n != 1 else ''}." if n else
               "No complete reps were detected. Check that your whole body is in frame and the camera angle "
               "matches the instructions.")
    return {"summary": summary, "strengths": [], "issues": list(issues.values()), "next_focus": ""}


def generate_feedback(analysis: dict, api_key: Optional[str] = None, model: Optional[str] = None,
                      client=None) -> dict:
    """Returns {"source": "openai"|"rules", ...feedback}. Never raises for API problems."""
    api_key = api_key or os.environ.get("OPENAI_API_KEY")
    model = model or os.environ.get("OPENAI_MODEL", DEFAULT_MODEL)
    if client is None and not api_key:
        fb = rule_based_feedback(analysis)
        return {"source": "rules", "note": "OPENAI_API_KEY not set; showing rule-based feedback.",
                **attach_timestamps(fb, analysis)}
    try:
        if client is None:
            from openai import OpenAI

            client = OpenAI(api_key=api_key)
        resp = client.responses.create(
            model=model,
            instructions=SYSTEM_PROMPT,
            input="Analyze this set and coach the lifter:\n" + json.dumps(build_prompt_data(analysis)),
            text={"format": {
                "type": "json_schema",
                "name": "coaching_feedback",
                "schema": RESPONSE_SCHEMA,
                "strict": True,
            }},
            store=False,
        )
        fb = json.loads(resp.output_text)
        return {"source": "openai", "model": model, **attach_timestamps(fb, analysis)}
    except Exception as e:  # network, quota, bad key, malformed JSON...
        fb = rule_based_feedback(analysis)
        return {"source": "rules", "note": f"AI feedback unavailable ({type(e).__name__}); showing rule-based feedback.",
                **attach_timestamps(fb, analysis)}
