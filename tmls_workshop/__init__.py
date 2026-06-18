"""tmls_workshop — clean-room, dependency-light core for the TMLS supervision workshop notebook.
Pure numpy/matplotlib + committed result data. NO openai, NO API key, NO GPU for the core path.
  gol      — GoL oracle / verifier / bug-bank / digest (the deterministic problem+technique)
  orbit    — Kepler 2-body oracle / verifier / bug-bank (a second invariant: energy)
  physics  — run_vehicle(name, bug): unified vehicle knob (correct vs buggy + caught?)
  charts   — read committed results data/ and render the R-B/R-C/R-D/R-E/Part-2 + with-without figures
"""
from . import gol, orbit, physics, charts  # noqa: F401
__all__ = ["gol", "orbit", "physics", "charts"]
