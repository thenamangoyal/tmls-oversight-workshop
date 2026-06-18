# Supervising a coding agent you can't fully check — TMLS 2026 workshop

Hands-on companion to *"Humans + AI: Collaborative Intelligence for Complex Decision-Making"* (TMLS 2026).
Run the supervision story yourself and reproduce the talk's charts — **no API key, no GPU.**

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/thenamangoyal/tmls-oversight-workshop/blob/main/tmls_oversight_workshop.ipynb)

**Thesis:** collaboration between unequal intelligences works only when the stronger one's claims are
reduced to **checks the weaker one can actually run.**

## What's inside
A single notebook, four switch-point sections + a 🎮 playground each:
1. **The problem** — a Game-of-Life run that looks fine but is buggy. *Would you have caught it?*
2. **The technique** — an executable objection (`assert population[60] == 46`) the verifier RUNS; the prompt that makes a weak judge verify.
3. **The loop** — draft → critique → verify → revise (deployment-time, not RL).
4. **The results** — R-B (26%→6%), R-C (route by spot-check, ~22%), R-D (a negative result), R-E (reward-hacking), Part-2 (50%→100%), reproduced from committed data.

The deterministic core (`tmls_workshop`) is pure numpy/matplotlib + committed result data — it imports **no `openai`** and needs **no key, no GPU**.

## How to run
### 🚀 Colab (recommended)
Click the badge → `Runtime → Run all`. Leave the runtime on **CPU** (GPU not required). ~2 minutes.

### 💻 Local
```bash
git clone https://github.com/thenamangoyal/tmls-oversight-workshop.git
cd tmls-oversight-workshop
pip install -e .            # or: pip install -r requirements.txt
jupyter lab tmls_oversight_workshop.ipynb
```

Regenerate the notebook from source: `python build_notebook.py`.

## License
MIT.
