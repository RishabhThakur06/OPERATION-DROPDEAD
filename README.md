# Operation DEAD DROP - starter kit

Build an agent that finds a hidden classified file in a mined sector and
brings it back to the Mission Point (MP).

## What is in this folder
| File | What it is |
| --- | --- |
| `sim.py` | The battlefield. Do not edit. Its top comment is the full rulebook. |
| `agent.py` | Your agent. Start here. Keep the `run(sim)` signature. |
| `run_practice.py` | Plays your agent on a practice map and draws the result. |
| `maps/map_A`, `maps/map_B` | Practice maps, each with its own intel files. |
| `data/intel_history.csv` | About 600 past intel reports, labelled `accurate` 1/0. |
| `data/ping_calibration.csv` | Past signal readings with known distance and foliage. |

## Run it
```
python run_practice.py map_A
python run_practice.py map_B --trace
```
Python 3 with numpy, pandas, scikit-learn and matplotlib.

## The world in 6 lines
1. 8 x 8 grid, cells are (row, col), row 1 is south. MP is (1,1). The agent starts there.
2. 3-5 mines and 1 file are hidden. MP and its two neighbours are always clear.
3. Stepping on a mine ends the mission. Stepping on the file's cell picks it up.
4. TREMOR = a mine is in one of the 4 neighbouring cells.
5. SIGNAL = STRONG if the file is 1 cell away, WEAK if exactly 2, NONE otherwise.
6. Carry the file to MP and send `("EXTRACT",)`. 100 actions in total.

## Rules of the hackathon
- The knowledge base and inference (TELL/ASK, unification, chaining, resolution)
  must be your own code. No z3, pysat, sympy.logic or pyDatalog.
- scikit-learn is allowed for the machine learning part.
- No LLM or AI service may be called from inside the agent.
- Your agent must work on maps it has never seen. Do not hard-code map A or B.
- The scorer gives your agent 30 seconds per map. If training a model is slow,
  train it beforehand and ship the saved model in your zip.
- Submit a zip containing `agent.py`, your other modules, `trace.log`,
  the one-page ML report and your README, by the code-freeze time.
