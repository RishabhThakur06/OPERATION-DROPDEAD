# Operation DEAD DROP — Team Submission

Autonomous agent that locates a hidden classified file in a mined 8×8 sector, avoids mines using propositional + first-order logic and ML priors, and extracts the file at the Mission Point `(1, 1)`.

---

## 1. Level 1 Agent & Environment Description (PEAS)

- **Performance Measure:**
  - `+25 XP` for extracting the file at `MP = (1, 1)`
  - `+8 XP` for ending the mission alive
  - `+7 × (actions_left / 100) XP` efficiency bonus (if extracted)
  - Mistake costs: `-50` mine hit, `-30` missed file, `-1` per wasted detour action
- **Environment:** 8×8 grid `(row, col)` with `3–5` hidden mines, `1` hidden file (never co-located), and clear start `(1, 1)`, `(1, 2)`, `(2, 1)`. Pre-mission intel (`intel_live.csv`, `sigint_pings.csv`, `listening_posts.csv`) provides noisy priors.
- **Actuators:** `("MOVE", "N" | "E" | "S" | "W")` and `("EXTRACT",)` within a `100`-action budget.
- **Sensors (Percepts):** `pos`, `tremor` (mine in any 4-neighbour), `signal` (`STRONG` = d=1, `WEAK` = d=2, `NONE` = d>=3 or carrying), `last_result`, `agent_alive`, `has_file`, `actions_left`, `mission_over`.

### Environment Properties
| Property | Classification | Reason |
| :--- | :--- | :--- |
| **Observability** | **Partially Observable** | Only local `tremor` and `signal` at `pos` are sensed; mine/file locations are hidden. |
| **Determinism** | **Deterministic** | Valid moves and `EXTRACT` have exact, non-stochastic outcomes. |
| **Episodic vs Sequential** | **Sequential** | Every move changes `pos`, `actions_left`, `has_file`, and future reachable states. |
| **Static vs Dynamic** | **Static** | Mines and the file do not move while the agent thinks. |
| **Discrete vs Continuous** | **Discrete** | Finite 8×8 grid, discrete percept values, and discrete `100`-step action budget. |
| **Agents** | **Single-Agent** | Only our autonomous agent acts in the sector. |

---

## 2. Architecture & Files
- [`agent.py`](agent.py): Standalone single-file agent containing:
  - **Section 1 (Level 1):** Propositional KB, CNF resolution refutation, and exact connected-component frontier model checking.
  - **Section 2 (Level 2):** First-order Horn KB, unification, indexed forward chaining, and backward chaining with proof trees.
  - **Section 3 (ML & Intel):** `LogisticRegression` intel classifier, `Ridge` distance regressor, `KMeans` SIGINT clustering, and KB belief revision (loads `models/` if present or trains in-memory from `sim.data_path`).
  - **Section 4 (Planner & Gate):** Single-pass Dijkstra planner, budget feasibility, EV risk gate, and `trace.log` writer.
- [`ml_report.md`](ml_report.md) & [`roc_curve.png`](roc_curve.png): One-page ML report with CV metrics, ROC curve, cost-based threshold, and clustering/regression results.
- [`trace.log`](trace.log): Full step-by-step percept, `TELL`, `ASK`, proof, threat, and action trace generated on `map_B` (`47` actions, `53` left).

---

## 3. Team Roles
- **Logic Pair:** Propositional KB (`kb_prop.py`), First-Order Horn rules, unification, forward/backward chaining, and resolution (`kb_fol.py`).
- **ML Pair:** Classifier training, ROC/cost-threshold analysis (`train_models.py`, `ml_report.md`), SIGINT clustering, and listening-post regression (`intel_ml.py`).
- **Integration (All):** Single-pass Dijkstra planner, budget checks, risk gate, and end-to-end verification (`agent.py`).

---

## 4. How to Run
From inside `participants/`:
```bash
python run_practice.py map_A
python run_practice.py map_B --trace
python run_practice.py map_B --danger
```
To re-train the saved models in `models/`:
```bash
python train_models.py
```
