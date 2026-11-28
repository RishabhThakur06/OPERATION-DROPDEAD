# Operation DEAD DROP — One-Page ML Report

## 1. Intel Reliability Classification (`data/intel_history.csv`, n = 600)
Features: `claim`, `source` (one-hot encoded) and `age_hrs`, `corroborations`, `signal` (standardized) via `scikit-learn` `Pipeline` (`train_models.py`). Evaluated using **5-Fold Stratified Cross-Validation**:

| Model | 5-Fold CV ROC-AUC | Accuracy @ 0.50 | Confusion Matrix `[[TN, FP], [FN, TP]]` |
| :--- | :---: | :---: | :---: |
| **LogisticRegression (Selected)** | **0.8191** | **0.7450** | `[[230, 80], [73, 217]]` |
| RandomForest (`n=200, depth=6`) | 0.8065 | 0.7283 | `[[228, 82], [81, 209]]` |
| GradientBoosting (`n=120, depth=3`) | 0.7660 | 0.6933 | `[[217, 93], [91, 199]]` |
| MLPClassifier (`(32, 16)`) *(Bonus)* | 0.7621 | 0.6933 | `[[215, 95], [89, 201]]` |

**Why LogisticRegression:** Highest CV ROC-AUC (`0.8191`), well-calibrated probabilities, and no overfitting on 600 rows compared to tree ensembles or the `(32, 16)` MLP.

![Intel Reliability ROC Curves (5-Fold CV)](roc_curve.png)

---

## 2. Cost-Based Threshold & Bounded Log-Odds Fusion
From the briefing's cost table (**mine = −50**, **missed file = −30**, **detour = −1**), trusting a false `CLEAR` report is **50×** costlier than an extra detour:

| Threshold $\tau$ | TP | FP | TN | FN | Precision (`TP / (TP+FP)`) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `0.50` | 217 | 80 | 230 | 73 | 0.731 |
| `0.70` | 138 | 31 | 279 | 152 | 0.817 |
| **`0.80` (Clear gate)** | 81 | 16 | 294 | 209 | **0.835** |
| `0.85` | 59 | 9 | 301 | 231 | 0.868 |
| `0.90` | 34 | 3 | 307 | 256 | 0.919 |

- **Hard Logic Beat:** Sensors always override intel (`IntelEngine.revise_with_kb` drops any report contradicted by `PropositionalKB`).
- **Soft Fusion (`intel_ml.py`):** Rather than trusting `CLEAR` as absolute truth, `adjust_mine_prob_odds` caps report accuracy at `0.95` and applies a dampened (`0.5×`), bounded (`±1.5` log-odds) update to the KB's exact `p_kb`, so intel only nudges `p_mine` and never forces `0` or `1`.

---

## 3. Spatial Regression & SIGINT Clustering
1. **Listening-Post Distance Regression (`data/ping_calibration.csv`, n = 200):**
   - `Ridge(alpha=1.0)` with `StandardScaler` on `[strength_dbm, foliage]` predicting `distance`:
   - **5-Fold CV:** **$R^2 = 0.9728$**, **$\text{RMSE} = 0.4748$** grid units.
   - At runtime, `listening_posts.csv` distances are predicted and converted into a Gaussian trilateration heatmap over the 8×8 grid.
2. **SIGINT Clustering (`sigint_pings.csv`, n = 42 pings/map):**
   - `KMeans(n_clusters=3, n_init=10)` groups intercepted `(x, y)` transmissions into density-weighted spatial clusters.
3. **Runtime Use (`agent.py`):** The combined `get_file_prior(cell)` (`0.5 * trilat + 0.35 * sigint + 0.3 * FILE_report`) acts as a minor tie-breaker (`ML_PRIOR_WEIGHT = 0.25`) in exploration scoring and candidate ranking at the risk gate.
