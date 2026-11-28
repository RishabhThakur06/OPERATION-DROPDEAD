"""
Operation DEAD DROP - Autonomous Agent.

Integrates:
- Level 1 Propositional KB (kb_prop.py): exact localized model checking + resolution
- Level 2 First-Order Horn KB (kb_fol.py): unification, forward & backward chaining
- ML & Intel Fusion (intel_ml.py): reliability classifier, SIGINT clustering, LP regression
- Single-pass Dijkstra safe-path planning, budget feasibility, and expected-value risk gate
"""
import heapq
import os

from sim import MP, DIRS, manhattan, neighbours
from kb_prop import PropositionalKB
from kb_fol import FirstOrderKB, Atom
from intel_ml import IntelEngine


TRACE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "trace.log")

# ---- Named Planning & Risk Constants -----------------------------------------
BUDGET_SLACK = 2            # Safety margin (actions) reserved beyond shortest round-trip
ELIM_WEIGHT = 1.0           # Weight per expected file candidate eliminated on exploration
IS_FILE_WEIGHT = 1.0        # Weight for probability that the explored goal itself holds the file
ML_PRIOR_WEIGHT = 0.25      # Minor tie-breaker weight for ML clustering/regression file prior
INTEL_ODDS_WEIGHT = 0.5     # Dampening factor on intel log-odds likelihood ratio
MAX_INTEL_LOG_ODDS = 1.5    # Cap on total intel log-odds shift so intel never forces p=0 or p=1
SCORE_EXTRACT = 25.0        # Briefing XP for extracting the file at MP
SCORE_ALIVE = 8.0           # Briefing XP for ending the mission alive
SCORE_EFFICIENCY = 7.0      # Max briefing efficiency XP (7 * actions_left / 100 on extraction)
GAMBLE_FINISH_Q = 0.55      # Stated probability estimate of completing extraction after surviving a gamble


def dijkstra_safe(source, passable, tie_set, prefer_in_tie=False):
    """
    Single-source Dijkstra from `source` over `passable` cells.
    Returns (dist, parent) dictionaries.

    When `prefer_in_tie=False` (exploring), equal-step ties prefer crossing
    unvisited safe cells because they provide free sensor readings.
    When `prefer_in_tie=True` (returning to MP), equal-step ties prefer
    already-visited cells.
    """
    dist = {source: 0}
    best_cost = {source: (0, 0)}
    parent = {source: None}
    pq = [(0, 0, source)]

    while pq:
        steps, tie_cost, cur = heapq.heappop(pq)
        if (steps, tie_cost) > best_cost.get(cur, (10**9, 10**9)):
            continue
        for nxt in neighbours(cur):
            if nxt not in passable:
                continue
            n_steps = steps + 1
            in_tie = nxt in tie_set
            step_tie = (-1 if in_tie else 0) if prefer_in_tie else (1 if in_tie else 0)
            n_cost = (n_steps, tie_cost + step_tie)
            if n_cost < best_cost.get(nxt, (10**9, 10**9)):
                best_cost[nxt] = n_cost
                dist[nxt] = n_steps
                parent[nxt] = cur
                heapq.heappush(pq, (n_steps, tie_cost + step_tie, nxt))

    return dist, parent


def reconstruct_first_step(parent, source, target):
    """Walk parent pointers from `target` back to `source` and return the first step."""
    cur = target
    while cur is not None and parent.get(cur) != source:
        cur = parent.get(cur)
    return cur


def step_direction(src, dst):
    """Return ('MOVE', dir_str) to step from adjacent `src` to `dst`."""
    dr = dst[0] - src[0]
    dc = dst[1] - src[1]
    for d, (ddr, ddc) in DIRS.items():
        if (dr, dc) == (ddr, ddc):
            return ("MOVE", d)
    raise ValueError(f"Non-adjacent step {src} -> {dst}")


class DeadDropAgent:
    def __init__(self, sim, log_file=None):
        self.sim = sim
        self.prop_kb = PropositionalKB()
        self.fol_kb = FirstOrderKB()
        self.intel = IntelEngine(sim)
        self.log_file = log_file
        self.step_num = 0

    def log(self, msg):
        if self.log_file is not None:
            self.log_file.write(msg + "\n")

    def decide(self, percept):
        self.step_num += 1
        pos = percept["pos"]
        left = percept["actions_left"]

        # 1. TELL both KBs
        self.prop_kb.tell(percept)
        fol_new = self.fol_kb.tell_percept(percept)
        fol_sync = self.fol_kb.sync_from_prop_kb(self.prop_kb)
        all_new_fol = fol_new + fol_sync

        # 2. Revise intel against proven KB facts
        dropped = self.intel.revise_with_kb(self.prop_kb)

        self.log(
            f"--- STEP {self.step_num} | pos={pos} tremor={percept['tremor']} "
            f"signal={percept['signal']} has_file={percept['has_file']} left={left} ---"
        )
        self.log(
            f"TELL: Visited({pos}), Safe_count={len(self.prop_kb.safe)}, "
            f"Mines_proven={sorted(self.prop_kb.mines)}, File_cands={len(self.prop_kb.file_candidates)}"
        )

        # Log threat level of each surrounding block
        threat_parts = []
        for n in neighbours(pos):
            if n in self.prop_kb.mines:
                threat_parts.append(f"{n}=PROVEN_MINE(1.00)")
            elif n in self.prop_kb.safe:
                threat_parts.append(f"{n}=SAFE(0.00)")
            else:
                kb_p = self.prop_kb.get_mine_prob(n)
                tot_p = self.intel.adjust_mine_prob_odds(kb_p, n, INTEL_ODDS_WEIGHT, MAX_INTEL_LOG_ODDS)
                adj = tot_p - kb_p
                lvl = "HIGH" if tot_p >= 0.50 else ("MED" if tot_p >= 0.20 else "LOW")
                threat_parts.append(f"{n}={lvl}(p={tot_p:.2f}, kb={kb_p:.2f}, intel={adj:+.2f})")
        self.log("SURROUNDING THREAT: " + " | ".join(threat_parts))

        if all_new_fol:
            sample = ", ".join(f"{atom}[{rname}]" for atom, rname in all_new_fol[:6])
            more = f" (+{len(all_new_fol)-6} more)" if len(all_new_fol) > 6 else ""
            self.log(f"FOL ForwardChain: {sample}{more}")
        for rep in dropped:
            self.log(
                f"INTEL REVISED (DROPPED {rep['report_id']}): {rep['claim']} at {rep['cell']} -> {rep['drop_reason']}"
            )

        # Single planning pass: Dijkstra from MP (for return distances & return route)
        # On return, break equal-step ties toward already-visited cells.
        dist_mp, parent_mp = dijkstra_safe(MP, self.prop_kb.safe, self.prop_kb.visited, prefer_in_tie=True)

        # 3. Return trip (skip explore logic while carrying)
        if percept["has_file"]:
            if pos == MP:
                ok, proof = self.fol_kb.backward_chain(Atom("Retrievable", ()))
                self.log(f"ASK Retrievable()? -> {ok} | Proof: {proof}")
                self.log("ACTION: ('EXTRACT',)")
                return ("EXTRACT",)
            if pos in dist_mp and dist_mp[pos] + 1 <= left:
                nxt = parent_mp[pos]
                ok, proof = self.fol_kb.backward_chain(Atom("Safe", (nxt,)))
                self.log(f"ASK Safe({nxt})? [Returning to MP, dist={dist_mp[pos]}] -> {ok} | Proof: {proof[-2:]}")
                act = step_direction(pos, nxt)
                self.log(f"ACTION: {act}")
                return act
            self.log(f"BUDGET INFEASIBLE (Carrying): dist_MP={dist_mp.get(pos)} + 1 > left={left}. Stopping.")
            return None

        # Single planning pass: Dijkstra from pos over safe cells
        # Break equal-step ties toward unvisited safe cells (free sensor readings).
        dist_pos, parent_pos = dijkstra_safe(pos, self.prop_kb.safe, self.prop_kb.visited, prefer_in_tie=False)

        # 4. If file location is proven, go only if budget-feasible
        if self.prop_kb.proven_file is not None:
            fcell = self.prop_kb.proven_file
            if fcell in dist_pos and fcell in dist_mp:
                needed = dist_pos[fcell] + dist_mp[fcell] + 1
                if needed <= left:
                    nxt = reconstruct_first_step(parent_pos, pos, fcell)
                    if nxt is not None:
                        ok_r, proof_r = self.fol_kb.backward_chain(Atom("Retrievable", ()))
                        self.log(f"ASK Retrievable()? -> {ok_r} | Proof: {proof_r[-2:]}")
                        act = step_direction(pos, nxt)
                        self.log(f"ACTION: {act} (heading to proven file {fcell}, needed={needed} <= left={left})")
                        return act
                else:
                    self.log(
                        f"BUDGET REJECTED (Proven file {fcell}): "
                        f"dist(pos,file)={dist_pos[fcell]} + dist_MP={dist_mp[fcell]} + 1 = {needed} > left={left}"
                    )
            else:
                self.log(f"UNREACHABLE (Proven file {fcell}): unreachable over safe cells.")

        # 5. Explore best reachable, budget-feasible unvisited safe cell
        safe_unvisited = self.prop_kb.safe - self.prop_kb.visited - self.prop_kb.mines
        file_cands = self.prop_kb.get_file_candidates()
        n_cands = max(1, len(file_cands))
        sig = percept["signal"]

        def feasible(goal, slack):
            d = dist_pos.get(goal)
            h = dist_mp.get(goal)
            return d is not None and h is not None and d > 0 and d + h + 1 <= left - slack

        reachable = {g for g in safe_unvisited if feasible(g, BUDGET_SLACK)}
        if not reachable and safe_unvisited:
            # Retry once with slack=0 so BUDGET_SLACK never triggers a premature gamble
            reachable = {g for g in safe_unvisited if feasible(g, 0)}

        # Narrow to file candidates only if at least one of them is reachable and feasible.
        narrowed = (reachable & file_cands) if sig in ("STRONG", "WEAK") else set()
        candidate_pool = narrowed or reachable

        best_goal = None
        best_score = -1e9

        for goal in candidate_pool:
            d_pos = dist_pos[goal]
            p_is_file = (1.0 / n_cands) if goal in file_cands else 0.0
            expected_elim = sum(1 for fc in file_cands if manhattan(goal, fc) <= 2) if len(file_cands) > 1 else 0.0
            ml_prior = self.intel.get_file_prior(goal)
            score = (ELIM_WEIGHT * expected_elim + IS_FILE_WEIGHT * p_is_file + ML_PRIOR_WEIGHT * ml_prior) / d_pos

            if score > best_score:
                best_score = score
                best_goal = goal

        if best_goal is not None:
            nxt = reconstruct_first_step(parent_pos, pos, best_goal)
            ok, proof = self.fol_kb.backward_chain(Atom("Safe", (nxt,)))
            self.log(f"ASK Safe({nxt})? [Target={best_goal}, ev_per_step={best_score:.3f}] -> {ok} | Proof: {proof[-2:]}")
            act = step_direction(pos, nxt)
            self.log(f"ACTION: {act}")
            return act

        # 6. Calculated-risk gate: no provably safe, budget-feasible unvisited cell remains.
        # Payoff model (from briefing scoring: Extract=25, Alive=8, Efficiency=7*left/100):
        #   value_stop   = SCORE_ALIVE (8.0: end alive without file)
        #   death_outcome = 0.0 (mine destroys agent: 0 XP)
        #   survive_val  = q * (SCORE_EXTRACT + SCORE_ALIVE + SCORE_EFFICIENCY * est_left / 100) + (1 - q) * SCORE_ALIVE
        #   value_gamble = p_mine * death_outcome + (1 - p_mine) * survive_val
        # Take the gamble iff value_gamble > value_stop.
        value_stop = SCORE_ALIVE
        best_risk = None  # tuple: (value_gamble, is_file_cand, unblock, cand, nxt, p_kb, intel_adj, p_mine)

        risk_cells = set()
        for sc in self.prop_kb.safe:
            if sc not in dist_pos or sc not in dist_mp:
                continue
            for n in neighbours(sc):
                if n not in self.prop_kb.safe and n not in self.prop_kb.mines:
                    risk_cells.add(n)

        for cand in risk_cells:
            # Find best reachable, budget-feasible safe neighbour to step from
            best_nbr = None
            best_d_pos = 10**9
            best_d_mp = 10**9
            for nbr in neighbours(cand):
                if nbr in self.prop_kb.safe and nbr in dist_pos and nbr in dist_mp:
                    d_to_cand = dist_pos[nbr] + 1
                    d_home = dist_mp[nbr] + 1
                    if d_to_cand + d_home + 1 <= left:
                        if d_to_cand < best_d_pos:
                            best_d_pos = d_to_cand
                            best_d_mp = d_home
                            best_nbr = nbr
            if best_nbr is None:
                continue

            p_kb = self.prop_kb.get_mine_prob(cand)
            p_mine = self.intel.adjust_mine_prob_odds(p_kb, cand, INTEL_ODDS_WEIGHT, MAX_INTEL_LOG_ODDS)
            intel_adj = p_mine - p_kb

            est_left = max(0, left - (best_d_pos + best_d_mp + 1))
            win_val = SCORE_EXTRACT + SCORE_ALIVE + SCORE_EFFICIENCY * (est_left / 100.0)
            survive_val = GAMBLE_FINISH_Q * win_val + (1.0 - GAMBLE_FINISH_Q) * SCORE_ALIVE
            value_gamble = (1.0 - p_mine) * survive_val

            is_fc = 1 if cand in file_cands else 0
            unblock = sum(1 for nn in neighbours(cand) if nn not in self.prop_kb.safe and nn not in self.prop_kb.mines)

            # Determine next step toward cand (either cand itself if adjacent, or best_nbr)
            nxt = cand if best_nbr == pos else reconstruct_first_step(parent_pos, pos, best_nbr)
            rank = (value_gamble, is_fc, unblock)
            if best_risk is None or rank > best_risk[:3]:
                best_risk = (value_gamble, is_fc, unblock, cand, nxt, p_kb, intel_adj, p_mine)

        if best_risk is not None and best_risk[0] > value_stop:
            value_gamble, is_fc, unblock, cand, nxt, p_kb, intel_adj, p_mine = best_risk
            ok, proof = self.fol_kb.backward_chain(Atom("Safe", (cand,)))
            self.log(
                f"RISK GATE PASSED: cand={cand} p_kb={p_kb:.3f} intel_adj={intel_adj:+.3f} "
                f"p_mine={p_mine:.3f} value_stop={value_stop:.2f} value_gamble={value_gamble:.2f} "
                f"file_cand={bool(is_fc)} unblock={unblock} | ASK Safe({cand})? -> {ok} ({proof[0]})"
            )
            act = step_direction(pos, nxt)
            self.log(f"ACTION: {act}")
            return act

        # No candidate passes the gate (or none budget-feasible): stop cleanly.
        # Note: in sim.step(), sending ("EXTRACT",) while not carrying returns "NO_FILE"
        # and burns 1 action without ending the mission; returning None stops run(sim)
        # immediately while preserving agent_alive=True (8 XP).
        if best_risk is not None:
            value_gamble, _, _, cand, _, p_kb, intel_adj, p_mine = best_risk
            ok, proof = self.fol_kb.backward_chain(Atom("Safe", (cand,)))
            self.log(
                f"RISK GATE REJECTED (STOPPING): best_cand={cand} p_kb={p_kb:.3f} "
                f"intel_adj={intel_adj:+.3f} p_mine={p_mine:.3f} "
                f"value_stop={value_stop:.2f} >= value_gamble={value_gamble:.2f} | {proof[0]}"
            )
        else:
            self.log("RISK GATE REJECTED (STOPPING): no reachable budget-feasible candidates.")
        return None


def run(sim):
    """Entry point called by run_practice.py and the hackathon scorer."""
    percept = sim.reset()
    with open(TRACE_PATH, "w", encoding="utf-8") as log_f:
        log_f.write(f"=== OPERATION DEAD DROP TRACE | map={sim.name} ===\n")
        agent = DeadDropAgent(sim, log_file=log_f)
        while not percept["mission_over"]:
            action = agent.decide(percept)
            if action is None:
                break
            percept = sim.step(action)
        log_f.write(f"=== MISSION END | summary={sim.summary()} ===\n")
