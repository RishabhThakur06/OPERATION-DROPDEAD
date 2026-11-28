"""
Operation DEAD DROP - Autonomous Agent.

Integrates:
- Level 1 Propositional KB (kb_prop.py): exact localized model checking + resolution
- Level 2 First-Order Horn KB (kb_fol.py): unification, forward & backward chaining
- ML & Intel Fusion (intel_ml.py): reliability classifier, SIGINT clustering, LP regression
- BFS safe-path planning + cost-aware calculated risk fallback
"""
from collections import deque
import heapq
import os

from sim import MP, SIZE, DIRS, manhattan, neighbours
from kb_prop import PropositionalKB
from kb_fol import FirstOrderKB, Atom
from intel_ml import IntelEngine


TRACE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "trace.log")


def bfs_path(start, goals, passable, visited=None):
    """
    Shortest path from `start` to any cell in `goals` moving only through `passable` cells.
    Breaks equal-length ties in favor of passing through unvisited cells (free sensor info).
    Returns list of cells [start, ..., goal] or None if unreachable.
    """
    if start in goals:
        return [start]
    if visited is None:
        q = deque([[start]])
        seen = {start}
        while q:
            path = q.popleft()
            cur = path[-1]
            for nxt in neighbours(cur):
                if nxt in seen:
                    continue
                if nxt in goals:
                    return path + [nxt]
                if nxt in passable:
                    seen.add(nxt)
                    q.append(path + [nxt])
        return None

    # Dijkstra with lexicographic cost: (steps, visited_cells_crossed)
    pq = [(0, 0, start, [start])]
    best = {start: (0, 0)}
    while pq:
        steps, vis_cnt, cur, path = heapq.heappop(pq)
        if (steps, vis_cnt) > best.get(cur, (1e9, 1e9)):
            continue
        for nxt in neighbours(cur):
            if nxt in goals:
                return path + [nxt]
            if nxt in passable:
                n_steps = steps + 1
                n_vis = vis_cnt + (1 if nxt in visited else 0)
                cost = (n_steps, n_vis)
                if cost < best.get(nxt, (1e9, 1e9)):
                    best[nxt] = cost
                    heapq.heappush(pq, (n_steps, n_vis, nxt, path + [nxt]))
    return None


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
        self.current_plan = []  # queued cells to step through

    def log(self, msg):
        if self.log_file is not None:
            self.log_file.write(msg + "\n")

    def decide(self, percept):
        self.step_num += 1
        pos = percept["pos"]

        # 1. TELL both KBs
        self.prop_kb.tell(percept)
        fol_new = self.fol_kb.tell_percept(percept)
        fol_sync = self.fol_kb.sync_from_prop_kb(self.prop_kb)
        all_new_fol = fol_new + fol_sync

        # 2. Revise intel against proven KB facts
        dropped = self.intel.revise_with_kb(self.prop_kb)

        self.log(f"--- STEP {self.step_num} | pos={pos} tremor={percept['tremor']} signal={percept['signal']} has_file={percept['has_file']} left={percept['actions_left']} ---")
        self.log(f"TELL: Visited({pos}), Safe_count={len(self.prop_kb.safe)}, Mines_proven={sorted(self.prop_kb.mines)}, File_cands={len(self.prop_kb.file_candidates)}")

        # Log threat level of each surrounding block
        threat_parts = []
        for n in neighbours(pos):
            if n in self.prop_kb.mines:
                threat_parts.append(f"{n}=PROVEN_MINE(1.00)")
            elif n in self.prop_kb.safe:
                threat_parts.append(f"{n}=SAFE(0.00)")
            else:
                kb_p = self.prop_kb.get_mine_prob(n)
                adj = self.intel.get_mine_intel_adjustment(n)
                tot_p = max(0.01, min(0.99, kb_p + adj))
                lvl = "HIGH" if tot_p >= 0.50 else ("MED" if tot_p >= 0.20 else "LOW")
                threat_parts.append(f"{n}={lvl}(p={tot_p:.2f}, kb={kb_p:.2f}, intel={adj:+.2f})")
        self.log("SURROUNDING THREAT: " + " | ".join(threat_parts))

        if all_new_fol:
            sample = ", ".join(f"{atom}[{rname}]" for atom, rname in all_new_fol[:6])
            more = f" (+{len(all_new_fol)-6} more)" if len(all_new_fol) > 6 else ""
            self.log(f"FOL ForwardChain: {sample}{more}")
        for rep in dropped:
            self.log(f"INTEL REVISED (DROPPED {rep['report_id']}): {rep['claim']} at {rep['cell']} -> {rep['drop_reason']}")

        # 3. If carrying the file, extract at MP or BFS home along safe cells
        if percept["has_file"]:
            if pos == MP:
                ok, proof = self.fol_kb.backward_chain(Atom("Retrievable", ()))
                self.log(f"ASK Retrievable()? -> {ok} | Proof: {proof}")
                self.log("ACTION: ('EXTRACT',)")
                return ("EXTRACT",)
            path = bfs_path(pos, {MP}, self.prop_kb.safe)
            if path and len(path) >= 2:
                nxt = path[1]
                ok, proof = self.fol_kb.backward_chain(Atom("Safe", (nxt,)))
                self.log(f"ASK Safe({nxt})? [Returning to MP] -> {ok} | Proof: {proof[-2:]}")
                act = step_direction(pos, nxt)
                self.log(f"ACTION: {act}")
                return act

        # 4. If file location is proven and reachable safely, go directly to it
        if self.prop_kb.proven_file is not None:
            fcell = self.prop_kb.proven_file
            path = bfs_path(pos, {fcell}, self.prop_kb.safe)
            if path and len(path) >= 2:
                nxt = path[1]
                ok_r, proof_r = self.fol_kb.backward_chain(Atom("Retrievable", ()))
                self.log(f"ASK Retrievable()? -> {ok_r} | Proof: {proof_r[-2:]}")
                act = step_direction(pos, nxt)
                self.log(f"ACTION: {act} (heading to proven file {fcell})")
                return act

        # 5. Explore best reachable unvisited safe cell
        safe_unvisited = self.prop_kb.safe - self.prop_kb.visited - self.prop_kb.mines
        best_path = None
        best_score = -1e9
        best_goal = None

        file_cands = self.prop_kb.get_file_candidates()
        sig = percept["signal"]

        # If we have a STRONG/WEAK signal, prioritize safe file candidates directly
        if sig in ("STRONG", "WEAK"):
            safe_cands = safe_unvisited & file_cands
            if safe_cands:
                for goal in safe_cands:
                    path = bfs_path(pos, {goal}, self.prop_kb.safe, self.prop_kb.visited)
                    if path is None:
                        continue
                    dist = len(path) - 1
                    ml_prior = self.intel.get_file_prior(goal)
                    score = 10.0 + 3.0 * ml_prior - dist
                    if score > best_score:
                        best_score = score
                        best_path = path
                        best_goal = goal

        if best_path is None:
            for goal in safe_unvisited:
                path = bfs_path(pos, {goal}, self.prop_kb.safe, self.prop_kb.visited)
                if path is None:
                    continue
                dist = len(path) - 1
                if len(file_cands) > 1:
                    elim = sum(1 for fc in file_cands if manhattan(goal, fc) <= 2)
                else:
                    elim = 0
                in_cands = 4.0 if goal in file_cands else 0.0
                ml_prior = self.intel.get_file_prior(goal)
                # Info gain per step + local momentum bonus to avoid zigzagging
                momentum = 0.35 if dist == 1 else 0.0
                score = (elim * 1.5 + in_cands + 3.0 * ml_prior) / (dist + 0.5) + momentum - 0.35 * dist
                if score > best_score:
                    best_score = score
                    best_path = path
                    best_goal = goal

        if best_path is not None and len(best_path) >= 2:
            nxt = best_path[1]
            ok, proof = self.fol_kb.backward_chain(Atom("Safe", (nxt,)))
            self.log(f"ASK Safe({nxt})? [Target={best_goal}, score={best_score:.2f}] -> {ok} | Proof: {proof[-2:]}")
            act = step_direction(pos, nxt)
            self.log(f"ACTION: {act}")
            return act

        # 6. Calculated risk fallback: no provably safe unvisited cells remain
        risk_candidates = set()
        for sc in self.prop_kb.safe:
            for n in neighbours(sc):
                if n not in self.prop_kb.safe and n not in self.prop_kb.mines:
                    risk_candidates.add(n)

        best_risk_cell = None
        best_risk_path = None
        best_risk_util = -1e9
        best_p_mine = 1.0

        for cand in risk_candidates:
            # Path through safe cells to `cand` (allowing `cand` only as final step)
            path = bfs_path(pos, {cand}, self.prop_kb.safe)
            if path is None:
                continue
            dist = len(path) - 1
            p_mine = self.prop_kb.get_mine_prob(cand) + self.intel.get_mine_intel_adjustment(cand)
            p_mine = max(0.01, min(0.99, p_mine))
            p_file = (1.0 / max(1, len(file_cands)) if cand in file_cands else 0.0) + 0.4 * self.intel.get_file_prior(cand)
            unblock = sum(1 for n in neighbours(cand) if n not in self.prop_kb.safe and n not in self.prop_kb.mines)
            util = -50.0 * p_mine + 30.0 * p_file + 0.5 * unblock - 0.5 * dist
            if util > best_risk_util:
                best_risk_util = util
                best_risk_cell = cand
                best_risk_path = path
                best_p_mine = p_mine

        if best_risk_path is not None and len(best_risk_path) >= 2:
            nxt = best_risk_path[1]
            ok, proof = self.fol_kb.backward_chain(Atom("Safe", (best_risk_cell,)))
            self.log(
                f"ASK Safe({best_risk_cell})? -> {ok} ({proof[0]}). "
                f"RISKY MOVE JUSTIFICATION: P(Mine)={best_p_mine:.3f}, util={best_risk_util:.2f}"
            )
            act = step_direction(pos, nxt)
            self.log(f"ACTION: {act}")
            return act

        # Fallback if somehow trapped
        self.log("ACTION: ('EXTRACT',) [No moves available]")
        return ("EXTRACT",)


def run(sim):
    """Entry point called by run_practice.py and the hackathon scorer."""
    percept = sim.reset()
    with open(TRACE_PATH, "w", encoding="utf-8") as log_f:
        log_f.write(f"=== OPERATION DEAD DROP TRACE | map={sim.name} ===\n")
        agent = DeadDropAgent(sim, log_file=log_f)
        while not percept["mission_over"]:
            action = agent.decide(percept)
            percept = sim.step(action)
        log_f.write(f"=== MISSION END | summary={sim.summary()} ===\n")
