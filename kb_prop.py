"""
Level 1: Propositional Knowledge Base and Exact Localized Inference.

Implements:
- Propositional CNF clause representation and resolution refutation (own code).
- Percept TELL / ASK interface for Operation DEAD DROP.
- Exact connected-component frontier model checking with global mine bounds (3..5).
"""
from collections import defaultdict
from itertools import combinations
from sim import SIZE, MP, manhattan, neighbours


ALL_CELLS = [(r, c) for r in range(1, SIZE + 1) for c in range(1, SIZE + 1)]
MIN_MINES = 3
MAX_MINES = 5


def sym_mine(cell):
    return f"Mine_{cell[0]}_{cell[1]}"


def sym_file(cell):
    return f"File_{cell[0]}_{cell[1]}"


def resolve(c1, c2):
    """
    Resolve two CNF clauses (frozensets of (symbol, is_pos) tuples).
    Returns a list of resolvents (usually 0 or 1, skipping tautologies).
    """
    resolvents = []
    for lit in c1:
        sym, pos = lit
        comp = (sym, not pos)
        if comp in c2:
            new_c = (c1 - {lit}) | (c2 - {comp})
            # Skip tautologies containing both P and ~P
            syms_pos = {s for s, p in new_c if p}
            syms_neg = {s for s, p in new_c if not p}
            if not (syms_pos & syms_neg):
                resolvents.append(frozenset(new_c))
    return resolvents


def resolution_proves(clauses, query_lit, max_iters=500):
    """
    Propositional resolution refutation:
    Checks if `clauses` |= `query_lit` by adding negated `query_lit`
    and searching for the empty clause.
    Returns (True, proof_steps) or (False, []).
    """
    sym, pos = query_lit
    neg_query = frozenset({(sym, not pos)})
    kb = set(clauses)
    kb.add(neg_query)

    # Track parent clauses for proof reconstruction
    parents = {c: None for c in kb}
    new_clauses = set()
    iters = 0

    while iters < max_iters:
        iters += 1
        clause_list = sorted(kb, key=len)
        n = len(clause_list)
        added = False
        # Prioritize unit clauses (unit resolution)
        for i in range(n):
            for j in range(i + 1, n):
                c1, c2 = clause_list[i], clause_list[j]
                if len(c1) > 2 and len(c2) > 2:
                    continue
                for res in resolve(c1, c2):
                    if len(res) == 0:
                        parents[res] = (c1, c2)
                        return True, _reconstruct_proof(res, parents)
                    if res not in kb and res not in new_clauses:
                        new_clauses.add(res)
                        parents[res] = (c1, c2)
                        added = True
        if not added:
            return False, []
        kb |= new_clauses
        new_clauses.clear()
    return False, []


def _reconstruct_proof(empty_clause, parents):
    """Reconstruct a readable resolution proof trace leading to the empty clause."""
    steps = []
    visited = set()

    def dfs(c):
        if c in visited:
            return
        visited.add(c)
        p = parents.get(c)
        if p is not None:
            c1, c2 = p
            dfs(c1)
            dfs(c2)
            steps.append(f"{_fmt_clause(c1)} + {_fmt_clause(c2)} |- {_fmt_clause(c)}")

    dfs(empty_clause)
    return steps


def _fmt_clause(c):
    if not c:
        return "FALSE (Empty Clause)"
    parts = [s if p else f"~{s}" for s, p in sorted(c)]
    return "(" + " v ".join(parts) + ")"


class PropositionalKB:
    """
    Propositional Knowledge Base for Operation DEAD DROP.
    Maintains proven safe cells, proven mines, file candidates, and
    exact frontier mine probabilities.
    """

    def __init__(self):
        self.visited = set()
        self.safe = {MP, (1, 2), (2, 1)}
        self.mines = set()
        self.file_candidates = set(ALL_CELLS)
        self.proven_file = None

        # Each entry: (origin_cell, set_of_neighbour_cells)
        self.tremor_clauses = []
        self.observations = {}  # cell -> {"tremor": bool, "signal": str}

        # CNF clauses for resolution proofs
        self.cnf_clauses = set()
        for c in self.safe:
            self.cnf_clauses.add(frozenset({(sym_mine(c), False)}))

        # Exact posterior mine probability for unproven cells
        self.mine_probs = {}

    def tell(self, percept):
        """Update KB with a new percept dictionary from sim.reset() or sim.step()."""
        pos = percept["pos"]
        tremor = percept["tremor"]
        signal = percept["signal"]
        has_file = percept["has_file"]

        self.visited.add(pos)
        self.safe.add(pos)
        self.cnf_clauses.add(frozenset({(sym_mine(pos), False)}))
        self.observations[pos] = {"tremor": tremor, "signal": signal}

        if has_file:
            # If we already picked up the file, we know where it was (or it's carried)
            if self.proven_file is None and pos != MP:
                pass
            self.file_candidates.clear()
        else:
            # Stepping on pos without picking up the file means file is not at pos
            self.file_candidates.discard(pos)
            self.cnf_clauses.add(frozenset({(sym_file(pos), False)}))

            # Signal rules
            if signal == "NONE":
                for c in ALL_CELLS:
                    if manhattan(pos, c) <= 2:
                        self.file_candidates.discard(c)
                        self.cnf_clauses.add(frozenset({(sym_file(c), False)}))
            elif signal == "WEAK":
                ring2 = {c for c in ALL_CELLS if manhattan(pos, c) == 2}
                self.file_candidates &= ring2
                self.cnf_clauses.add(frozenset({(sym_file(c), True) for c in ring2}))
            elif signal == "STRONG":
                ring1 = {c for c in ALL_CELLS if manhattan(pos, c) == 1}
                self.file_candidates &= ring1
                self.cnf_clauses.add(frozenset({(sym_file(c), True) for c in ring1}))

        # Tremor rules
        nbrs = neighbours(pos)
        if not tremor:
            for n in nbrs:
                self.safe.add(n)
                self.cnf_clauses.add(frozenset({(sym_mine(n), False)}))
        else:
            # Avoid duplicate tremor clauses for the same origin
            if not any(orig == pos for orig, _ in self.tremor_clauses):
                self.tremor_clauses.append((pos, set(nbrs)))
                self.cnf_clauses.add(frozenset({(sym_mine(n), True) for n in nbrs}))

        self._infer_fixpoint()

    def _infer_fixpoint(self):
        """Run unit propagation + exact component model checking until no new facts emerge."""
        changed = True
        while changed:
            changed = False

            # 1. File-mine mutual exclusion & unique file deduction
            self.file_candidates -= self.mines
            if len(self.file_candidates) == 1 and self.proven_file is None:
                fcell = next(iter(self.file_candidates))
                self.proven_file = fcell
                if fcell not in self.safe:
                    self.safe.add(fcell)
                    self.cnf_clauses.add(frozenset({(sym_mine(fcell), False)}))
                    changed = True

            # 2. Unit propagation on tremor clauses
            active_clauses = []
            for orig, nbrs in self.tremor_clauses:
                if any(n in self.mines for n in nbrs):
                    continue  # Already satisfied
                unknown = [n for n in nbrs if n not in self.safe]
                if len(unknown) == 1:
                    m = unknown[0]
                    if m not in self.mines:
                        self.mines.add(m)
                        self.file_candidates.discard(m)
                        self.cnf_clauses.add(frozenset({(sym_mine(m), True)}))
                        changed = True
                elif len(unknown) > 1:
                    active_clauses.append((orig, set(unknown)))

            # 3. Exact connected-component model checking on remaining frontier
            if active_clauses:
                new_safe, new_mines = self._model_check_frontier(active_clauses)
                for s in new_safe:
                    if s not in self.safe:
                        self.safe.add(s)
                        self.cnf_clauses.add(frozenset({(sym_mine(s), False)}))
                        changed = True
                for m in new_mines:
                    if m not in self.mines:
                        self.mines.add(m)
                        self.file_candidates.discard(m)
                        self.cnf_clauses.add(frozenset({(sym_mine(m), True)}))
                        changed = True
            else:
                self._update_default_probs()

    def _model_check_frontier(self, active_clauses):
        """
        Partition active tremor clauses into connected components and enumerate
        all valid mine assignments per component, respecting global mine bounds (3..5).
        """
        # Build adjacency between frontier cells sharing a tremor clause
        frontier = set()
        adj = defaultdict(set)
        for _, unk in active_clauses:
            frontier |= unk
            unk_list = list(unk)
            for i in range(len(unk_list)):
                for j in range(i + 1, len(unk_list)):
                    adj[unk_list[i]].add(unk_list[j])
                    adj[unk_list[j]].add(unk_list[i])

        # Connected components of frontier cells
        visited_f = set()
        components = []
        for cell in frontier:
            if cell not in visited_f:
                comp = []
                stack = [cell]
                visited_f.add(cell)
                while stack:
                    cur = stack.pop()
                    comp.append(cur)
                    for nxt in adj[cur]:
                        if nxt not in visited_f:
                            visited_f.add(nxt)
                            stack.append(nxt)
                components.append(comp)

        unknown_outside = len(set(ALL_CELLS) - self.safe - self.mines - frontier)
        min_rem = max(0, MIN_MINES - len(self.mines))
        max_rem = MAX_MINES - len(self.mines)
        total_unk = len(set(ALL_CELLS) - self.safe - self.mines)
        p_prior = min(0.5, max(0.01, (4.0 - len(self.mines)) / max(1, total_unk)))

        # Solve each component independently (by mine count k)
        comp_solutions = []  # list of dict[k -> list[frozenset of mine cells]]
        for comp in components:
            comp_set = set(comp)
            comp_clauses = [unk for _, unk in active_clauses if unk <= comp_set]
            sols_by_k = defaultdict(list)

            # If component is small (<= 16 cells), enumerate with backtracking
            if len(comp) <= 16:
                self._backtrack_component(comp, 0, set(), comp_clauses, max_rem, sols_by_k)
            else:
                # Fallback heuristic if a component ever grows very large
                comp_solutions.append(None)
                continue
            comp_solutions.append(sols_by_k)

        new_safe = set()
        new_mines = set()
        self._update_default_probs()

        if any(s is None for s in comp_solutions):
            return new_safe, new_mines

        # Combine components respecting global mine bounds [min_rem, max_rem]
        # and Bayesian prior weight p^k * (1-p)^(|comp|-k)
        for idx, comp in enumerate(components):
            other_counts = {0: 1.0}
            for j, sols_j in enumerate(comp_solutions):
                if j == idx:
                    continue
                n_j = len(components[j])
                nxt_counts = defaultdict(float)
                for c_sum, ways_w in other_counts.items():
                    for k_j, lst_j in sols_j.items():
                        if c_sum + k_j <= max_rem:
                            prior_j = (p_prior ** k_j) * ((1.0 - p_prior) ** (n_j - k_j))
                            nxt_counts[c_sum + k_j] += ways_w * len(lst_j) * prior_j
                other_counts = nxt_counts

            n_i = len(comp)
            valid_weighted = []
            for k_i, lst_i in comp_solutions[idx].items():
                prior_i = (p_prior ** k_i) * ((1.0 - p_prior) ** (n_i - k_i))
                weight = 0.0
                for c_other, ways_w in other_counts.items():
                    tot_f = k_i + c_other
                    if tot_f <= max_rem and (tot_f + unknown_outside) >= min_rem:
                        weight += ways_w * prior_i
                if weight > 0:
                    for assn in lst_i:
                        valid_weighted.append((assn, weight))

            total_w = sum(w for _, w in valid_weighted)
            if total_w > 0:
                for cell in comp:
                    mine_w = sum(w for assn, w in valid_weighted if cell in assn)
                    prob = mine_w / total_w
                    self.mine_probs[cell] = prob
                    if mine_w == 0:
                        new_safe.add(cell)
                    elif mine_w == total_w:
                        new_mines.add(cell)

        return new_safe, new_mines

    def _backtrack_component(self, comp, idx, chosen, clauses, max_mines, sols_by_k):
        if len(chosen) > max_mines:
            return
        # Prune if any clause has all its cells decided and none chosen
        decided = set(comp[:idx])
        for cl in clauses:
            if not (cl & chosen) and (cl <= decided):
                return
        if idx == len(comp):
            sols_by_k[len(chosen)].append(frozenset(chosen))
            return
        cell = comp[idx]
        # Branch 1: cell is safe
        self._backtrack_component(comp, idx + 1, chosen, clauses, max_mines, sols_by_k)
        # Branch 2: cell is mine
        chosen.add(cell)
        self._backtrack_component(comp, idx + 1, chosen, clauses, max_mines, sols_by_k)
        chosen.remove(cell)

    def _update_default_probs(self):
        """Set baseline prior probability for non-frontier unknown cells."""
        unknown = set(ALL_CELLS) - self.safe - self.mines
        avg_rem = max(0.0, 4.0 - len(self.mines))
        base_p = min(1.0, avg_rem / len(unknown)) if unknown else 0.0
        for c in ALL_CELLS:
            if c in self.safe:
                self.mine_probs[c] = 0.0
            elif c in self.mines:
                self.mine_probs[c] = 1.0
            elif c not in self.mine_probs:
                self.mine_probs[c] = base_p

    # ---- ASK interface -------------------------------------------------
    def is_safe(self, cell):
        return cell in self.safe

    def is_mine(self, cell):
        return cell in self.mines

    def get_safe_cells(self):
        return set(self.safe)

    def get_mines(self):
        return set(self.mines)

    def get_file_candidates(self):
        return set(self.file_candidates)

    def get_mine_prob(self, cell):
        return self.mine_probs.get(cell, 0.1)

    def prove_cell_resolution(self, cell, is_mine=False):
        """Attempt to prove Mine_r_c or ~Mine_r_c using propositional resolution."""
        return resolution_proves(self.cnf_clauses, (sym_mine(cell), is_mine))
