"""Operation DEAD DROP autonomous agent."""
from collections import defaultdict
import heapq
from itertools import count
import math
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from sim import SIZE, MP, DIRS, manhattan, neighbours


TRACE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "trace.log")
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")

BUDGET_SLACK = 2
ELIM_WEIGHT = 1.0
IS_FILE_WEIGHT = 1.0
ML_PRIOR_WEIGHT = 0.25
INTEL_ODDS_WEIGHT = 0.5
MAX_INTEL_LOG_ODDS = 1.5
SCORE_EXTRACT = 25.0
SCORE_ALIVE = 8.0
SCORE_EFFICIENCY = 7.0
GAMBLE_FINISH_Q = 0.55

ALL_CELLS = [(r, c) for r in range(1, SIZE + 1) for c in range(1, SIZE + 1)]
MIN_MINES = 3
MAX_MINES = 5



def sym_mine(cell):
    return f"Mine_{cell[0]}_{cell[1]}"


def sym_file(cell):
    return f"File_{cell[0]}_{cell[1]}"


def resolve(c1, c2):
    """Resolve two CNF clauses into non-tautological resolvents."""
    resolvents = []
    for lit in c1:
        sym, pos = lit
        comp = (sym, not pos)
        if comp in c2:
            new_c = (c1 - {lit}) | (c2 - {comp})
            syms_pos = {s for s, p in new_c if p}
            syms_neg = {s for s, p in new_c if not p}
            if not (syms_pos & syms_neg):
                resolvents.append(frozenset(new_c))
    return resolvents


def resolution_proves(clauses, query_lit, max_iters=500):
    """Run resolution refutation to check if clauses entail query_lit."""
    sym, pos = query_lit
    neg_query = frozenset({(sym, not pos)})
    kb = set(clauses)
    kb.add(neg_query)

    parents = {c: None for c in kb}
    new_clauses = set()
    iters = 0

    while iters < max_iters:
        iters += 1
        clause_list = sorted(kb, key=len)
        n = len(clause_list)
        added = False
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
    """Tracks proven safe cells, mines, file candidates, and frontier probabilities."""

    def __init__(self):
        self.visited = set()
        self.safe = {MP, (1, 2), (2, 1)}
        self.mines = set()
        self.file_candidates = set(ALL_CELLS)
        self.proven_file = None

        self.tremor_clauses = []
        self.observations = {}
        self.cnf_clauses = set()
        for c in self.safe:
            self.cnf_clauses.add(frozenset({(sym_mine(c), False)}))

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
            self.file_candidates.clear()
        else:
            self.file_candidates.discard(pos)
            self.cnf_clauses.add(frozenset({(sym_file(pos), False)}))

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

        nbrs = neighbours(pos)
        if not tremor:
            for n in nbrs:
                self.safe.add(n)
                self.cnf_clauses.add(frozenset({(sym_mine(n), False)}))
        else:
            if not any(orig == pos for orig, _ in self.tremor_clauses):
                self.tremor_clauses.append((pos, set(nbrs)))
                self.cnf_clauses.add(frozenset({(sym_mine(n), True) for n in nbrs}))

        self._infer_fixpoint()

    def _infer_fixpoint(self):
        """Run unit propagation + exact component model checking until fixpoint."""
        changed = True
        while changed:
            changed = False

            self.file_candidates -= self.mines
            if len(self.file_candidates) == 1 and self.proven_file is None:
                fcell = next(iter(self.file_candidates))
                self.proven_file = fcell
                if fcell not in self.safe:
                    self.safe.add(fcell)
                    self.cnf_clauses.add(frozenset({(sym_mine(fcell), False)}))
                    changed = True

            active_clauses = []
            for orig, nbrs in self.tremor_clauses:
                if any(n in self.mines for n in nbrs):
                    continue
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
        """Solve coupled tremor frontier components with global mine bounds (3..5)."""
        frontier = set()
        adj = defaultdict(set)
        for _, unk in active_clauses:
            frontier |= unk
            unk_list = list(unk)
            for i in range(len(unk_list)):
                for j in range(i + 1, len(unk_list)):
                    adj[unk_list[i]].add(unk_list[j])
                    adj[unk_list[j]].add(unk_list[i])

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

        comp_solutions = []
        for comp in components:
            comp_set = set(comp)
            comp_clauses = [unk for _, unk in active_clauses if unk <= comp_set]
            sols_by_k = defaultdict(list)

            if len(comp) <= 16:
                self._backtrack_component(comp, 0, set(), comp_clauses, max_rem, sols_by_k)
            else:
                comp_solutions.append(None)
                continue
            comp_solutions.append(sols_by_k)

        new_safe = set()
        new_mines = set()
        self._update_default_probs()

        if any(s is None for s in comp_solutions):
            return new_safe, new_mines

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
        decided = set(comp[:idx])
        for cl in clauses:
            if not (cl & chosen) and (cl <= decided):
                return
        if idx == len(comp):
            sols_by_k[len(chosen)].append(frozenset(chosen))
            return
        cell = comp[idx]
        self._backtrack_component(comp, idx + 1, chosen, clauses, max_mines, sols_by_k)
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



_std_counter = count(1)


class Var:
    """First-order logic variable."""
    __slots__ = ("name",)

    def __init__(self, name):
        self.name = name

    def __repr__(self):
        return f"?{self.name}"

    def __eq__(self, other):
        return isinstance(other, Var) and self.name == other.name

    def __hash__(self):
        return hash(("Var", self.name))


class Atom:
    """First-order predicate atom, e.g., Atom('Safe', ((3, 4),))."""
    __slots__ = ("pred", "args")

    def __init__(self, pred, args=()):
        self.pred = pred
        self.args = tuple(args)

    def __repr__(self):
        if not self.args:
            return f"{self.pred}()"
        args_str = ", ".join(str(a) for a in self.args)
        return f"{self.pred}({args_str})"

    def __eq__(self, other):
        return isinstance(other, Atom) and self.pred == other.pred and self.args == other.args

    def __hash__(self):
        return hash((self.pred, self.args))


class HornClause:
    """First-order definite Horn clause: head <= body_1 ^ body_2 ^ ..."""
    __slots__ = ("head", "body", "name")

    def __init__(self, head, body=(), name=""):
        self.head = head
        self.body = tuple(body)
        self.name = name

    def __repr__(self):
        if not self.body:
            return str(self.head)
        body_str = " & ".join(str(b) for b in self.body)
        return f"{self.head} <= {body_str}"


def is_var(x):
    return isinstance(x, Var)


def occur_check(var, x, theta):
    if var == x:
        return True
    if is_var(x) and x in theta:
        return occur_check(var, theta[x], theta)
    if isinstance(x, Atom):
        return any(occur_check(var, a, theta) for a in x.args)
    return False


def unify_var(var, x, theta):
    if var in theta:
        return unify(theta[var], x, theta)
    if is_var(x) and x in theta:
        return unify(var, theta[x], theta)
    if occur_check(var, x, theta):
        return None
    new_theta = dict(theta)
    new_theta[var] = x
    return new_theta


def unify(x, y, theta=None):
    """Unify two terms or atoms under substitution `theta`. Returns dict or None."""
    if theta is None:
        theta = {}
    if x == y:
        return theta
    if is_var(x):
        return unify_var(x, y, theta)
    if is_var(y):
        return unify_var(y, x, theta)
    if isinstance(x, Atom) and isinstance(y, Atom):
        if x.pred != y.pred or len(x.args) != len(y.args):
            return None
        for a, b in zip(x.args, y.args):
            theta = unify(a, b, theta)
            if theta is None:
                return None
        return theta
    return None


def subst(theta, expr):
    """Apply substitution `theta` to a term or Atom."""
    if is_var(expr):
        cur = expr
        seen = set()
        while is_var(cur) and cur in theta and cur not in seen:
            seen.add(cur)
            cur = theta[cur]
        return cur
    if isinstance(expr, Atom):
        return Atom(expr.pred, tuple(subst(theta, a) for a in expr.args))
    return expr


def standardize_apart(clause):
    """Rename all variables in a HornClause to fresh unique names."""
    suffix = next(_std_counter)
    mapping = {}

    def rename_atom(atom):
        new_args = []
        for a in atom.args:
            if is_var(a):
                if a not in mapping:
                    mapping[a] = Var(f"{a.name}_{suffix}")
                new_args.append(mapping[a])
            else:
                new_args.append(a)
        return Atom(atom.pred, tuple(new_args))

    return HornClause(
        rename_atom(clause.head),
        tuple(rename_atom(b) for b in clause.body),
        name=clause.name,
    )


class FirstOrderKB:
    """Horn-clause FOL knowledge base with forward and backward chaining."""

    def __init__(self):
        self.facts = set()
        self.facts_by_pred = defaultdict(set)
        self.facts_by_pred_arg1 = defaultdict(lambda: defaultdict(set))
        self.facts_by_pred_arg2 = defaultdict(lambda: defaultdict(set))
        self.rules = []
        self._init_grid_background()
        self._init_rules()

    def _init_grid_background(self):
        for c1 in ALL_CELLS:
            for n in neighbours(c1):
                self.tell_fact(Atom("Adjacent", (c1, n)))
            for c2 in ALL_CELLS:
                if manhattan(c1, c2) <= 2:
                    self.tell_fact(Atom("Within2", (c1, c2)))
        for c in (MP, (1, 2), (2, 1)):
            self.tell_fact(Atom("Safe", (c,)))

    def _init_rules(self):
        x, y = Var("x"), Var("y")
        self.rules = [
            HornClause(
                Atom("Safe", (x,)),
                [Atom("Adjacent", (x, y)), Atom("Visited", (y,)), Atom("NoTremor", (y,))],
                name="R_SafeFromNoTremor",
            ),
            HornClause(
                Atom("Eliminated", (x,)),
                [Atom("Visited", (y,)), Atom("NoSignal", (y,)), Atom("Within2", (x, y))],
                name="R_EliminatedFromNoSignal",
            ),
            HornClause(
                Atom("Eliminated", (x,)),
                [Atom("Visited", (x,)), Atom("NoFileAt", (x,))],
                name="R_EliminatedVisited",
            ),
            HornClause(
                Atom("Eliminated", (x,)),
                [Atom("ProvenMine", (x,))],
                name="R_EliminatedMine",
            ),
            HornClause(
                Atom("Safe", (x,)),
                [Atom("FileAt", (x,))],
                name="R_FileIsSafe",
            ),
            HornClause(
                Atom("Retrievable", ()),
                [Atom("HasFile", ())],
                name="R_RetrievableCarried",
            ),
            HornClause(
                Atom("Retrievable", ()),
                [Atom("FileAt", (x,)), Atom("Safe", (x,))],
                name="R_RetrievableProven",
            ),
        ]

    def tell_fact(self, atom):
        if atom not in self.facts:
            self.facts.add(atom)
            self.facts_by_pred[atom.pred].add(atom)
            if len(atom.args) >= 1:
                self.facts_by_pred_arg1[atom.pred][atom.args[0]].add(atom)
            if len(atom.args) >= 2:
                self.facts_by_pred_arg2[atom.pred][atom.args[1]].add(atom)
            return True
        return False

    def tell_percept(self, percept):
        """Assert ground percept facts and run forward chaining."""
        pos = percept["pos"]
        self.tell_fact(Atom("Visited", (pos,)))
        self.tell_fact(Atom("Safe", (pos,)))

        if percept["tremor"]:
            self.tell_fact(Atom("Tremor", (pos,)))
        else:
            self.tell_fact(Atom("NoTremor", (pos,)))

        sig = percept["signal"]
        if percept["has_file"]:
            self.tell_fact(Atom("HasFile", ()))
        else:
            self.tell_fact(Atom("NoFileAt", (pos,)))
            if sig == "NONE":
                self.tell_fact(Atom("NoSignal", (pos,)))
            elif sig == "WEAK":
                self.tell_fact(Atom("WeakSignal", (pos,)))
            elif sig == "STRONG":
                self.tell_fact(Atom("StrongSignal", (pos,)))

        return self.forward_chain()

    def sync_from_prop_kb(self, prop_kb):
        """Sync non-Horn multi-cell deductions into FOL facts."""
        for s in prop_kb.safe:
            self.tell_fact(Atom("Safe", (s,)))
        for m in prop_kb.mines:
            self.tell_fact(Atom("ProvenMine", (m,)))
        if prop_kb.proven_file is not None:
            self.tell_fact(Atom("FileAt", (prop_kb.proven_file,)))
        return self.forward_chain()

    def forward_chain(self):
        """Indexed forward chaining over Horn rules."""
        newly_derived = []
        changed = True
        while changed:
            changed = False
            for rule in self.rules:
                for theta in self._match_body(rule.body, 0, {}):
                    inferred = subst(theta, rule.head)
                    if inferred not in self.facts:
                        self.tell_fact(inferred)
                        newly_derived.append((inferred, rule.name))
                        changed = True
        return newly_derived

    def _match_body(self, body, idx, theta):
        if idx == len(body):
            yield theta
            return
        goal = subst(theta, body[idx])
        if len(goal.args) >= 2 and not is_var(goal.args[1]):
            candidates = self.facts_by_pred_arg2[goal.pred].get(goal.args[1], ())
        elif len(goal.args) >= 1 and not is_var(goal.args[0]):
            candidates = self.facts_by_pred_arg1[goal.pred].get(goal.args[0], ())
        else:
            candidates = self.facts_by_pred.get(goal.pred, ())
        for fact in list(candidates):
            theta2 = unify(goal, fact, theta)
            if theta2 is not None:
                yield from self._match_body(body, idx + 1, theta2)

    def backward_chain(self, query, max_depth=5):
        """Backward chaining (SLD-resolution) returning (bool, proof_lines)."""
        visited_goals = set()
        res = self._bc_or(query, {}, 0, max_depth, visited_goals)
        if res is not None:
            _, proof = res
            return True, proof
        return False, [f"UNPROVEN: {query} cannot be derived from current KB"]

    def _bc_or(self, goal, theta, depth, max_depth, visited_goals):
        g = subst(theta, goal)
        if g in visited_goals or depth > max_depth:
            return None

        for fact in self.facts_by_pred.get(g.pred, ()):
            t2 = unify(g, fact, theta)
            if t2 is not None:
                return t2, [f"FACT: {fact}"]

        visited_goals = visited_goals | {g}
        for rule in self.rules:
            std_rule = standardize_apart(rule)
            t2 = unify(std_rule.head, g, theta)
            if t2 is not None:
                and_res = self._bc_and(std_rule.body, 0, t2, depth + 1, max_depth, visited_goals)
                if and_res is not None:
                    t_final, sub_proof = and_res
                    inst_head = subst(t_final, std_rule.head)
                    inst_body = [str(subst(t_final, b)) for b in std_rule.body]
                    line = f"RULE[{rule.name}]: {inst_head} <= " + " & ".join(inst_body)
                    return t_final, sub_proof + [line]
        return None

    def _bc_and(self, goals, idx, theta, depth, max_depth, visited_goals):
        if idx == len(goals):
            return theta, []
        res = self._bc_or(goals[idx], theta, depth, max_depth, visited_goals)
        if res is None:
            return None
        t2, p1 = res
        res_rest = self._bc_and(goals, idx + 1, t2, depth, max_depth, visited_goals)
        if res_rest is None:
            return None
        t_final, p2 = res_rest
        return t_final, p1 + p2



_CLF_CACHE = None
_REG_CACHE = None


def _get_models(sim):
    """Load pre-trained models from models/, or train in-memory from sim.data_path."""
    global _CLF_CACHE, _REG_CACHE
    clf_path = os.path.join(MODEL_DIR, "intel_clf.joblib")
    reg_path = os.path.join(MODEL_DIR, "ping_reg.joblib")

    if _CLF_CACHE is None:
        if os.path.exists(clf_path):
            _CLF_CACHE = joblib.load(clf_path)
        else:
            df = pd.read_csv(sim.data_path("intel_history.csv"))
            pre = ColumnTransformer([
                ("cat", OneHotEncoder(handle_unknown="ignore"), ["claim", "source"]),
                ("num", StandardScaler(), ["age_hrs", "corroborations", "signal"]),
            ])
            _CLF_CACHE = Pipeline([("pre", pre), ("clf", LogisticRegression(max_iter=1000, random_state=42))])
            _CLF_CACHE.fit(df[["claim", "source", "age_hrs", "corroborations", "signal"]], df["accurate"].values)

    if _REG_CACHE is None:
        if os.path.exists(reg_path):
            _REG_CACHE = joblib.load(reg_path)
        else:
            df = pd.read_csv(sim.data_path("ping_calibration.csv"))
            _REG_CACHE = Pipeline([("scaler", StandardScaler()), ("reg", Ridge(alpha=1.0))])
            _REG_CACHE.fit(df[["strength_dbm", "foliage"]].values, df["distance"].values)

    return _CLF_CACHE, _REG_CACHE


class IntelEngine:
    """Fuses pre-mission intel, SIGINT clustering, and listening-post regression."""

    def __init__(self, sim, clear_threshold=0.80, mine_threshold=0.55):
        self.clear_threshold = clear_threshold
        self.mine_threshold = mine_threshold
        self.clf, self.reg = _get_models(sim)

        self.reports = self._load_and_score_intel(sim.map_path("intel_live.csv"))
        self.sigint_heatmap = self._cluster_sigint(sim.map_path("sigint_pings.csv"))
        self.trilat_heatmap = self._regress_listening_posts(sim.map_path("listening_posts.csv"))

    def _load_and_score_intel(self, path):
        if not os.path.exists(path):
            return []
        df = pd.read_csv(path)
        if df.empty:
            return []
        feature_cols = ["claim", "source", "age_hrs", "corroborations", "signal"]
        probs = self.clf.predict_proba(df[feature_cols])[:, 1]
        reports = []
        for idx, row in df.iterrows():
            reports.append({
                "report_id": row["report_id"],
                "cell": (int(row["row"]), int(row["col"])),
                "claim": str(row["claim"]).upper(),
                "source": str(row["source"]).upper(),
                "p_accurate": float(probs[idx]),
                "dropped": False,
                "drop_reason": None,
            })
        return reports

    def _cluster_sigint(self, path):
        heatmap = np.zeros((SIZE + 1, SIZE + 1), dtype=float)
        if not os.path.exists(path):
            return heatmap
        df = pd.read_csv(path)
        if len(df) < 3:
            return heatmap

        coords = df[["x", "y"]].values
        k = min(3, len(df))
        km = KMeans(n_clusters=k, n_init=10, random_state=42)
        labels = km.fit_predict(coords)
        counts = np.bincount(labels, minlength=k)
        centers = km.cluster_centers_

        for r in range(1, SIZE + 1):
            for c in range(1, SIZE + 1):
                score = 0.0
                for ci in range(k):
                    cx, cy = centers[ci]
                    d2 = (c - cx) ** 2 + (r - cy) ** 2
                    score += (counts[ci] / len(df)) * math.exp(-d2 / 2.0)
                heatmap[r, c] = score
        if heatmap.max() > 0:
            heatmap /= heatmap.max()
        return heatmap

    def _regress_listening_posts(self, path):
        heatmap = np.zeros((SIZE + 1, SIZE + 1), dtype=float)
        if not os.path.exists(path):
            return heatmap
        df = pd.read_csv(path)
        if df.empty:
            return heatmap

        X = df[["strength_dbm", "foliage"]].values
        pred_dists = np.clip(self.reg.predict(X), 0.0, 15.0)
        posts = list(zip(df["row"].astype(int), df["col"].astype(int), pred_dists))

        for r in range(1, SIZE + 1):
            for c in range(1, SIZE + 1):
                err = 0.0
                for pr, pc, pd_hat in posts:
                    d_euclid = math.hypot(r - pr, c - pc)
                    err += (d_euclid - pd_hat) ** 2
                heatmap[r, c] = math.exp(-err / (2.0 * len(posts)))
        if heatmap.max() > 0:
            heatmap /= heatmap.max()
        return heatmap

    def revise_with_kb(self, prop_kb):
        """Enforce Rule 1: Sensors beat intel. Drop reports contradicted by KB."""
        newly_dropped = []
        for rep in self.reports:
            if rep["dropped"]:
                continue
            cell = rep["cell"]
            claim = rep["claim"]
            contradicted = False
            reason = None

            if claim == "MINE" and prop_kb.is_safe(cell):
                contradicted = True
                reason = f"KB proved {cell} is SAFE"
            elif claim == "CLEAR" and prop_kb.is_mine(cell):
                contradicted = True
                reason = f"KB proved {cell} is MINE"
            elif claim == "FILE" and cell not in prop_kb.get_file_candidates() and prop_kb.proven_file != cell:
                if not prop_kb.file_candidates or cell not in prop_kb.file_candidates:
                    contradicted = True
                    reason = f"KB eliminated {cell} as FILE candidate"

            if contradicted:
                rep["dropped"] = True
                rep["drop_reason"] = reason
                newly_dropped.append(rep)
        return newly_dropped

    def get_file_prior(self, cell):
        r, c = cell
        base = 0.5 * self.trilat_heatmap[r, c] + 0.35 * self.sigint_heatmap[r, c]
        for rep in self.reports:
            if not rep["dropped"] and rep["cell"] == cell and rep["claim"] == "FILE":
                if rep["p_accurate"] >= 0.5:
                    base += 0.3 * rep["p_accurate"]
        return min(1.0, base)

    def adjust_mine_prob_odds(self, p_kb, cell, odds_weight=0.5, max_log_odds=1.5):
        """Bounded log-odds update of p_kb from active intel (accuracy capped at 0.95)."""
        p0 = min(1.0 - 1e-4, max(1e-4, float(p_kb)))
        log_odds = math.log(p0 / (1.0 - p0))
        shift = 0.0
        for rep in self.reports:
            if rep["dropped"] or rep["cell"] != cell:
                continue
            acc = min(0.95, max(0.05, float(rep["p_accurate"])))
            if acc <= 0.5:
                continue
            lr = math.log(acc / (1.0 - acc))
            if rep["claim"] == "MINE":
                shift += odds_weight * lr
            elif rep["claim"] == "CLEAR":
                shift -= odds_weight * lr
        shift = max(-max_log_odds, min(max_log_odds, shift))
        new_log_odds = log_odds + shift
        p_adj = 1.0 / (1.0 + math.exp(-new_log_odds))
        return min(1.0 - 1e-4, max(1e-4, p_adj))



def dijkstra_safe(source, passable, tie_set, prefer_in_tie=False):
    """Single-source Dijkstra over passable cells; tie_set breaks equal-step ties."""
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

        self.prop_kb.tell(percept)
        fol_new = self.fol_kb.tell_percept(percept)
        fol_sync = self.fol_kb.sync_from_prop_kb(self.prop_kb)
        all_new_fol = fol_new + fol_sync

        dropped = self.intel.revise_with_kb(self.prop_kb)

        self.log(
            f"--- STEP {self.step_num} | pos={pos} tremor={percept['tremor']} "
            f"signal={percept['signal']} has_file={percept['has_file']} left={left} ---"
        )
        self.log(
            f"TELL: Visited({pos}), Safe_count={len(self.prop_kb.safe)}, "
            f"Mines_proven={sorted(self.prop_kb.mines)}, File_cands={len(self.prop_kb.file_candidates)}"
        )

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

        dist_mp, parent_mp = dijkstra_safe(MP, self.prop_kb.safe, self.prop_kb.visited, prefer_in_tie=True)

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

        dist_pos, parent_pos = dijkstra_safe(pos, self.prop_kb.safe, self.prop_kb.visited, prefer_in_tie=False)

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
            reachable = {g for g in safe_unvisited if feasible(g, 0)}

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

        value_stop = SCORE_ALIVE
        best_risk = None

        risk_cells = set()
        for sc in self.prop_kb.safe:
            if sc not in dist_pos or sc not in dist_mp:
                continue
            for n in neighbours(sc):
                if n not in self.prop_kb.safe and n not in self.prop_kb.mines:
                    risk_cells.add(n)

        for cand in risk_cells:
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
