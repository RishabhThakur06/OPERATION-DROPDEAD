"""
Level 2: First-Order Logic (Horn Clauses), Unification, Forward & Backward Chaining.

Implements (from scratch, no external logic solvers):
- Variables (Var), Atoms (pred, args), Horn clauses (head <= body)
- Unification with substitution & standardize-apart
- Indexed Forward Chaining (fixpoint derivation of Safe, Eliminated, etc.)
- Backward Chaining with proof tree generation (e.g. Safe((3,4)), Retrievable())
"""
from collections import defaultdict
from itertools import count
from sim import SIZE, MP, manhattan, neighbours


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
    """
    First-Order Horn Knowledge Base for Operation DEAD DROP.
    Supports TELL, indexed Forward Chaining, and Backward Chaining with proofs.
    """

    def __init__(self):
        self.facts = set()
        self.facts_by_pred = defaultdict(set)
        self.facts_by_pred_arg1 = defaultdict(lambda: defaultdict(set))
        self.facts_by_pred_arg2 = defaultdict(lambda: defaultdict(set))
        self.rules = []
        self._init_grid_background()
        self._init_rules()

    def _init_grid_background(self):
        all_cells = [(r, c) for r in range(1, SIZE + 1) for c in range(1, SIZE + 1)]
        for c1 in all_cells:
            for n in neighbours(c1):
                self.tell_fact(Atom("Adjacent", (c1, n)))
            for c2 in all_cells:
                if manhattan(c1, c2) <= 2:
                    self.tell_fact(Atom("Within2", (c1, c2)))
        # Start cell and its immediate neighbours are always clear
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
        """Sync non-Horn multi-cell deductions (model checking / file pinning) into FOL facts."""
        for s in prop_kb.safe:
            self.tell_fact(Atom("Safe", (s,)))
        for m in prop_kb.mines:
            self.tell_fact(Atom("ProvenMine", (m,)))
        if prop_kb.proven_file is not None:
            self.tell_fact(Atom("FileAt", (prop_kb.proven_file,)))
        return self.forward_chain()

    def forward_chain(self):
        """
        Indexed forward chaining over Horn rules.
        Returns list of newly derived Atom facts.
        """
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
        """
        Backward chaining (SLD-resolution) for a query Atom, e.g. Atom('Safe', ((3,4),)).
        Returns (True, proof_lines) or (False, [reason]).
        """
        visited_goals = set()
        res = self._bc_or(query, {}, 0, max_depth, visited_goals)
        if res is not None:
            theta, proof = res
            return True, proof
        return False, [f"UNPROVEN: {query} cannot be derived from current KB"]

    def _bc_or(self, goal, theta, depth, max_depth, visited_goals):
        g = subst(theta, goal)
        if g in visited_goals or depth > max_depth:
            return None

        # 1. Check ground facts directly
        for fact in self.facts_by_pred.get(g.pred, ()):
            t2 = unify(g, fact, theta)
            if t2 is not None:
                return t2, [f"FACT: {fact}"]

        # 2. Try matching Horn rule heads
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
