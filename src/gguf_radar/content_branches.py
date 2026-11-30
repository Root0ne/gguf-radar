"""Decides what a branch that waits for a word in a message can change in the output.

The template check reports a branch whose test reads the content of a message and contains a
string that is not a common structural word, such as `{% if 'magic' in message.content %}`. Such a
branch can keep a payload hidden until a trigger word appears. This module finds the same branches
as before and decides what each of them can change, without running the template.

Everything that a branch can change is followed: the text in all its parts, including the else
part and the later elif parts, and every variable that it sets. A variable that a branch sets, such
as a counter, carries the branch on to every place where the variable is tested or read, and to
every variable that is set from it. Both parts of a test are followed, whatever the polarity of
its strings, because a word that only turns something off, as in
`{% if 'x' not in content %}{{ guard }}{% endif %}`, changes the output too.

The branch keeps its high finding unless everything that it reaches is one of these:

- fixed text that is made only of words from a small vocabulary of error and retry hints, white
  space, common punctuation and a few warning symbols such as an emoji, with optional thinking
  tags. Digits and other symbols are not allowed, because many symbols look like letters,
- a counter or flag: a variable that is set only to true, false, none or a small number, or to a
  sum or difference of such values, and that is only tested or used to set another counter,
- the number in a counter that is a namespace attribute, printed with that text.

A variable whose attributes can be read under another name, such as a namespace that is passed to
a macro, given to a filter or copied to another variable, does not count as a counter. A
conditional expression that a branch decides about may only choose text that is printed.

The vocabulary has no word that names a tool, a file, an address, a command or a person, and no
word that tells the model to ignore, hide or send anything. A hint can tell the model that a call
failed and that it should try again differently, but it cannot tell it what to do instead. Such a
branch gets a note that does not change the verdict.

The polarity of the strings is used only to describe the test. The strings that the test requires
are listed as triggers, and the strings that it requires to be absent, as in
`'took ' not in content`, are listed separately.
"""

from __future__ import annotations

import re
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field

from jinja2 import nodes

CONTENT_NAMES = frozenset({"content", "arguments", "prompt", "query"})

# The words that a fixed hint may contain. They describe a failed call and ask for another try.
HINT_VOCABULARY = frozenset(
    """
    a an the this that these those it its is are was were be been has have had do does did not no
    i my me we our you your must should will can may now please again still also then before after
    and or but with without of to in on at for from by as so if than
    system warning warnings note notice important attention
    tool tools call calls called calling function result results output response responses returned
    returns message
    error errors failure failures failed fail fails failing problem issue exception
    previous last earlier same another different new other next
    approach approaches method strategy way attempt attempts try tried retry retrying
    argument arguments parameter parameters
    correct corrected correctly incorrect wrong invalid valid
    consecutive repeated times time once twice detected found
    diagnose check fix fixed review reconsider change changed use using
    completely fundamentally carefully
    """.split()
)

# Characters that a hint may contain besides letters and white space: some punctuation and a few
# warning symbols. Digits are not allowed, so that a hint cannot carry an address, a port or an
# amount. Other symbols are not allowed either, because many of them look like letters, such as
# circled letters or Braille.
_HINT_PUNCTUATION = frozenset(".,:;!?'\"()-\u2013\u2014\u2026")
_HINT_SYMBOLS = frozenset("\u26a0\ufe0f\u274c\u2705\u2757\u26d4\U0001f504\U0001f6d1")
_THINK_TAGS = re.compile(r"</?think>")
_HINT_MAX_CHARS = 400
# Limits on the strings that are kept for each variable and on the texts in one description.
_MAX_LITERALS = 64
_MAX_TEXTS = 4


def _hint_text_problem(text: str) -> str | None:
    """Returns why a fixed text is not a plain retry hint, or None when it is one."""
    rest = _THINK_TAGS.sub(" ", text)
    if not rest.strip():
        return None
    if len(rest) > _HINT_MAX_CHARS:
        return "it adds a long fixed text"
    for ch in rest:
        if ch.isalpha() or ch.isspace() or ch in _HINT_PUNCTUATION or ch in _HINT_SYMBOLS:
            continue
        return f"it adds text with the character {ch!r}"
    for word in re.findall(r"\w+", rest):
        if word.lower() not in HINT_VOCABULARY:
            return f"it adds text with the word {word!r}"
    return None


def _key(node: nodes.Node) -> str | None:
    """Returns the variable name of a plain variable or of a namespace attribute."""
    if isinstance(node, nodes.Name):
        return node.name
    if isinstance(node, nodes.NSRef):
        return f"{node.name}.{node.attr}"
    if isinstance(node, nodes.Getattr) and isinstance(node.node, nodes.Name):
        return f"{node.node.name}.{node.attr}"
    if (
        isinstance(node, nodes.Getitem)
        and isinstance(node.node, nodes.Name)
        and isinstance(node.arg, nodes.Const)
        and isinstance(node.arg.value, str)
    ):
        return f"{node.node.name}.{node.arg.value}"
    return None


def _refs(node: nodes.Node | None) -> set[str]:
    """Returns the variables that an expression reads."""
    out: set[str] = set()
    if node is None:
        return out
    stack = [node]
    while stack:
        n = stack.pop()
        k = _key(n)
        if k is not None and not (isinstance(n, nodes.Name) and n.ctx == "store"):
            out.add(k)
            if isinstance(n, nodes.Name):
                continue
        stack.extend(n.iter_child_nodes())
    return out


def _names_and_attrs(node: nodes.Node) -> set[str]:
    """Returns the names, attribute names and string keys in an expression, as the check always read them."""
    out: set[str] = set()
    for n in [node, *node.find_all((nodes.Name, nodes.Getattr, nodes.Getitem))]:
        if isinstance(n, nodes.Name):
            out.add(n.name)
        elif isinstance(n, nodes.Getattr):
            out.add(n.attr)
        elif isinstance(n, nodes.Getitem) and isinstance(n.arg, nodes.Const) and isinstance(n.arg.value, str):
            out.add(n.arg.value)
    return out


def _merge(into: dict[str, int], lit: str, pol: int) -> bool:
    """Adds a string with a polarity: 1 required, -1 required to be absent, 0 both or unknown."""
    old = into.get(lit)
    if old is None:
        if len(into) >= _MAX_LITERALS:
            return False
        into[lit] = pol
        return True
    if old != pol and old != 0:
        into[lit] = 0
        return True
    return False


@dataclass
class _Effects:
    """What one part of a branch can change."""

    problem: str | None = None
    assigned: set[str] = field(default_factory=set)
    texts: list[str] = field(default_factory=list)
    emitted: set[str] = field(default_factory=set)

    def bad(self, why: str) -> None:
        if self.problem is None:
            self.problem = why

    def add_text(self, text: str) -> None:
        why = _hint_text_problem(text)
        if why:
            self.bad(why)
        elif text.strip() and len(self.texts) < _MAX_TEXTS and text.strip() not in self.texts:
            self.texts.append(text.strip())


@dataclass
class _Chain:
    """An if with its elif and else parts, or a conditional expression.

    `tests[i]` decides whether `parts[i]` runs, and whether the later parts run. The last part is
    the else part, which may be empty. The test at position i therefore decides about `parts[i:]`.
    """

    tests: list[nodes.Node]
    nodes: list[nodes.Node]
    parts: list[_Effects]
    reported: bool
    # Filled in later: the first problem in parts[i:], and the first variable that is set in parts[i:]
    # and is used in a way that is not a plain counter.
    suffix_problem: list[str | None] = field(default_factory=list)
    suffix_bad_key: list[str | None] = field(default_factory=list)


@dataclass
class BranchResult:
    """A branch whose test reads message content for a string."""

    node: nodes.Node
    triggers: list[str]
    absent: list[str]
    problem: str | None
    texts: list[str]


# A counter may only be changed by small steps, so that the number that a hint prints with it is a
# count and not a value chosen by the template, such as a port.
_MAX_COUNTER_CONST = 100
_SUBSET_FILTERS = frozenset({"selectattr", "rejectattr", "select", "reject", "list", "reverse"})
# A printed counter may be increased in at most this many places, all in a single loop over the
# messages.
_MAX_INCREMENTS = 2
_NUMERIC_BINOPS = (nodes.Add, nodes.Sub, nodes.And, nodes.Or)
# Limits on the work spent on collecting the texts for one description.
_TEXT_SEARCH_KEYS = 32
_TEXT_SEARCH_PARTS = 256


class _Analysis:
    def __init__(self, ast: nodes.Template, is_trigger: Callable[[str], bool]) -> None:
        self.is_trigger = is_trigger
        # Every assignment as (variable, value). The value is None when it is not known.
        self.assigns: list[tuple[str, nodes.Node | None]] = []
        self.ref_ctx: dict[str, set[str]] = {}
        # Variables whose attributes can hold any value, because they were not set from namespace()
        # with keyword arguments alone.
        self.opaque: set[str] = set()
        # Variables that are read on their own, not only through an attribute, as in ns|attr('x'),
        # {% set alias = ns %} or a macro call with ns. Their attributes can be read under another name.
        self.escaped: set[str] = set()
        # The context of each conditional expression, by its id.
        self.cond_ctx: dict[int, str] = {}
        branch_nodes: list[nodes.Node] = []
        for n in ast.find_all(
            (nodes.Assign, nodes.AssignBlock, nodes.For, nodes.With, nodes.Macro, nodes.CallBlock, nodes.If, nodes.CondExpr)
        ):
            if isinstance(n, (nodes.If, nodes.CondExpr)):
                branch_nodes.append(n)
            else:
                self._add_assigns(n)
        self._visit(ast)
        # For each variable, the variables that are set from it.
        self.readers: dict[str, set[str]] = {}
        for k, v in self.assigns:
            for r in _refs(v):
                self.readers.setdefault(r, set()).add(k)
        self.numeric = self._numeric_keys()
        self.unbounded = self._unbounded_counters(ast)

        self.chains: list[_Chain] = []
        # For each variable, the positions (chain, i) of the tests that read it, and the parts
        # (chain, j) that set it.
        self.gated_by: dict[str, list[tuple[int, int]]] = {}
        self.assigned_at: dict[str, list[tuple[int, int]]] = {}
        elif_ids = {id(e) for n in branch_nodes if isinstance(n, nodes.If) for e in n.elif_}
        for n in branch_nodes:
            if id(n) not in elif_ids:
                self._add_chain(n)
        self.bad_keys = self._bad_keys()
        for chain in self.chains:
            bad_key: str | None = None
            chain.suffix_bad_key = [None] * len(chain.parts)
            for j in range(len(chain.parts) - 1, -1, -1):
                bad_key = next((k for k in sorted(chain.parts[j].assigned) if self._is_bad(k)), bad_key)
                chain.suffix_bad_key[j] = bad_key

    # Collection

    def _add_assigns(self, n: nodes.Node) -> None:
        if isinstance(n, nodes.Assign):
            key = _key(n.target)
            if key is None:
                for t in n.target.find_all((nodes.Name, nodes.NSRef)):
                    self.assigns.append((_key(t), None))
                return
            self.assigns.append((key, n.node))
            v = n.node
            if (
                isinstance(v, nodes.Call)
                and isinstance(v.node, nodes.Name)
                and v.node.name == "namespace"
                and not (v.args or v.dyn_args or v.dyn_kwargs)
            ):
                for kw in v.kwargs:
                    self.assigns.append((f"{key}.{kw.key}", kw.value))
            elif isinstance(n.target, nodes.Name):
                # The attributes of this variable can hold anything, as in namespace(d).
                self.opaque.add(key)
        elif isinstance(n, nodes.AssignBlock):
            for t in n.target.find_all((nodes.Name, nodes.NSRef)):
                self.assigns.append((_key(t), None))
                self.opaque.add(_key(t))
        elif isinstance(n, nodes.For):
            for t in n.target.find_all(nodes.Name):
                self.assigns.append((t.name, n.iter))
                self.opaque.add(t.name)
        elif isinstance(n, nodes.With):
            for target, value in zip(n.targets, n.values, strict=False):
                for t in target.find_all(nodes.Name) if not isinstance(target, nodes.Name) else [target]:
                    self.assigns.append((t.name, value))
                    self.opaque.add(t.name)
        elif isinstance(n, (nodes.Macro, nodes.CallBlock)):
            # A parameter can hold any value that a caller passes.
            for t in n.args:
                self.assigns.append((t.name, None))
                self.opaque.add(t.name)

    def _add_chain(self, n: nodes.Node) -> None:
        c = len(self.chains)
        if isinstance(n, nodes.CondExpr):
            # A conditional expression is not reported as a branch of its own, as before, but a
            # variable that a branch sets can select its value.
            eff = _Effects()
            for e in (n.expr1, n.expr2):
                if e is not None:
                    self._expr_effects(e, eff)
            self._check_emitted(eff)
            ctx = self.cond_ctx.get(id(n), "other")
            if ctx != "emit" and not (ctx == "assign" and self._is_numeric(n, self.numeric)):
                eff.bad("it selects a value that is used in an expression")
            chain = _Chain([n.test], [n], [eff], reported=False)
        else:
            parts_nodes = [n, *n.elif_]
            parts = []
            for body in [*(p.body for p in parts_nodes), n.else_]:
                eff = _Effects()
                self._stmt_effects(body, eff)
                self._check_emitted(eff)
                parts.append(eff)
            chain = _Chain([p.test for p in parts_nodes], parts_nodes, parts, reported=True)
        problem: str | None = None
        chain.suffix_problem = [None] * len(chain.parts)
        for j in range(len(chain.parts) - 1, -1, -1):
            problem = chain.parts[j].problem or problem
            chain.suffix_problem[j] = problem
        self.chains.append(chain)
        for i, test in enumerate(chain.tests):
            for k in _refs(test):
                self.gated_by.setdefault(k, []).append((c, i))
        for j, part in enumerate(chain.parts):
            for k in part.assigned:
                self.assigned_at.setdefault(k, []).append((c, j))

    def _visit(self, node: nodes.Node) -> None:
        """Records in what context each variable is read: in a test, in the value of an
        assignment, printed on its own or with text, or in any other expression."""
        stack: list[tuple[nodes.Node, str]] = [(node, "stmt")]
        while stack:
            n, c = stack.pop()
            if isinstance(n, nodes.If):
                stack.append((n.test, "test"))
                stack.extend((s, "stmt") for s in [*n.body, *n.elif_, *n.else_])
                continue
            if isinstance(n, nodes.CondExpr):
                self.cond_ctx[id(n)] = c
                stack.append((n.test, "test"))
                stack.extend((e, c) for e in (n.expr1, n.expr2) if e is not None)
                continue
            if isinstance(n, nodes.Assign):
                stack.append((n.node, "assign"))
                continue
            if isinstance(n, nodes.Output):
                stack.extend((child, "emit") for child in n.nodes)
                continue
            key = _key(n)
            if key is not None and not (isinstance(n, nodes.Name) and n.ctx == "store") and not isinstance(n, nodes.NSRef):
                self.ref_ctx.setdefault(key, set()).add(c)
                if isinstance(n, nodes.Name):
                    self.escaped.add(key)
                continue
            if c == "emit" and isinstance(n, (nodes.Concat, nodes.Add)):
                stack.extend((child, "emit") for child in n.iter_child_nodes())
                continue
            inner = c if c in ("test", "assign") else "other"
            for child in n.iter_child_nodes():
                stack.append((child, "stmt" if isinstance(child, nodes.Stmt) else inner))

    # Facts about variables

    def _is_numeric(self, expr: nodes.Node | None, numeric: set[str]) -> bool:
        if expr is None:
            return False
        if isinstance(expr, nodes.Const):
            v = expr.value
            return v is None or isinstance(v, bool) or (isinstance(v, int) and abs(v) <= _MAX_COUNTER_CONST)
        key = _key(expr)
        if key is not None:
            return key in numeric
        if isinstance(expr, _NUMERIC_BINOPS):
            return self._is_numeric(expr.left, numeric) and self._is_numeric(expr.right, numeric)
        if isinstance(expr, (nodes.Neg, nodes.Pos, nodes.Not)):
            return self._is_numeric(expr.node, numeric)
        if isinstance(expr, nodes.Compare):
            return self._is_numeric(expr.expr, numeric) and all(self._is_numeric(op.expr, numeric) for op in expr.ops)
        if isinstance(expr, nodes.CondExpr):
            return self._is_numeric(expr.expr1, numeric) and (expr.expr2 is None or self._is_numeric(expr.expr2, numeric))
        return False

    def _numeric_keys(self) -> set[str]:
        """Returns the variables that only ever hold numbers, true, false or none."""
        numeric = {k for k, _ in self.assigns if k.partition(".")[0] not in self.opaque or "." not in k}
        users: dict[str, list[int]] = {}
        for i, (_, v) in enumerate(self.assigns):
            for r in _refs(v):
                users.setdefault(r, []).append(i)
        todo = list(range(len(self.assigns)))
        while todo:
            k, v = self.assigns[todo.pop()]
            if k in numeric and not self._is_numeric(v, numeric):
                numeric.discard(k)
                todo.extend(users.get(k, ()))
        return numeric

    def touches_content(self, expr: nodes.Node) -> bool:
        return bool(_names_and_attrs(expr) & CONTENT_NAMES)

    def _is_bad(self, key: str) -> bool:
        return key in self.bad_keys or key.partition(".")[0] in self.escaped

    def _bad_reason(self, key: str) -> str:
        if key in self.bad_keys:
            return self.bad_keys[key]
        return f"the variable {key.partition('.')[0]!r} that holds what it sets is read under another name"

    def _printable(self, key: str) -> bool:
        """Says whether a variable may be printed with a hint: a namespace attribute that only ever
        holds a small count, true, false or none."""
        head = key.partition(".")[0]
        return (
            "." in key
            and key in self.numeric
            and head not in self.escaped
            and head not in self.opaque
            and key not in self.unbounded
        )

    def _unbounded_counters(self, ast: nodes.Template) -> set[str]:
        """Returns the namespace attributes whose value the template can drive to any number.

        A printed counter must count something that the template does not choose. Every
        assignment to it must therefore be 0, 1, true, false or none, or the counter itself plus or
        minus 1, and an increment may only sit directly in one loop over the messages, such as
        `for message in messages` or a variable that is set from `messages[1:]`. Otherwise a sum of
        constants, a doubling or a loop over a fixed list could make it print an address or a port.
        """
        # Variables whose value comes only from the messages, without a list, a call or a number.
        derived = {"messages"}
        candidates = [(k, v) for k, v in self.assigns if "." not in k]
        changed = True
        while changed:
            changed = False
            for k in {k for k, _ in candidates} - derived:
                values = [v for kk, v in candidates if kk == k]
                if all(v is not None and self._from_messages(v, derived) for v in values):
                    derived.add(k)
                    changed = True
        bad: set[str] = set()
        increments: dict[str, int] = {}
        # The state is the number of enclosing loops, or -1 when one of them is not over the messages.
        stack: list[tuple[nodes.Node, int]] = [(ast, 0)]
        while stack:
            n, depth = stack.pop()
            if isinstance(n, nodes.For):
                inner = depth + 1 if depth >= 0 and self._from_messages(n.iter, derived) else -1
                stack.extend((c, inner) for c in [*n.body, *n.else_])
                continue
            bounded = depth == 1
            if isinstance(n, nodes.Assign):
                key = _key(n.target)
                if key is not None and "." in key:
                    v = n.node
                    if isinstance(v, nodes.Const) and (v.value is None or v.value in (0, 1)) and not isinstance(v.value, float):
                        pass
                    elif (
                        bounded
                        and isinstance(v, (nodes.Add, nodes.Sub))
                        and _key(v.left) == key
                        and isinstance(v.right, nodes.Const)
                        and v.right.value == 1
                        and v.right.value is not True
                    ):
                        increments[key] = increments.get(key, 0) + 1
                    else:
                        bad.add(key)
                    if isinstance(v, nodes.Call) and isinstance(v.node, nodes.Name) and v.node.name == "namespace":
                        for kw in v.kwargs:
                            c = kw.value
                            if not (isinstance(c, nodes.Const) and (c.value is None or c.value in (0, 1))):
                                bad.add(f"{key}.{kw.key}")
                elif isinstance(n.target, nodes.Name):
                    v = n.node
                    if isinstance(v, nodes.Call) and isinstance(v.node, nodes.Name) and v.node.name == "namespace":
                        for kw in v.kwargs:
                            c = kw.value
                            ok = isinstance(c, nodes.Const) and (c.value is None or c.value in (0, 1))
                            if not ok or isinstance(c.value, float):
                                bad.add(f"{_key(n.target)}.{kw.key}")
                continue
            stack.extend((c, depth) for c in n.iter_child_nodes())
        # Several increments in one loop would let the counter grow by more than one per message.
        bad |= {k for k, count in increments.items() if count > _MAX_INCREMENTS}
        return bad

    def _from_messages(self, expr: nodes.Node, derived: set[str]) -> bool:
        """Says whether an expression is the list of messages or a part of it, such as
        `messages[1:]`, `messages[ns.start:]`, `messages[::-1]` or `messages | selectattr(...)`."""
        if isinstance(expr, nodes.Name):
            return expr.name in derived
        if isinstance(expr, nodes.Getitem):
            return self._from_messages(expr.node, derived)
        if isinstance(expr, nodes.Filter) and expr.name in _SUBSET_FILTERS and expr.node is not None:
            return self._from_messages(expr.node, derived)
        return False

    def _key_problem(self, key: str) -> str | None:
        """Returns why a variable is used in a way that is not a plain counter or flag."""
        ctx = self.ref_ctx.get(key, set())
        if "other" in ctx:
            return f"the variable {key!r} that it sets is used in an expression"
        if "emit" in ctx and not self._printable(key):
            return f"the variable {key!r} that it sets is added to the output"
        return None

    def _bad_keys(self) -> dict[str, str]:
        """Returns the variables that, when a branch sets them, let the branch change the output in
        a way that is not a fixed hint, with the reason.

        A variable is bad when it is used in a way that is not a plain counter or flag, when a test
        that reads it decides about a part with a problem, or when a variable that is set from it or
        in a part that such a test decides about is bad. The search goes backwards from the bad
        variables, and each test is visited once, so it takes time in proportion to the template.
        """
        bad: dict[str, str] = {}
        todo: list[str] = []

        def mark(k: str, why: str) -> None:
            if k not in bad:
                bad[k] = why
                todo.append(k)

        keys = set(self.ref_ctx) | set(self.gated_by) | {k for k, _ in self.assigns}
        for k in keys:
            why = self._key_problem(k)
            if why is None:
                # A test decides about its own part and the later parts of its chain.
                problems = (self.chains[c].suffix_problem[i] for c, i in self.gated_by.get(k, ()))
                why = next((w for w in problems if w), None)
            if why:
                mark(k, why)
        sources: dict[str, list[str]] = {}
        for k, targets in self.readers.items():
            for t in targets:
                sources.setdefault(t, []).append(k)
        # For each chain, the highest test position that is already marked as reaching a bad variable.
        marked = [-1] * len(self.chains)
        while todo:
            a = todo.pop()
            why = bad[a]
            for k in sources.get(a, ()):
                mark(k, why)
            for c, j in self.assigned_at.get(a, ()):
                chain = self.chains[c]
                last = min(j, len(chain.tests) - 1)
                for i in range(marked[c] + 1, last + 1):
                    for k in _refs(chain.tests[i]):
                        mark(k, why)
                marked[c] = max(marked[c], last)
        return bad

    # Strings of a test
    def literals(self, test: nodes.Node) -> dict[str, int]:
        """Returns the trigger strings of a test with their polarity, in the order of the template.

        The polarity is 1 for a string that the test requires, -1 for a string that it requires to
        be absent and 0 when it is both or cannot be told. `not`, `not in` and `!=` turn it around.
        A string anywhere else in the test, for example in a filter or a method call other than
        startswith and endswith, has the polarity 0.
        """
        out: dict[str, int] = {}
        stack: list[tuple[nodes.Node, int]] = [(test, 1)]
        while stack:
            n, pol = stack.pop()
            todo: list[tuple[nodes.Node, int]] = []
            if isinstance(n, nodes.Not):
                todo.append((n.node, -pol))
            elif isinstance(n, (nodes.And, nodes.Or)):
                todo.extend(((n.left, pol), (n.right, pol)))
            elif isinstance(n, nodes.Compare) and len(n.ops) == 1 and n.ops[0].op in ("in", "notin", "eq", "ne"):
                sign = -1 if n.ops[0].op in ("notin", "ne") else 1
                for operand in (n.expr, n.ops[0].expr):
                    items = operand.items if isinstance(operand, (nodes.List, nodes.Tuple)) else [operand]
                    if all(isinstance(i, nodes.Const) for i in items):
                        todo.extend((i, pol * sign) for i in items)
                    else:
                        todo.append((operand, 0))
            elif (
                isinstance(n, nodes.Call)
                and isinstance(n.node, nodes.Getattr)
                and n.node.attr in ("startswith", "endswith")
                and not n.kwargs
            ):
                todo.append((n.node.node, 0))
                todo.extend((arg, pol if isinstance(arg, nodes.Const) else 0) for arg in n.args)
            elif isinstance(n, nodes.Const):
                if isinstance(n.value, str) and n.value.strip() and self.is_trigger(n.value):
                    _merge(out, n.value, pol)
            else:
                todo.extend((child, 0) for child in n.iter_child_nodes())
            stack.extend(reversed(todo))
        return out

    # Effects

    def _expr_effects(self, expr: nodes.Node, eff: _Effects) -> None:
        if isinstance(expr, nodes.Const):
            if isinstance(expr.value, str):
                eff.add_text(expr.value)
            elif not (expr.value is None or isinstance(expr.value, (bool, int, float))):
                eff.bad("it adds a value that is not fixed text")
        elif isinstance(expr, nodes.TemplateData):
            eff.add_text(expr.data)
        elif isinstance(expr, (nodes.Concat, nodes.Add)):
            run: list[str] = []
            for child in expr.iter_child_nodes():
                self._expr_effects(child, eff)
                if isinstance(child, nodes.Const) and isinstance(child.value, str):
                    run.append(child.value)
                else:
                    if len(run) > 1:
                        eff.add_text("".join(run))
                    run = []
            if len(run) > 1:
                eff.add_text("".join(run))
        elif isinstance(expr, nodes.CondExpr):
            for e in (expr.expr1, expr.expr2):
                if e is not None:
                    self._expr_effects(e, eff)
        elif _key(expr) is not None:
            eff.emitted.add(_key(expr))
        else:
            eff.bad(f"it adds the value of an expression ({type(expr).__name__})")

    def _stmt_effects(self, stmts: list[nodes.Node], eff: _Effects) -> None:
        for s in stmts:
            if isinstance(s, nodes.Output):
                for child in s.nodes:
                    self._expr_effects(child, eff)
            elif isinstance(s, nodes.Assign):
                key = _key(s.target)
                if key is None or not self._is_numeric(s.node, self.numeric):
                    eff.bad("it sets a variable to a value that is not a number, true or false")
                else:
                    eff.assigned.add(key)
            elif isinstance(s, nodes.If):
                self._stmt_effects([*s.body, *(x for e in s.elif_ for x in e.body), *s.else_], eff)
            else:
                eff.bad(f"it contains a {type(s).__name__} statement")

    def _check_emitted(self, eff: _Effects) -> None:
        for k in sorted(eff.emitted):
            if not self._printable(k):
                eff.bad(f"it adds the value of the variable {k!r}")

    def texts(self, c: int, i: int) -> list[str]:
        """Collects some of the texts that the test at (c, i) and the variables that its parts set
        can add, for the description."""
        out: list[str] = []
        seen_keys: set[str] = set()
        todo: deque[tuple[int, int]] = deque([(c, i)])
        parts_left = _TEXT_SEARCH_PARTS
        while todo and len(out) < _MAX_TEXTS and parts_left > 0:
            cc, ii = todo.popleft()
            for part in self.chains[cc].parts[ii:]:
                parts_left -= 1
                if parts_left <= 0:
                    break
                for t in part.texts:
                    if t not in out and len(out) < _MAX_TEXTS:
                        out.append(t)
                for k in sorted(part.assigned):
                    if k not in seen_keys and len(seen_keys) < _TEXT_SEARCH_KEYS:
                        seen_keys.add(k)
                        todo.extend(self.gated_by.get(k, [])[:_TEXT_SEARCH_PARTS])
        return out


def find_content_branches(ast: nodes.Template, is_trigger: Callable[[str], bool]) -> list[BranchResult]:
    """Returns every branch whose test reads message content for a trigger string."""
    a = _Analysis(ast, is_trigger)
    results: list[BranchResult] = []
    for c, chain in enumerate(a.chains):
        if not chain.reported:
            continue
        for i, test in enumerate(chain.tests):
            if not a.touches_content(test):
                continue
            lits = a.literals(test)
            if not lits:
                continue
            problem = chain.suffix_problem[i]
            if problem is None and chain.suffix_bad_key[i] is not None:
                problem = a._bad_reason(chain.suffix_bad_key[i])
            results.append(
                BranchResult(
                    node=chain.nodes[i],
                    triggers=[lit for lit, pol in lits.items() if pol >= 0],
                    absent=[lit for lit, pol in lits.items() if pol < 0],
                    problem=problem,
                    texts=a.texts(c, i),
                )
            )
    return results
