from __future__ import annotations

import os
import sys
from contextvars import ContextVar, Token
from dataclasses import dataclass
from functools import cache
from time import perf_counter

from rich.console import Console


class ProfilerWatch:
    def __init__(self, name, profiler, stack_level=0):
        t0 = perf_counter()
        stack = sys._getframe(stack_level + 1)
        self._filename = stack.f_code.co_filename + ":" + str(stack.f_lineno)
        self.name = name
        self.profiler = profiler
        self.t0 = -1
        self.sub_watches = {}
        self._profiler_token: Token[ProfilerWatch | None] | None = None
        self.dt = perf_counter() - t0
        self.total_time = 0
        self.runs = 0

    def __enter__(self):
        self._profiler_token = self.profiler._current_watch.set(self)
        self.t0 = perf_counter()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self.t0 < 0:
            return
        self.total_time += perf_counter() - self.t0
        if self._profiler_token is not None:
            self.profiler._current_watch.reset(self._profiler_token)
        self.runs += 1
        self.t0 = -1

    def sub(self, name="", stack_level=0):
        if name in self.sub_watches:
            return self.sub_watches[name]
        profiler = ProfilerWatch(name, self.profiler, stack_level=stack_level + 1)
        self.sub_watches[name] = profiler
        return profiler

    def _max_depth(self):
        max_depth = 0
        for sub_profiler in self.sub_watches.values():
            max_depth = max(max_depth, 1 + sub_profiler._max_depth())
        return max_depth

    def _total_dt(self):
        total_dt = self.dt
        for sub_profiler in self.sub_watches.values():
            total_dt += sub_profiler._total_dt()
        return total_dt

    def _name_length(self, depth=0):
        name_length = len(self.name) + 4 * depth
        for sub_profiler in self.sub_watches.values():
            name_length = max(name_length, sub_profiler._name_length(depth + 1))
        return name_length

    def _format_stats(self, max_n_width: int = 0, max_avg_width: int = 0) -> str:
        if self.runs <= 1:
            return ""
        n_str = f"n={self.runs}".ljust(max_n_width)
        avg_str = time2str(self.total_time / self.runs, length=max_avg_width)
        return f"({n_str}, μ={avg_str})"

    def pretty_print(
        self,
        name_length=None,
        parent_t: list[float] | None = None,
        max_width: int | None = 120,
        tree_indent: int = 0,
        trunc_cols: int = 0,
        max_n_width: int = 0,
        max_avg_width: int = 0,
    ):
        t = self.total_time - self._total_dt()
        if parent_t is None:
            parent_t = []

        if name_length is None:
            name_length = self._name_length()
            if max_width is not None:
                # Laisse suffisamment de place à droite pour les colonnes de % + temps + (n=..., μ=...)
                # sans qu'un bloc avec statistiques ne décale l'alignement vertical
                name_length = min(name_length, max(16, max_width - 55))

        def bold(s):
            return f"[bold]{s}[/bold]"

        def grey(s):
            return f"[bright_black]{s}[/bright_black]"

        # 1. Nom (tronqué si nécessaire) + remplissage exact jusqu'à la colonne des temps
        display_name = self.name
        if max_width is not None and len(display_name) > name_length:
            display_name = display_name[: max(1, name_length - 1)] + "…" if name_length > 1 else "…"

        res = _format_link(display_name, self._filename)
        if self._max_depth() > 1:
            res = bold(res)
        res += " " * (max(0, name_length - len(display_name))) + " "

        # 2. Colonnes de pourcentages (chaque colonne fait strictement 9 caractères)
        times = ""
        if trunc_cols > 0:
            times += grey(format_percentage(t / parent_t[0], 7)) + "  "
            times += grey("...") + "  "
            visible_parents = parent_t[1 + trunc_cols :]
        else:
            visible_parents = parent_t

        if len(visible_parents) > 0:
            for T in visible_parents[:-1]:
                times += grey(format_percentage(t / T, 7)) + "  "
            times += grey(" ↳" + format_percentage(t / visible_parents[-1], 5)) + "  "

        # 3. Temps total + statistiques
        times += bold(time2str(self.total_time, length=7)) + "  "
        stats = self._format_stats(max_n_width, max_avg_width)
        res += (times + stats).rstrip()

        # 4. Enfants directs (sous-branche)
        if self.sub_watches:
            child_tree_indent = tree_indent + 4
            child_name_len = name_length - 4
            child_parent_t = parent_t + [t]
            child_trunc = trunc_cols

            child_max_n_width = max(
                (len(f"n={w.runs}") for w in self.sub_watches.values() if w.runs > 1),
                default=0,
            )
            child_max_avg_width = max(
                (len(time2str(w.total_time / w.runs, length=0)) for w in self.sub_watches.values() if w.runs > 1),
                default=0,
            )

            if max_width is not None:
                max_stats_len = max(
                    (len(w._format_stats(child_max_n_width, child_max_avg_width)) for w in self.sub_watches.values()),
                    default=0,
                )
                min_name_len = 12

                def calc_cols_width(tc):
                    if tc > 0:
                        vis = max(1, len(child_parent_t) - 1 - tc)
                        return 9 + 5 + 9 * vis
                    return 9 * len(child_parent_t)

                fixed_no_name = child_tree_indent + 1 + 9 + max_stats_len

                if child_name_len < min_name_len or (
                    fixed_no_name + child_name_len + calc_cols_width(child_trunc) > max_width
                ):
                    child_name_len = max(min_name_len, child_name_len)
                    avail_for_name = max_width - fixed_no_name - calc_cols_width(child_trunc)
                    if avail_for_name < child_name_len:
                        if avail_for_name >= min_name_len:
                            child_name_len = avail_for_name
                        else:
                            child_name_len = min_name_len
                            avail_for_cols = max_width - fixed_no_name - child_name_len
                            if avail_for_cols < 9 * len(child_parent_t):
                                max_right_cols = max(1, (avail_for_cols - 14) // 9)
                                child_trunc = max(0, len(child_parent_t) - 1 - max_right_cols)

            for i, sub_watch in enumerate(self.sub_watches.values()):
                sub_res = sub_watch.pretty_print(
                    child_name_len,
                    parent_t=child_parent_t,
                    max_width=max_width,
                    tree_indent=child_tree_indent,
                    trunc_cols=child_trunc,
                    max_n_width=child_max_n_width,
                    max_avg_width=child_max_avg_width,
                )
                if i == len(self.sub_watches) - 1:
                    res += "\n└── " + sub_res.replace("\n", "\n    ")
                else:
                    res += "\n├── " + sub_res.replace("\n", "\n│   ")
        return res


class DummyWatch(ProfilerWatch):
    def __init__(self): ...

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        pass

    def sub(self, name="", stack_level=0):
        return self

    def __getattribute__(self, item):
        if item in ("__class__", "sub", "__enter__", "__exit__"):
            return super().__getattribute__(item)
        raise AttributeError(f"DummyWatch has no attribute '{item}'")


def time2str(float, length=8):
    if float < 1e-3:
        return f"{float * 1e6:.1f}µs".rjust(length)
    elif float < 1:
        return f"{float * 1e3:.1f}ms".rjust(length)
    else:
        return f"{float:.1f}s".rjust(length)


def format_percentage(value, length=4, max_precision=2):
    value *= 100
    if value < 0.1:
        return f"{value * 10:.{min(length - 3, max_precision)}f}‰".rjust(length)
    if value >= 10:
        if length >= 5:
            return f"{value:.0f}%".rjust(length)
        else:
            return f"{value:.{min(length - 4, max_precision)}f}%".rjust(length)
    return f"{value:.{min(length - 3, max_precision)}f}%".rjust(length)


@cache
def _is_vscode_terminal() -> bool:
    return os.environ.get("TERM_PROGRAM") == "vscode" or any(k.startswith("VSCODE_") for k in os.environ)


@cache
def _is_vscode_remote() -> bool:
    return bool(
        os.environ.get("SSH_CONNECTION")
        or os.environ.get("SSH_CLIENT")
        or "/.vscode-server/" in os.environ.get("VSCODE_GIT_ASKPASS_MAIN", "")
    )


def _format_link(name: str, filename: str) -> str:
    if _is_vscode_terminal():
        if _is_vscode_remote():
            import socket

            remote_host = os.environ.get("VSCODE_REMOTE_NAME") or socket.getfqdn()
            prefix = remote_host if "+" in remote_host else f"ssh-remote+{remote_host}"
            uri = f"vscode://vscode-remote/{prefix}{filename}"
        else:
            uri = f"vscode://file{filename}"
    else:
        uri = f"file://{filename}"

    return f"[link={uri}]{name}[/link]"


def watch(name, sub: bool = True) -> ProfilerWatch:
    profiler = _current_profiler.get()
    if profiler is None:
        return DUMMY_WATCH
    return profiler.get(name, sub=sub, stack_level=1)


class Profiler:
    def __init__(self, name: str | None = None, reset=True, print=True):
        self.name = name
        self.print = print
        self.reset = reset
        self._profiler_token = None
        self.watches: dict[str, ProfilerWatch] = {}
        self._current_watch: ContextVar[ProfilerWatch | None] = ContextVar("current_watch", default=None)

    def __enter__(self):
        if self.reset:
            self.reset_watches()
        self._profiler_token = _current_profiler.set(self)
        if self.name:
            self.get(self.name, sub=False, stack_level=1).__enter__()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self._profiler_token is not None:
            _current_profiler.reset(self._profiler_token)
        for watch in self.watches.values():
            watch.__exit__(exc_type, exc_val, exc_tb)
        if self.print:
            self.print_all()

    def reset_watches(self, name=None):
        if name is None:
            self.watches.clear()
        elif isinstance(name, str):
            self.watches.pop(name, None)
        else:
            for n in name:
                self.watches.pop(n, None)

    def get(self, name, sub: bool = True, stack_level=0) -> ProfilerWatch:
        if sub and (current_watch := self._current_watch.get()) is not None:
            return current_watch.sub(name, stack_level=stack_level + 1)
        if name in self.watches:
            return self.watches[name]
        watch = ProfilerWatch(name, self, stack_level=stack_level + 1)
        self.watches[name] = watch
        return watch

    def current_watch(self) -> ProfilerWatch | None:
        return self._current_watch.get()

    def print_all(self, width=120):
        console = Console(highlight=False, width=width)
        printer = PrettyPrinter(max_width=width)
        for watch in self.watches.values():
            console.print(printer.render(watch))
            # console.print(watch.pretty_print(max_width=width))
        console.file.flush()

    def timing(self, step: str | tuple[str, ...], *, avg=True) -> float:
        if isinstance(step, str):
            step = tuple(step.split("->"))
        w = self.watches[step[0]]
        for name in step[1:]:
            w = w.sub_watches.get(name, None)
            if w is None:
                raise ValueError(f"Profiler has no watch named '{'->'.join(step)}'")
        return w.total_time / w.runs if avg else w.total_time


_current_profiler: ContextVar[Profiler | None] = ContextVar("current_profiler", default=None)

DUMMY_WATCH = DummyWatch()


@dataclass(frozen=True)
class _BranchLayout:
    """Paramètres d'affichage partagés par tous les enfants directs d'une même sous-branche."""

    name_length: int
    tree_indent: int
    trunc_cols: int
    max_n_width: int
    max_avg_width: int


class PrettyPrinter:
    """Render a hierarchical tree of `ProfilerWatch` instances with aligned columns."""

    COL_WIDTH = 9
    MIN_ROOT_NAME_LEN = 28
    MIN_CHILD_NAME_LEN = 12

    def __init__(self, max_width: int | None = 120):
        """Initialize the pretty printer.

        Parameters
        ----------
        max_width : int | None, optional
            Maximum line width in characters before truncating names and
            collapsing intermediate percentage columns. Pass ``None`` to disable
            truncation. Default is 120.
        """
        self.max_width = max_width

    def render(self, root: ProfilerWatch) -> str:
        """Render the complete profiling tree rooted at ``root``.

        Parameters
        ----------
        root : ProfilerWatch
            Root watch node to format.

        Returns
        -------
        str
            Formatted Rich-markup string representing the profiling tree.
        """
        name_length = root._name_length()
        if self.max_width is not None:
            global_limit = self._compute_global_name_length(root)
            name_length = min(name_length, max(self.MIN_ROOT_NAME_LEN, global_limit))

        layout = _BranchLayout(
            name_length=name_length,
            tree_indent=0,
            trunc_cols=0,
            max_n_width=0,
            max_avg_width=0,
        )
        return self._render_node(root, parent_t=[], layout=layout)

    def _compute_global_name_length(
        self, node: ProfilerWatch, depth: int = 0, max_n_w: int = 0, max_avg_w: int = 0
    ) -> int:
        """Compute the maximum root name column width that fits within ``max_width``.

        Parameters
        ----------
        node : ProfilerWatch
            Current watch node being inspected.
        depth : int, optional
            Depth of ``node`` relative to the root. Default is 0.
        max_n_w : int, optional
            Maximum width of the ``n=...`` label among sibling watches. Default is 0.
        max_avg_w : int, optional
            Maximum width of the average duration among sibling watches. Default is 0.

        Returns
        -------
        int
            Maximum root name width allowed so that ``node`` and its descendants
            do not exceed ``max_width``.
        """
        assert self.max_width is not None
        stats_len = len(self._format_stats(node, max_n_w, max_avg_w))
        right_width = 1 + self.COL_WIDTH * (depth + 1) + stats_len
        allowed = self.max_width - right_width

        if node.sub_watches:
            child_n_w, child_avg_w = self._stats_widths(node.sub_watches.values())
            for child in node.sub_watches.values():
                allowed = min(
                    allowed,
                    self._compute_global_name_length(child, depth + 1, child_n_w, child_avg_w),
                )
        return allowed

    def _render_node(self, node: ProfilerWatch, parent_t: list[float], layout: _BranchLayout) -> str:
        """Recursively render a node and its child sub-branches.

        Parameters
        ----------
        node : ProfilerWatch
            Watch node to render.
        parent_t : list[float]
            Net durations of all ancestor nodes from the root down to the parent.
        layout : _BranchLayout
            Layout parameters shared across sibling nodes at this level.

        Returns
        -------
        str
            Formatted string for ``node`` and its subtree.
        """
        t = node.total_time - node._total_dt()
        res = self._format_line(node, t, parent_t, layout)

        if not node.sub_watches:
            return res

        child_parent_t = parent_t + [t]
        child_layout = self._compute_branch_layout(node.sub_watches.values(), child_parent_t, layout)

        children = list(node.sub_watches.values())
        for i, sub_watch in enumerate(children):
            sub_res = self._render_node(sub_watch, child_parent_t, child_layout)
            if i == len(children) - 1:
                res += "\n└── " + sub_res.replace("\n", "\n    ")
            else:
                res += "\n├── " + sub_res.replace("\n", "\n│   ")
        return res

    def _compute_branch_layout(self, children, parent_t: list[float], parent_layout: _BranchLayout) -> _BranchLayout:
        """Compute alignment and truncation rules for direct children of a node.

        Parameters
        ----------
        children : Iterable[ProfilerWatch]
            Direct child watches belonging to the sub-branch.
        parent_t : list[float]
            Net durations of all ancestor nodes including the immediate parent.
        parent_layout : _BranchLayout
            Layout parameters used by the parent level.

        """
        child_tree_indent = parent_layout.tree_indent + 4
        child_name_len = parent_layout.name_length - 4
        child_trunc = parent_layout.trunc_cols
        max_n_w, max_avg_w = self._stats_widths(children)

        if self.max_width is not None:
            max_stats_len = max((len(self._format_stats(w, max_n_w, max_avg_w)) for w in children), default=0)
            fixed_no_name = child_tree_indent + 1 + self.COL_WIDTH + max_stats_len

            if child_name_len < self.MIN_CHILD_NAME_LEN or (
                fixed_no_name + child_name_len + self._cols_width(len(parent_t), child_trunc) > self.max_width
            ):
                child_name_len = max(self.MIN_CHILD_NAME_LEN, child_name_len)
                avail_for_name = self.max_width - fixed_no_name - self._cols_width(len(parent_t), child_trunc)

                if avail_for_name >= self.MIN_CHILD_NAME_LEN:
                    child_name_len = min(child_name_len, avail_for_name)
                else:
                    child_name_len = self.MIN_CHILD_NAME_LEN
                    avail_for_cols = self.max_width - fixed_no_name - child_name_len
                    if avail_for_cols < self.COL_WIDTH * len(parent_t):
                        max_right_cols = max(1, (avail_for_cols - (self.COL_WIDTH + 5)) // self.COL_WIDTH)
                        child_trunc = max(0, len(parent_t) - 1 - max_right_cols)

        return _BranchLayout(
            name_length=child_name_len,
            tree_indent=child_tree_indent,
            trunc_cols=child_trunc,
            max_n_width=max_n_w,
            max_avg_width=max_avg_w,
        )

    def _cols_width(self, num_parents: int, trunc_cols: int) -> int:
        """Calculate the total character width occupied by percentage columns.

        Parameters
        ----------
        num_parents : int
            Total number of ancestor levels.
        trunc_cols : int
            Number of intermediate percentage columns collapsed into ``...``.
        """
        if trunc_cols > 0:
            visible_right = max(1, num_parents - 1 - trunc_cols)
            return self.COL_WIDTH + 5 + self.COL_WIDTH * visible_right
        return self.COL_WIDTH * num_parents

    def _format_line(self, node: ProfilerWatch, t: float, parent_t: list[float], layout: _BranchLayout) -> str:
        """Format a single watch row without its tree prefix or children.

        Parameters
        ----------
        node : ProfilerWatch
            Watch node to format.
        t : float
            Net duration of ``node`` excluding profiler overhead.
        parent_t : list[float]
            Net durations of all ancestor nodes.
        layout : _BranchLayout
            Layout parameters governing column widths and truncation.
        """
        name_part = self._format_name(node, layout.name_length)
        pct_part = self._format_percentages(t, parent_t, layout.trunc_cols)
        total_part = f"[bold]{self.time2str(node.total_time, length=7)}[/bold]  "
        stats_part = self._format_stats(node, layout.max_n_width, layout.max_avg_width)
        return (name_part + pct_part + total_part + stats_part).rstrip()

    def _format_name(self, node: ProfilerWatch, name_length: int) -> str:
        """Format and pad the watch name with a clickable source link.

        Parameters
        ----------
        node : ProfilerWatch
            Watch node whose name and source location are formatted.
        name_length : int
            Target column width for the name field.
        """
        display_name = node.name
        if self.max_width is not None and len(display_name) > name_length:
            display_name = display_name[: max(1, name_length - 1)] + "…" if name_length > 1 else "…"

        link = self._format_link(display_name, node._filename)
        if node._max_depth() > 1:
            link = f"[bold]{link}[/bold]"
        padding = " " * max(0, name_length - len(display_name))
        return f"{link}{padding} "

    def _format_percentages(self, t: float, parent_t: list[float], trunc_cols: int) -> str:
        """Format ancestor percentage columns, collapsing middle columns if needed.

        Parameters
        ----------
        t : float
            Net duration of the current watch node.
        parent_t : list[float]
            Net durations of all ancestor nodes from root to immediate parent.
        trunc_cols : int
            Number of intermediate columns to replace with ``...``.
        """
        if not parent_t:
            return ""

        def grey(s: str) -> str:
            return f"[bright_black]{s}[/bright_black]"

        parts: list[str] = []
        if trunc_cols > 0:
            parts.append(grey(self.format_percentage(t / parent_t[0], 7)) + "  ")
            parts.append(grey("...") + "  ")
            visible_parents = parent_t[1 + trunc_cols :]
        else:
            visible_parents = parent_t

        for T in visible_parents[:-1]:
            parts.append(grey(self.format_percentage(t / T, 7)) + "  ")
        parts.append(grey(" ↳" + self.format_percentage(t / visible_parents[-1], 5)) + "  ")
        return "".join(parts)

    @classmethod
    def _stats_widths(cls, watches) -> tuple[int, int]:
        """Compute maximum column widths for run counts and average times in a branch.

        Parameters
        ----------
        watches : Iterable[ProfilerWatch]
            Sibling watch nodes in the sub-branch.

        Returns
        -------
        tuple[int, int]
            Pair ``(max_n_width, max_avg_width)`` for nodes with ``runs > 1``.
        """
        multi_runs = [w for w in watches if w.runs > 1]
        if not multi_runs:
            return 0, 0
        max_n = max(len(f"n={w.runs}") for w in multi_runs)
        max_avg = max(len(cls.time2str(w.total_time / w.runs, length=0)) for w in multi_runs)
        return max_n, max_avg

    @classmethod
    def _format_stats(cls, node: ProfilerWatch, max_n_width: int = 0, max_avg_width: int = 0) -> str:
        """Format run count and right-aligned average duration when ``runs > 1``.

        Parameters
        ----------
        node : ProfilerWatch
            Watch node whose statistics are formatted.
        max_n_width : int, optional
            Width to left-pad the ``n=...`` field. Default is 0.
        max_avg_width : int, optional
            Width to right-pad the average duration field. Default is 0.
        """
        if node.runs <= 1:
            return ""
        n_str = f"n={node.runs}".ljust(max_n_width)
        avg_str = cls.time2str(node.total_time / node.runs, length=max_avg_width)
        return f"({n_str}, μ={avg_str})"

    @staticmethod
    def time2str(value: float, length: int = 8) -> str:
        """Format a duration in seconds into a human-readable string (µs, ms, or s).

        Parameters
        ----------
        value : float
            Duration in seconds.
        length : int, optional
            Minimum width for right-justification. Default is 8.
        """
        if value < 1e-3:
            return f"{value * 1e6:.1f}µs".rjust(length)
        elif value < 1:
            return f"{value * 1e3:.1f}ms".rjust(length)
        else:
            return f"{value:.1f}s".rjust(length)

    @staticmethod
    def format_percentage(value: float, length: int = 4, max_precision: int = 2) -> str:
        """Format a ratio into a percentage or per-mille string.

        Parameters
        ----------
        value : float
            Ratio in ``[0, 1]`` (or greater) to format.
        length : int, optional
            Minimum width for right-justification. Default is 4.
        max_precision : int, optional
            Maximum number of decimal places. Default is 2.
        """
        value *= 100
        if value < 0.1:
            return f"{value * 10:.{min(length - 3, max_precision)}f}‰".rjust(length)
        if value >= 10:
            if length >= 5:
                return f"{value:.0f}%".rjust(length)
            else:
                return f"{value:.{min(length - 4, max_precision)}f}%".rjust(length)
        return f"{value:.{min(length - 3, max_precision)}f}%".rjust(length)

    @staticmethod
    def _format_link(name: str, filename: str) -> str:
        """Wrap ``name`` in a Rich terminal hyperlink pointing to ``filename``.

        Parameters
        ----------
        name : str
            Visible label for the link.
        filename : str
            File path and line number (e.g. ``/path/to/file.py:42``).
        """
        if _is_vscode_terminal():
            if _is_vscode_remote():
                import socket

                remote_host = os.environ.get("VSCODE_REMOTE_NAME") or socket.getfqdn()
                prefix = remote_host if "+" in remote_host else f"ssh-remote+{remote_host}"
                uri = f"vscode://vscode-remote/{prefix}{filename}"
            else:
                uri = f"vscode://file{filename}"
        else:
            uri = f"file://{filename}"

        return f"[link={uri}]{name}[/link]"
