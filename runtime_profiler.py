"""
Lightweight runtime profiler for the process-chemistry route optimizer.

Purpose
-------
Reviewers asked for evidence that the reformulated program is computationally
tractable.  The MILP itself is only a small part of the end-to-end cost: the
dominant term is neural inference (context recommendation + WLN forward
evaluation), which is paid once per reaction node in the pruned network and is
reused across every weight configuration.  This module records both parts
separately so the two can be reported side by side.

What is measured
----------------
wall  — `time.perf_counter()`.  Primary metric.  Includes CBC subprocess time,
        MPS/LP file I/O and process spawn overhead, i.e. everything the user
        actually waits for.
cpu   — `time.process_time()`.  Sums over threads of *this* process and
        therefore EXCLUDES the CBC subprocess (CBC is spawned by PuLP as an
        external executable).  Reported as a secondary diagnostic only; for
        solve stages read the wall column.

For MILP solves, PuLP's own `prob.solutionTime` is recorded, which brackets
`solver.actualSolve()` — model export, CBC execution and solution parsing.

Usage
-----
    prof = RuntimeProfiler("doravirine")
    with prof.stage("graph_preprocessing"):
        ...
    with prof.stage("wln_feasibility_evaluation", sample=True):
        ...                       # per-item; sample=True keeps the distribution
    prof.record_solve("F1_min", prob, build_wall=t_build)
    prof.print_report()
    prof.to_json("runtime_doravirine.json")
"""

import json
import os
import platform
import sys
import time
from contextlib import contextmanager


def _binary_count(prob):
    """Number of binary variables in a PuLP problem."""
    n = 0
    for v in prob.variables():
        if v.cat == "Binary" or (
            v.cat == "Integer" and v.lowBound == 0 and v.upBound == 1
        ):
            n += 1
    return n


class RuntimeProfiler:
    """Accumulates wall/CPU time by named stage, plus per-solve MILP records."""

    def __init__(self, label=""):
        self.label = label
        self.stages = {}    # name -> {"wall": s, "cpu": s, "count": n}
        self.samples = {}   # name -> [per-invocation wall times]
        self.solves = []    # [{"label", "wall", "pulp_wall", "build_wall", size...}]
        self.meta = {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "processor": platform.processor() or platform.machine(),
            "cpu_count": os.cpu_count(),
        }
        self.sizes = {}     # network size descriptors (nodes, reactions, ...)
        self._t0_wall = time.perf_counter()
        self._t0_cpu = time.process_time()

    # ---------------------------------------------------------------- stages
    def add(self, name, wall, cpu=0.0, sample=False):
        rec = self.stages.setdefault(name, {"wall": 0.0, "cpu": 0.0, "count": 0})
        rec["wall"] += wall
        rec["cpu"] += cpu
        rec["count"] += 1
        if sample:
            self.samples.setdefault(name, []).append(wall)

    @staticmethod
    def start():
        """Return an opaque (wall, cpu) marker for use with `stop()`."""
        return time.perf_counter(), time.process_time()

    def stop(self, name, marker, sample=False):
        """Close a `start()` marker and accumulate it under `name`."""
        self.add(name, time.perf_counter() - marker[0],
                 time.process_time() - marker[1], sample)

    @contextmanager
    def stage(self, name, sample=False):
        w0, c0 = time.perf_counter(), time.process_time()
        try:
            yield
        finally:
            self.add(name, time.perf_counter() - w0, time.process_time() - c0, sample)

    # ---------------------------------------------------------------- solves
    def record_solve(self, label, prob, build_wall=None):
        """Record one MILP solve.  Call immediately after `prob.solve()`."""
        rec = {
            "label": label,
            "rows": prob.numConstraints(),
            "cols": prob.numVariables(),
            "binaries": _binary_count(prob),
            "solve_wall": float(getattr(prob, "solutionTime", 0.0) or 0.0),
            "solve_cpu_inproc": float(getattr(prob, "solutionCpuTime", 0.0) or 0.0),
            "build_wall": float(build_wall) if build_wall is not None else None,
        }
        self.solves.append(rec)
        # Model assembly is timed by the caller under "milp_model_assembly";
        # only the solve itself is accumulated here to avoid double counting.
        self.add("milp_solve", rec["solve_wall"])
        return rec

    def set_size(self, **kwargs):
        self.sizes.update(kwargs)

    # --------------------------------------------------------------- report
    def elapsed(self):
        return time.perf_counter() - self._t0_wall, time.process_time() - self._t0_cpu

    def summary(self):
        wall, cpu = self.elapsed()
        solve_wall = sum(s["solve_wall"] for s in self.solves)
        return {
            "label": self.label,
            "meta": self.meta,
            "sizes": self.sizes,
            "total_wall": wall,
            "total_cpu_inproc": cpu,
            "n_solves": len(self.solves),
            "milp_solve_wall_total": solve_wall,
            "milp_solve_wall_mean": solve_wall / len(self.solves) if self.solves else 0.0,
            "milp_solve_wall_max": max((s["solve_wall"] for s in self.solves), default=0.0),
            "milp_share_of_total": solve_wall / wall if wall > 0 else 0.0,
            "stages": self.stages,
            "solves": self.solves,
            "samples": self.samples,
        }

    def print_report(self, stream=None):
        out = stream or sys.stdout
        w, c = self.elapsed()
        s = self.summary()
        p = lambda *a: print(*a, file=out)
        p("\n" + "=" * 72)
        p(f"RUNTIME PROFILE{(': ' + self.label) if self.label else ''}")
        p("=" * 72)
        p(f"{self.meta['platform']} | {self.meta['processor']} | "
          f"{self.meta['cpu_count']} logical cores | Python {self.meta['python']}")
        if self.sizes:
            p("network: " + ", ".join(f"{k}={v}" for k, v in self.sizes.items()))
        p("-" * 72)
        p(f"{'stage':<38}{'calls':>7}{'wall (s)':>13}{'% total':>10}")
        p("-" * 72)
        for name, rec in sorted(self.stages.items(), key=lambda kv: -kv[1]["wall"]):
            p(f"{name:<38}{rec['count']:>7}{rec['wall']:>13.3f}"
              f"{100 * rec['wall'] / w if w else 0:>9.1f}%")
        p("-" * 72)
        p(f"{'TOTAL (wall)':<45}{w:>13.3f}{100.0:>9.1f}%")
        p(f"{'TOTAL (in-process CPU, excl. CBC subproc.)':<45}{c:>13.3f}")
        if self.solves:
            p("-" * 72)
            p(f"MILP solves: n={len(self.solves)}  "
              f"total={s['milp_solve_wall_total']:.3f} s  "
              f"mean={s['milp_solve_wall_mean']:.3f} s  "
              f"max={s['milp_solve_wall_max']:.3f} s  "
              f"({100 * s['milp_share_of_total']:.2f}% of end-to-end)")
            r0 = self.solves[0]
            p(f"MILP size: {r0['rows']} rows x {r0['cols']} cols "
              f"({r0['binaries']} binary)")
        for name, vals in self.samples.items():
            if vals:
                srt = sorted(vals)
                p(f"per-item {name}: n={len(vals)} "
                  f"mean={sum(vals) / len(vals):.3f} s "
                  f"median={srt[len(srt) // 2]:.3f} s "
                  f"min={srt[0]:.3f} s max={srt[-1]:.3f} s")
        p("=" * 72 + "\n")

    def to_json(self, path):
        with open(path, "w") as f:
            json.dump(self.summary(), f, indent=2)
        return path
