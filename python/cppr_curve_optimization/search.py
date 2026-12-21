"""Notch-count search.

The PCC and Cosserat stages tune continuous values (depths, heights, rings, actuation, rolls) for a
fixed number of notches per section. :func:`optimize_notch_counts` runs that full pipeline for
several notch counts and ranks the results the same way the stages rank their own passes: inside
the strain limit first (also under the tip load, when one is set), then by fit error with any
stiffness and tip-direction terms folded in.
"""

from __future__ import annotations

import functools
import itertools
import time
import traceback
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Literal, Sequence

import numpy as np

from cppr_curve_optimization.design import SectionSpec
from cppr_curve_optimization.optimizer import (
    MIN_UNCUT_MM,
    OptimizationResult,
    _better,
    initialize_robot_for_curve,
    optimize_cosserat,
    optimize_pcc,
)

SearchMode = Literal["equal", "refine", "grid"]


@dataclass
class NotchCountCandidate:
    """One notch-count combination and its optimized design (``result`` is None if it failed)."""

    counts: tuple[int, ...]
    result: OptimizationResult | None
    seconds: float
    error: str | None = None

    def summary(self, safety_factor: float = 1.0) -> str:
        n = "/".join(str(c) for c in self.counts)
        if self.result is None:
            return f"{n:>7}  failed: {self.error}"
        r = self.result
        util = r.max_utilization * safety_factor
        parts = [
            f"{n:>7}",
            f"rms {r.metrics.rms_mm:5.2f}",
            f"tip {r.metrics.tip_error_mm:5.2f} mm",
            f"strain {100 * r.solve.max_strain:4.2f}%",
            f"limit use {util:4.2f}{'' if util <= 1.0 + 1e-6 else ' OVER'}",
        ]
        if r.tip_angle_deg is not None:
            parts.append(f"tip dir {r.tip_angle_deg:4.1f} deg")
        if r.tip_load is not None:
            parts.append(f"{r.tip_load.force_n:g} N -> {r.tip_load.deflection_mm:4.2f} mm ({r.tip_load.stiffness_n_per_mm:.2f} N/mm)")
        parts.append(f"score {r.score_mm:5.2f}")
        parts.append(f"{self.seconds:4.0f}s")
        return " | ".join(parts)


@dataclass
class NotchCountSearch:
    """All candidates, best first (failed ones last)."""

    candidates: list[NotchCountCandidate]
    safety_factor: float = 1.0
    seconds: float = 0.0
    evaluated: list[tuple[int, ...]] = field(default_factory=list)

    @property
    def best(self) -> NotchCountCandidate:
        return self.candidates[0]

    @property
    def result(self) -> OptimizationResult:
        if self.best.result is None:
            raise RuntimeError("every notch-count candidate failed")
        return self.best.result

    def table(self) -> str:
        return "\n".join(c.summary(self.safety_factor) for c in self.candidates)


def _run_counts(
    counts: tuple[int, ...],
    target_mm: np.ndarray,
    template_sections: list[SectionSpec],
    init_kwargs: dict[str, Any],
    pcc_kwargs: dict[str, Any],
    cosserat_kwargs: dict[str, Any],
) -> NotchCountCandidate:
    t0 = time.time()
    try:
        init = initialize_robot_for_curve(
            target_mm, template_sections=template_sections, segments_per_section=list(counts), **init_kwargs
        )
        pcc = optimize_pcc(init, target_mm, **pcc_kwargs)
        cos = optimize_cosserat(pcc.robot, target_mm, **cosserat_kwargs)
        return NotchCountCandidate(tuple(counts), cos, time.time() - t0)
    except Exception as exc:  # a failed candidate must not stop the search
        msg = f"{type(exc).__name__}: {exc}"
        return NotchCountCandidate(tuple(counts), None, time.time() - t0, error=msg + "\n" + traceback.format_exc(limit=3))


def _rank(cands: list[NotchCountCandidate], strain_aware: bool, safety_factor: float) -> list[NotchCountCandidate]:
    ok = [c for c in cands if c.result is not None]
    failed = [c for c in cands if c.result is None]

    def cmp(a: NotchCountCandidate, b: NotchCountCandidate) -> int:
        if _better(a.result, b.result, strain_aware, safety_factor):
            return -1
        if _better(b.result, a.result, strain_aware, safety_factor):
            return 1
        return 0

    return sorted(ok, key=functools.cmp_to_key(cmp)) + failed


def optimize_notch_counts(
    target_mm: np.ndarray,
    *,
    template_sections: Sequence[SectionSpec],
    counts: Sequence[int] = range(7, 13),
    mode: SearchMode = "refine",
    refine_radius: int = 1,
    min_uncut_mm: float = MIN_UNCUT_MM,
    gravity_enabled: bool = False,
    pcc_kwargs: dict[str, Any] | None = None,
    cosserat_kwargs: dict[str, Any] | None = None,
    max_workers: int = 1,
    verbose: bool = True,
) -> NotchCountSearch:
    """Optimizes the notch count of every section by running the full pipeline for each candidate.

    ``counts`` are the notch counts to try per section. ``mode``:

    * ``"equal"``: every section gets the same count, one run per value in ``counts``.
    * ``"refine"`` (default): ``"equal"`` first, then each section's count is moved up to
      ``refine_radius`` away from the best equal count, independently per section (within
      ``counts``).
    * ``"grid"``: every combination of ``counts`` across sections (``len(counts) ** sections``
      runs).

    ``pcc_kwargs`` and ``cosserat_kwargs`` go to :func:`optimize_pcc` and
    :func:`optimize_cosserat` (e.g. ``strain_safety_factor``, ``max_depth_frac``,
    ``min_section_length_mm``, ``optimize_notch_heights``, ``tip_force_n``); ``min_uncut_mm`` is
    passed to every stage. Each run takes as long as a single optimization, so ``max_workers`` > 1
    runs candidates in parallel processes.
    """
    templates = list(template_sections)
    n_sec = len(templates)
    values = sorted({int(c) for c in counts if int(c) >= 1})
    if not values:
        raise ValueError("counts must contain at least one positive notch count")
    if mode not in ("equal", "refine", "grid"):
        raise ValueError("mode must be 'equal', 'refine' or 'grid'")
    pcc_kw = {"min_uncut_mm": min_uncut_mm, **(pcc_kwargs or {})}
    cos_kw = {"min_uncut_mm": min_uncut_mm, "verbose": False, **(cosserat_kwargs or {})}
    init_kw = {"min_uncut_mm": min_uncut_mm, "gravity_enabled": gravity_enabled}
    safety = float(cos_kw.get("strain_safety_factor", 1.0))
    strain_aware = float(cos_kw.get("strain_weight", 200.0)) > 0.0
    target = np.asarray(target_mm, dtype=float)
    t_start = time.time()
    done: dict[tuple[int, ...], NotchCountCandidate] = {}

    def run_batch(batch: list[tuple[int, ...]]) -> None:
        batch = [b for b in batch if b not in done]
        if not batch:
            return
        if verbose:
            print(f"Notch-count search: running {len(batch)} candidate(s): {', '.join('/'.join(map(str, b)) for b in batch)}", flush=True)
        args = (target, templates, init_kw, pcc_kw, cos_kw)
        if max_workers > 1 and len(batch) > 1:
            with ProcessPoolExecutor(max_workers=min(max_workers, len(batch))) as pool:
                results = list(pool.map(_run_counts, batch, *[itertools.repeat(a) for a in args]))
        else:
            results = [_run_counts(b, *args) for b in batch]
        for cand in results:
            done[cand.counts] = cand
            if verbose:
                print("  " + cand.summary(safety), flush=True)

    if mode == "grid":
        run_batch([tuple(c) for c in itertools.product(values, repeat=n_sec)])
    else:
        run_batch([(v,) * n_sec for v in values])
        if mode == "refine" and n_sec > 1 and refine_radius > 0:
            best_equal = _rank(list(done.values()), strain_aware, safety)[0].counts
            lo, hi = values[0], values[-1]
            axes = [
                [c for c in range(b - refine_radius, b + refine_radius + 1) if lo <= c <= hi]
                for b in best_equal
            ]
            run_batch([tuple(c) for c in itertools.product(*axes)])

    ranked = _rank(list(done.values()), strain_aware, safety)
    out = NotchCountSearch(ranked, safety_factor=safety, seconds=time.time() - t_start, evaluated=list(done))
    if verbose:
        print(f"\nNotch-count search finished in {out.seconds:.0f}s; best first:")
        print(out.table())
    return out
