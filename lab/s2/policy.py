"""Section 2 · autoscaling policies.  YOU EDIT THIS FILE (policy_queue).

A policy is called every DECIDE_EVERY seconds with an observation and a dict it may use
as memory. It returns the number of workers it wants (the controller clamps to [MIN, MAX]).

    Obs fields:
      t            seconds since start
      waiting      tasks in the queue, not started
      running      tasks being served right now
      ready        workers that finished cold start and take work
      starting     workers still in cold start (they cost money, serve nothing)
      cpu          mean CPU utilisation of ready workers, 0..1
      cold_s       cold start of one worker, seconds (from your Section 1 result)
      capacity     tasks/s one ready worker can serve
"""
from __future__ import annotations

import math
from dataclasses import dataclass

MIN_WORKERS, MAX_WORKERS = 1, 16
DECIDE_EVERY = 5


@dataclass
class Obs:
    t: float
    waiting: int
    running: int
    ready: int
    starting: int
    cpu: float
    cold_s: float
    capacity: float


def policy_cpu(obs: Obs, mem: dict) -> int:
    """Baseline, shaped like the Kubernetes HPA: desired = ceil(current * metric / target),
    tolerance 10 %, scale-down only after the recommendation has stayed lower for 30 s."""
    target, tol, window = 0.60, 0.10, 30
    current = obs.ready + obs.starting
    ratio = obs.cpu / target
    desired = current if abs(ratio - 1) <= tol else math.ceil(current * ratio)
    hist = mem.setdefault("recs", [])
    hist.append((obs.t, desired))
    mem["recs"] = hist = [(t, d) for t, d in hist if obs.t - t <= window]
    if desired < current:
        desired = max(d for _, d in hist)
    return desired


def policy_queue(obs: Obs, mem: dict) -> int:
    """Scale on estimated arrival rate + queue drain, counting starting workers.

    * Estimate arrival rate from served rate plus queue-depth delta over dt, smoothed via EWMA
    * Steady-state workers target 85% utilization; backlog drain targets the 2.0 s SLO window
    * Starting workers are counted in `current`, so we never double-order during cold start
    * Scale-up reacts immediately; scale-down holds peak recent need for clamp(cold_s, 15s, 30s)
    """
    prev_w = mem.get("prev_w", 0)
    prev_r = mem.get("prev_r", obs.ready)
    prev_t = mem.get("prev_t", obs.t - DECIDE_EVERY)
    dt = max(1.0, obs.t - prev_t)

    served_est = (
        obs.running
        if obs.waiting == 0
        else max(obs.running, 0.5 * (prev_r + obs.ready) * obs.capacity)
    )
    lam_inst = max(0.0, served_est + (obs.waiting - prev_w) / dt)
    lam_ewma = lam_inst if "lam" not in mem else 0.6 * lam_inst + 0.4 * mem["lam"]
    mem["lam"] = lam_ewma
    mem["prev_w"] = obs.waiting
    mem["prev_r"] = obs.ready
    mem["prev_t"] = obs.t

    lam_use = max(lam_inst, lam_ewma)
    cap = max(1e-9, obs.capacity)
    need_steady = lam_use / (cap * 0.85)
    need_drain = obs.waiting / (cap * 2.0)
    need = max(MIN_WORKERS, math.ceil(need_steady + need_drain))

    current = obs.ready + obs.starting
    hold = max(15.0, min(30.0, obs.cold_s))
    hist = mem.setdefault("hist", [])
    hist.append((obs.t, need))
    mem["hist"] = hist = [(t, d) for t, d in hist if obs.t - t <= hold]
    if need >= current:
        return need
    return max(MIN_WORKERS, max(d for _, d in hist))


POLICIES = {"cpu": policy_cpu, "queue": policy_queue}
