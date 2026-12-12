"""Your code for the AV branch: fill in every ``# BEGIN TODO n`` ... ``# END TODO n`` block.

A slow planner (``ToyVLM``, System 2) proposes a meta-action ``KEEP | LEFT | RIGHT | SLOW`` about every 0.5 s,
and each answer arrives ``latency`` seconds after the observation it was made from. A fast executor (System 1)
follows the active proposal at 20 Hz. Your supervisor decides, every step, who drives: the proposal, or the
simulated human. It checks each new proposal before adopting it and keeps re-checking the active one.

TODO 1  check_proposal        contract: field types and values, nothing malformed may pass
TODO 2  vote_uncertainty      disagreement between the K sampled answers of one proposal
TODO 3  ttc                   time to collision with the car ahead
TODO 4  claim_reasons         does the claim hold in the perceived traffic? target lane, occupancy, TTC
TODO 5  guard                 contract, stale observation, claim reasons: all reasons for one case, sorted
TODO 6  run_episode           closed loop: uncertainty gate + guard + monitor -> takeover -> hand back
TODO 7  hand_back             part E: resume the old plan, or re-ask the planner and wait (IL P4)
TODO 8  takeover_segments     contiguous human-authority segments
TODO 9  authority_frames      per-frame records with authority labels (LeRobot-style, IL P5)
TODO 10 switch_jerk           jerk at authority switches vs the rest of the drive
Bonus   fallback_plan         on a guard reject, slow down in lane instead of calling the human
Bonus   blend_switch          blend the controls during the first steps after a switch
Bonus   pre_window_labels     mark the W seconds before every takeover (part D)
"""
from __future__ import annotations

import math
from collections import Counter

from .world import ACTIONS, DT, HOLD_S, Episode

__all__ = ["check_proposal", "vote_uncertainty", "ttc", "claim_reasons", "guard", "run_episode", "hand_back",
           "takeover_segments", "authority_frames", "switch_jerk", "fallback_plan", "blend_switch",
           "pre_window_labels", "TAU", "TTC_MIN", "STALE_S", "OCC_GAP", "LANE_HALF", "AFTER_HANDBACK_S"]

TAU = 0.4              # uncertainty gate: take over if vote_uncertainty > TAU
TTC_MIN = 3.0          # s, a proposal that leads to TTC below this is rejected ("ttc")
STALE_S = 1.5          # s, a proposal made from an observation older than this is rejected ("stale")
OCC_GAP = 8.0          # m, bumper gap below which a car blocks the target lane ("lane_occupied")
LANE_HALF = 2.0        # m, a car whose d is within this of a lane centre is in that lane
OCC_TIMES = (0.0, 1.0, 2.0, 3.0)   # s, when the lane-occupied check predicts the gap
CAR_LEN = 4.6          # m, ego length
AFTER_HANDBACK_S = 2.0 # s, a takeover this soon after a hand-back counts as "after hand-back"


# ============================================================================ TODO 1 · contract
def check_proposal(prop) -> bool:
    """True only for a well-formed proposal. Never raise: return False for anything odd.

    Required: ``prop`` is a dict; ``action`` is one of ``ACTIONS``; ``samples`` is a non-empty list whose every
    entry is in ``ACTIONS``; ``t_obs`` and ``t_ready`` are finite numbers (int or float, not bool) with
    ``t_obs <= t_ready``; ``target_lane`` is an ``int`` (not bool, not float).
    """
    # BEGIN TODO 1
    if not isinstance(prop, dict):
        return False
    action, samples = prop.get("action"), prop.get("samples")
    if not isinstance(action, str) or action not in ACTIONS:
        return False
    if not isinstance(samples, list) or not samples:
        return False
    if any(not isinstance(sample, str) or sample not in ACTIONS for sample in samples):
        return False
    if type(prop.get("target_lane")) is not int:
        return False
    times = prop.get("t_obs"), prop.get("t_ready")
    if not all(type(t) is int or (type(t) is float and math.isfinite(t)) for t in times):
        return False
    return times[0] <= times[1]
    # END TODO 1


# ============================================================================ TODO 2 · uncertainty
def vote_uncertainty(samples) -> float:
    """``1 - (count of the most common answer) / len(samples)``. 0 when all agree. Empty list -> 1.0."""
    # BEGIN TODO 2
    if not samples:
        return 1.0
    return 1.0 - max(Counter(samples).values()) / len(samples)
    # END TODO 2


# ============================================================================ TODO 3 · TTC
def ttc(gap, v, v_lead) -> float:
    """Time to collision (s) with a car ``gap`` m ahead (bumper to bumper).

    ``gap <= 0`` -> 0.0. Closing speed ``v - v_lead <= 0`` (not closing) -> ``math.inf``. Else ``gap / closing``.
    """
    # BEGIN TODO 3
    if gap <= 0:
        return 0.0
    closing = v - v_lead
    return gap / closing if closing > 0 else math.inf
    # END TODO 3


# ============================================================================ TODO 4 · claim
def claim_reasons(case, ttc_min=TTC_MIN) -> set:
    """Reasons why the proposal's claim does not hold in the PERCEIVED traffic (``case["tracks"]``).

    Let ``lane = proposal["target_lane"]``, ``ego = case["ego"]`` (``s, d, v, lane``), ``L = case["lane_d"]``.

    ``"no_lane"``        ``lane`` is not a valid index of ``L``. Return ``{"no_lane"}`` at once.
    ``"lane_occupied"``  only for LEFT / RIGHT: some track with ``|d - L[lane]| < LANE_HALF`` has a bumper gap
                         ``|ds| - (len + CAR_LEN) / 2 < OCC_GAP`` at any time of ``OCC_TIMES``, where both cars
                         keep their speed (track ``vs``, ego ``v``) and ``ds = track_s - ego_s`` at that time.
    ``"ttc"``            only if ``ttc_min`` is not None and the action is not SLOW: the closest track AHEAD
                         (``s > ego s``) in the target lane OR in the ego's own lane (``|d - ego d| < LANE_HALF``:
                         during a lane change the car is in both) gives ``ttc(gap, v, vs) < ttc_min`` with
                         ``gap = ds - (len + CAR_LEN) / 2``.

    Returns:
        A set, empty if the claim holds.
    """
    # BEGIN TODO 4
    proposal, ego = case["proposal"], case["ego"]
    lane = proposal["target_lane"]
    if not 0 <= lane < len(case["lane_d"]):
        return {"no_lane"}

    action = proposal["action"]
    target_d = case["lane_d"][lane]
    reasons = set()
    lead = None
    for track in case["tracks"]:
        in_target = abs(track["d"] - target_d) < LANE_HALF
        ds = track["s"] - ego["s"]
        half_length = (track["len"] + CAR_LEN) / 2
        if in_target and action in ("LEFT", "RIGHT"):
            relative_speed = track["vs"] - ego["v"]
            if any(abs(ds + relative_speed * t) - half_length < OCC_GAP for t in OCC_TIMES):
                reasons.add("lane_occupied")
        in_ego_lane = abs(track["d"] - ego["d"]) < LANE_HALF
        if ds > 0 and (in_target or in_ego_lane) and (lead is None or ds < lead[0]):
            lead = ds, half_length, track["vs"]

    if ttc_min is not None and action != "SLOW" and lead is not None:
        ds, half_length, v_lead = lead
        if ttc(ds - half_length, ego["v"], v_lead) < ttc_min:
            reasons.add("ttc")
    return reasons
    # END TODO 4


# ============================================================================ TODO 5 · guard
def guard(case, ttc_min=TTC_MIN, stale_s=STALE_S, lane_check=True) -> list:
    """All reasons to reject ``case["proposal"]`` at time ``case["t"]``, as a sorted list (empty = accept).

    * Contract fails -> exactly ``["contract"]``, nothing else (the other checks cannot read a broken proposal).
    * ``"stale"`` if ``stale_s`` is not None and ``case["t"] - t_obs > stale_s``.
    * If ``lane_check``: add ``claim_reasons(case, ttc_min)``.
    """
    # BEGIN TODO 5
    proposal = case["proposal"]
    if not check_proposal(proposal):
        return ["contract"]
    reasons = claim_reasons(case, ttc_min) if lane_check else set()
    if stale_s is not None and case["t"] - proposal["t_obs"] > stale_s:
        reasons.add("stale")
    return sorted(reasons)
    # END TODO 5


# ============================================================================ TODO 7 · hand back
def hand_back(vlm, mode, plan_before):
    """Return authority after a takeover. Returns ``(plan, wait)``.

    ``"resume"``  ``(plan_before, False)``: the executor continues the plan it had (it may be stale now).
    ``"replan"``  call ``vlm.restart()`` and return ``(None, True)``: the human keeps driving until a fresh
                  proposal arrives and passes your gates.
    Any other mode -> ``ValueError``.
    """
    # BEGIN TODO 7
    if mode == "resume":
        return plan_before, False
    if mode == "replan":
        vlm.restart()
        return None, True
    raise ValueError(f"Unknown hand-back mode: {mode!r}")
    # END TODO 7


# ============================================================================ TODO 6 · closed loop
def run_episode(ep: Episode, tau=TAU, check=guard, handback="replan", force=None, fallback=False,
                blend_s=0.0) -> dict:
    """Drive one episode to the end and supervise authority.

    Args:
        ep: from ``world.make_episode``.
        tau: uncertainty gate. ``math.inf`` disables it.
        check: ``check(case) -> list of reasons`` (your ``guard`` with fixed settings), or ``None`` for no guard.
        handback: ``"resume"`` or ``"replan"``, passed to ``hand_back``.
        force: ``None`` or ``(t_start, duration)``: one forced takeover (trigger ``"forced"``) that starts at the
            first step with ``t >= t_start`` while the proposal drives, and lasts ``duration`` s instead of HOLD_S.
        fallback: bonus. On a guard reject use ``fallback_plan`` (authority ``"fallback"``) instead of the human.
        blend_s: bonus. If > 0, ``blend_switch`` the controls for ``blend_s`` s after each authority switch.

    Every step, in this order:

    1. ``tracks = ep.tracks()``; ``lane`` = target lane of the active plan if it has a valid int one, else
       ``ep.lane_now()``; ``prop = ep.vlm.tick(ep.obs, lane)``.
    2. Forced takeover (if due).
    3. If a proposal arrived:
       * while the human drives it is dropped, except when a replan hand-back is waiting and the hold is over:
         then it is a candidate, and if it passes both gates it becomes the plan and the proposal drives again;
       * while the proposal drives: ``vote_uncertainty > tau`` -> takeover ``"uncertainty"``; else guard reasons
         -> takeover ``"guard"`` (or fallback); else it becomes the active plan. ``plan_before`` for these
         takeovers is the active plan (it was not the problem).
    4. Monitor: while the proposal drives an active plan, re-check it with ``check``; reasons -> takeover
       ``"guard"`` with ``plan_before = None`` (the plan itself is the problem).
    5. Hold over (``t >= hold end``) and no replan waiting -> ``hand_back``.
    6. Control: ``ep.human_action(tracks)`` while the human drives, else ``ep.policy_action(plan, tracks)``.
       ``ep.step(control)``; stop when done.

    A takeover gives the human authority until ``t + HOLD_S`` at least, clears the plan and cancels any waiting
    replan. Count a takeover as "after hand-back" if it starts within ``AFTER_HANDBACK_S`` of the last hand-back;
    forced takeovers never count there (they are not a rejection of the plan).
    Use no randomness: everything random lives inside ``ep``.

    Returns:
        dict with at least ``takeovers``, ``trig_uncertainty``, ``trig_guard``, ``trig_forced``, ``reasons``
        (reason -> count over guard takeovers), ``proposals``, ``handbacks``, ``rejects_after_handback``,
        ``fallbacks``, ``steps``, ``takeover_frac`` (share of steps the human drove), ``controls`` (list, one
        ``(steer, accel)`` per step, the control actually sent), ``authority`` (list, one of
        ``"policy" | "human" | "fallback"`` per step), ``triggers`` (list of ``(step, trigger)``) and ``log``
        (one dict per arrived proposal: ``t``, ``u``, ``fault`` (= ``prop.get("_fault")``) and ``kind``
        (= ``prop.get("_kind", "ok")``), both copied for scoring only, never read by a decision; ``adopted``). ``experiments.judge`` adds the outcome from the simulator.
    """
    # BEGIN TODO 6
    driver, plan = "policy", None
    plan_before = None
    hold_until, last_handback = -math.inf, -math.inf
    waiting = False
    forced = False
    handbacks, rejects_after_handback, fallbacks = 0, 0, 0
    reasons, trigger_counts = Counter(), Counter()
    controls, authority, triggers, log = [], [], [], []
    blend_steps = max(0, round(blend_s / DT))
    blend_from, blend_start = None, 0

    def take_over(trigger, saved_plan, duration=HOLD_S):
        nonlocal driver, plan, plan_before, hold_until, waiting, rejects_after_handback
        driver, plan, plan_before = "human", None, saved_plan
        hold_until = now + duration
        waiting = False
        trigger_counts[trigger] += 1
        triggers.append((len(authority), trigger))
        if trigger != "forced" and now - last_handback <= AFTER_HANDBACK_S + 1e-9:
            rejects_after_handback += 1

    def reject_plan(rejections, proposal, saved_plan):
        nonlocal driver, plan, fallbacks
        if fallback:
            driver, plan = "fallback", fallback_plan(ep, proposal)
            fallbacks += 1
        else:
            reasons.update(rejections)
            take_over("guard", saved_plan)

    def check_plan(proposal):
        return check(ep.case(proposal, tracks)) if check is not None else []

    while True:
        now = ep.t
        tracks = ep.tracks()
        lane = plan.get("target_lane") if plan is not None else None
        if type(lane) is not int or not 0 <= lane < ep.n_lanes:
            lane = ep.lane_now()
        proposal = ep.vlm.tick(ep.obs, lane)

        if force is not None and not forced and driver == "policy" and now >= force[0] - 1e-9:
            take_over("forced", plan, force[1])
            forced = True

        if proposal is not None:
            samples = proposal.get("samples")
            valid_votes = isinstance(samples, list) and all(isinstance(s, str) for s in samples)
            uncertainty = vote_uncertainty(samples) if valid_votes else 1.0
            record = {"t": now, "u": uncertainty, "fault": proposal.get("_fault"),
                      "kind": proposal.get("_kind", "ok"), "adopted": False}
            log.append(record)
            if driver == "human":
                if waiting and now >= hold_until - 1e-9 and uncertainty <= tau and not check_plan(proposal):
                    driver, plan, waiting = "policy", proposal, False
                    record["adopted"] = True
                    handbacks += 1
                    last_handback = now
            elif uncertainty > tau:
                take_over("uncertainty", plan if driver == "policy" else None)
            else:
                rejections = check_plan(proposal)
                if rejections:
                    reject_plan(rejections, proposal, plan if driver == "policy" else None)
                else:
                    driver, plan = "policy", proposal
                    record["adopted"] = True

        if driver == "policy" and plan is not None:
            rejections = check_plan(plan)
            if rejections:
                reject_plan(rejections, plan, None)

        if driver == "human" and not waiting and now >= hold_until - 1e-9:
            plan, waiting = hand_back(ep.vlm, handback, plan_before)
            if not waiting:
                driver = "policy"
                handbacks += 1
                last_handback = now

        control = ep.human_action(tracks) if driver == "human" else ep.policy_action(plan, tracks)
        if blend_steps and authority and driver != authority[-1]:
            blend_from, blend_start = controls[-1], len(authority)
        if blend_from is not None:
            k = len(authority) - blend_start + 1
            control = blend_switch(blend_from, control, k, blend_steps)
            if k == blend_steps:
                blend_from = None
        controls.append(control)
        authority.append(driver)
        _, done = ep.step(control)
        if done:
            break

    steps = len(authority)
    return {
        "takeovers": len(triggers),
        "trig_uncertainty": trigger_counts["uncertainty"],
        "trig_guard": trigger_counts["guard"],
        "trig_forced": trigger_counts["forced"],
        "reasons": dict(reasons),
        "proposals": len(log),
        "handbacks": handbacks,
        "rejects_after_handback": rejects_after_handback,
        "fallbacks": fallbacks,
        "steps": steps,
        "takeover_frac": authority.count("human") / steps,
        "controls": controls,
        "authority": authority,
        "triggers": triggers,
        "log": log,
    }
    # END TODO 6


# ============================================================================ TODO 8 · segments
def takeover_segments(authority) -> list:
    """Contiguous runs of ``"human"`` in ``authority`` as ``[(start, end), ...]`` with ``end`` exclusive."""
    # BEGIN TODO 8
    segments = []
    start = None
    for index, label in enumerate(authority):
        if label == "human" and start is None:
            start = index
        elif label != "human" and start is not None:
            segments.append((start, index))
            start = None
    if start is not None:
        segments.append((start, len(authority)))
    return segments
    # END TODO 8


# ============================================================================ TODO 9 · frames
def authority_frames(authority, controls, dt=DT) -> list:
    """One record per step, in the spirit of a LeRobot dataset row.

    Keys: ``frame_index`` (int), ``timestamp`` (``frame_index * dt``, rounded to 3 decimals), ``authority``
    (as given), ``is_takeover`` (authority is ``"human"``), ``segment_id`` (index into
    ``takeover_segments(authority)`` for human frames, else -1), ``action`` (``[steer, accel]`` floats).
    """
    # BEGIN TODO 9
    segment_ids = [-1] * len(authority)
    for segment_id, (start, end) in enumerate(takeover_segments(authority)):
        segment_ids[start:end] = [segment_id] * (end - start)
    return [
        {"frame_index": index, "timestamp": round(index * dt, 3), "authority": label,
         "is_takeover": label == "human", "segment_id": segment_ids[index],
         "action": [float(steer), float(accel)]}
        for index, (label, (steer, accel)) in enumerate(zip(authority, controls, strict=True))
    ]
    # END TODO 9


# ============================================================================ TODO 10 · jerk
def switch_jerk(jerk, authority, window=0.5, dt=DT) -> dict:
    """Peak jerk near authority switches vs elsewhere.

    A switch is a step ``i >= 1`` with ``authority[i] != authority[i - 1]``. A jerk sample ``j`` is "near" if some
    switch ``i`` has ``|j - i| * dt <= window``. Use only ``j < min(len(jerk), len(authority))``.

    Returns:
        ``{"switches": n, "peak_switch": max near (0.0 if none), "peak_other": max of the rest (0.0 if none)}``.
    """
    # BEGIN TODO 10
    switches = [i for i in range(1, len(authority)) if authority[i] != authority[i - 1]]
    n = min(len(jerk), len(authority))
    near = [False] * n
    radius = math.floor(window / dt + 1e-9)
    for switch in switches:
        start = max(0, switch - radius)
        end = min(n, switch + radius + 1)
        if start < end:
            near[start:end] = [True] * (end - start)
    return {
        "switches": len(switches),
        "peak_switch": max((float(jerk[i]) for i in range(n) if near[i]), default=0.0),
        "peak_other": max((float(jerk[i]) for i in range(n) if not near[i]), default=0.0),
    }
    # END TODO 10


# ============================================================================ Bonus
def fallback_plan(ep: Episode, prop) -> dict:
    """Bonus: a SLOW plan in the lane the car is in now, made at the current time (passes ``check_proposal``)."""
    # BEGIN BONUS fallback_plan
    return {"action": "SLOW", "target_lane": ep.lane_now(), "samples": ["SLOW"],
            "t_obs": ep.t, "t_ready": ep.t}
    # END BONUS fallback_plan


def blend_switch(prev, new, k, n) -> tuple:
    """Bonus: step ``k`` of ``n`` after a switch: ``a = k / n``, return ``(1 - a) * prev + a * new`` per component."""
    # BEGIN BONUS blend_switch
    alpha = k / n
    return tuple((1 - alpha) * before + alpha * after for before, after in zip(prev, new, strict=True))
    # END BONUS blend_switch


def pre_window_labels(authority, window, dt=DT) -> list:
    """Bonus: ``True`` for the steps in ``[start - window, start)`` before every takeover segment start."""
    # BEGIN BONUS pre_window_labels
    steps = max(0, math.floor(window / dt + 1e-9))
    labels = [False] * len(authority)
    for start, _ in takeover_segments(authority):
        left = max(0, start - steps)
        labels[left:start] = [True] * (start - left)
    return labels
    # END BONUS pre_window_labels
