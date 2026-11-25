"""SHORTENED corrective intervention (new hypothesis, built on teacher v1 = teacher_v1.py):
disengage from wrong-side contact -> reach a correct push position behind the unsolved cube -> execute up to
N_PUSH push steps -> hand back to EC-Diffuser.
Segment ends (status):
  'pushed'     N_PUSH steps in phase PUSH executed (counted from the first PUSH step)
  'solved'     teacher DONE (target cube within 1.5 cm of goal) before N_PUSH pushes
  'no_reach'   REACH_MAX steps elapsed without reaching PUSH contact
  'infeasible' teacher INFEASIBLE (no reachable, edge-safe push) -- counted as a failure in the primary denominator
  'timeout'    REACH_MAX + N_PUSH steps total
Ground-truth state only (label generation); never part of the deployed policy."""
import numpy as np
from teacher_v1 import Teacher as TeacherV1, PHASES  # noqa: F401

REACH_MAX, N_PUSH = 12, 3


class ShortTeacher:
    def __init__(self, j):
        self.t = TeacherV1(j); self.j = j; self.steps = 0; self.n_push = 0; self.t_reach = None; self.status = None

    def act(self, ee, cubes, goals):
        """-> (action or None if the segment is over, phase)"""
        if self.status is not None:
            return None, self.status
        a, ph = self.t.act(ee, cubes, goals)
        if ph == "DONE":
            self.status = "solved"; return None, ph
        if ph == "INFEASIBLE":
            self.status = "infeasible"; return None, ph
        if ph == "PUSH":
            if self.t_reach is None:
                self.t_reach = self.steps
            self.n_push += 1
        elif self.t_reach is None and self.steps >= REACH_MAX:
            self.status = "no_reach"; return None, ph
        if self.steps >= REACH_MAX + N_PUSH:
            self.status = "timeout"; return None, ph
        self.steps += 1
        if self.n_push >= N_PUSH:
            self.status = "pushed"           # this (3rd) push step is still executed; segment ends after it
        return a, ph
