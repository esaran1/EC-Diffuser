# reference adapter: the hand-written teacher v3 behind the generated-controller contract (NOT sandboxed: imports repo code)
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../../corrective"))
from teacher_v3 import ShortTeacherV3


class Controller(ShortTeacherV3):
    def act(self, ee, cubes, goals):
        a, ph = ShortTeacherV3.act(self, ee, cubes, goals)
        return (a, ph) if a is not None else (None, self.status)
