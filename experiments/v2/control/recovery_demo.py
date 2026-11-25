"""Apply recovery.stats to the 3C expert demonstrations -> results/recovery_demo.json"""
import json, os, pickle, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from recovery import stats  # noqa: E402
d = pickle.load(open("ecdiffuser-data/push_cubes/3C_randcolor/panda_push_replay_buffer_dlp.pkl", "rb"))
so, sg = d["state_observations"][..., :2].astype(np.float64), d["state_goals"][..., :2].astype(np.float64)
assert np.allclose(sg, sg[:, :1]), "goal constant within an episode"
out, _ = stats([x[:, 1:] for x in so], [g[0, 1:] for g in sg], [x[:, 0] for x in so], "expert_demos_3C")
json.dump(out, open(os.path.join(os.path.dirname(HERE), "results/recovery_demo.json"), "w"), indent=1)
print(json.dumps({k: v for k, v in out.items() if k not in ("n_given_dist_t",)}, indent=1))
print("n per (dist,t):", out["n_given_dist_t"])
