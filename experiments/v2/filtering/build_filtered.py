"""Filtered demonstration buffer: drop every episode that is unsuccessful (info_goals_reached != 1) or has any cube
centre off the table top at any step (definitions: filtering/audit_demos.py). Everything else byte-identical."""
import hashlib, json, os, pickle
import numpy as np
ROOT = "/home/jren313/EC-Diffuser-1"; SRC = ROOT + "/ecdiffuser-data/push_cubes/3C_randcolor/panda_push_replay_buffer_dlp.pkl"
DST = ROOT + "/ecdiffuser-data/push_cubes/3C_randcolor_filtered/filt_unsucc_offtable.pkl"
r = pickle.load(open(SRC, "rb")); cu = r["state_observations"][:, :, 1:, :2]
off = ((np.abs(cu[..., 0]) > 0.25) | (np.abs(cu[..., 1]) > 0.30)).any((1, 2)); keep = (r["info_goals_reached"] == 1) & ~off
out = {k: np.asarray(v)[keep] for k, v in r.items()}
pickle.dump(out, open(DST, "wb"), protocol=4)
man = dict(src=SRC, dst=DST, n_src=int(len(keep)), n_keep=int(keep.sum()), dropped=np.where(~keep)[0].tolist(),
           dropped_unsuccessful=int((r["info_goals_reached"] != 1).sum()), dropped_offtable=int(off.sum()),
           windows_src=int(len(keep) * 99), windows_keep=int(keep.sum() * 99), sha256=hashlib.sha256(open(DST, "rb").read()).hexdigest())
json.dump(man, open(ROOT + "/experiments/v2/results/filt_manifest.json", "w"), indent=1); print({k: v for k, v in man.items() if k != "dropped"})
