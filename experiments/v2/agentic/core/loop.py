"""Generation loop: prompt (task spec + previous validation report) -> generator writes controller.py -> sandboxed
validation -> report; at most MAX_ROUNDS revisions. The generator is any code-writing agent; each round's prompt,
code, report and any human edit are stored under runs/<run>/round_<k>/ (human edits must be logged in human_edits.txt).
Usage: loop.py prompt TASK RUN K        -> writes round_K/prompt.md (round 0: spec only; k>0: spec + report k-1)
       loop.py validate TASK RUN K      -> sandbox-validates round_K/controller.py -> round_K/report.json"""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import sandbox  # noqa: E402
MAX_ROUNDS = 4   # rounds 0..3 (3 revisions)


def rdir(run, k):
    d = os.path.join(ROOT, "runs", run, "round_%d" % k); os.makedirs(d, exist_ok=True); return d


def prompt(task, run, k):
    assert k < MAX_ROUNDS, "revision budget exhausted"
    spec = open(os.path.join(ROOT, "tasks", task, "spec.md")).read()
    txt = spec
    if k > 0:
        rep = json.load(open(os.path.join(rdir(run, k - 1), "report.json")))
        prev = open(os.path.join(rdir(run, k - 1), "controller.py")).read()
        txt += "\n\n# Previous attempt (round %d)\n```python\n%s\n```\n# Its automated validation report\n```json\n%s\n```\n" % (k - 1, prev, json.dumps(rep, indent=1)[:12000])
        txt += "Revise the controller to pass all gates. Explain the change in a comment at the top.\n"
    open(os.path.join(rdir(run, k), "prompt.md"), "w").write(txt); return txt


def validate(task, run, k):
    d = rdir(run, k); r = sandbox.run(os.path.join(d, "controller.py"), "validator", os.path.join(ROOT, "tasks", task))
    json.dump(r, open(os.path.join(d, "report.json"), "w"), indent=1)
    g = r.get("result", {}).get("gates", {}); print(json.dumps(dict(stage=r["stage"], gates=g, **{k_: r["result"][k_] for k_ in ("reach12", "escape", "blocked_or_infeasible", "toward_in_contact", "other_hit", "harm", "status_counts")} if r["ok"] else dict(err=r.get("violations") or r.get("stderr", "")[-800:]))))
    return r


if __name__ == "__main__":
    cmd, task, run, k = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
    print(prompt(task, run, k) if cmd == "prompt" else "", end="") if cmd == "prompt" else validate(task, run, k)
