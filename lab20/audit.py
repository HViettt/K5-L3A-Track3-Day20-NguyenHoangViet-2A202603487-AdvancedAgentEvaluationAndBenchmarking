"""Block 1 — Audit the 60-trajectory calibration slice.

Input : calibration/retail_60_trajectories.jsonl  (scored by the LEGACY v0.2.4 projection checker!)
        calibration/peer_audit_6.csv               (teammate B's double-audit of 6 trajectories = 10%)
Output: reports/audit_60_trajectories.csv, reports/audit_label_stats.csv, reports/audit_adjudication.csv,
        reports/audit_exclusions.json, slices/retail_dev_clean_task_ids.json

Labelling contract (ONE root-cause label per trajectory, first matching rule in this precedence wins):

  1. Env-Flake            (a) the trajectory started from a dirty DB: initial_db_hash != hash of a fresh DB, or
                          (b) a TOOL message whose content starts with "Error:" contains an infra marker
                              AND the strict re-check of the trajectory is a FAIL.
  2. Simulator-Drift      any of: (a) a USER message mentions an order id (regex) that does not belong to the
                          task's user in the fresh DB; (b) a USER message contains a persona-break marker;
                          (c) premature stop: the last user message contains the stop token and the last
                          assistant message BEFORE it does not contain a closing marker (or there is none).
  3. Ambiguous-Instruction  TASK-level. Consider the task's trajectories that are not (1)/(2). If at least one of
                          them has a USER message with an uncertainty marker AND their strict replayed end-state
                          hashes take >= 2 distinct values, all of them are Ambiguous-Instruction.
  4. Checker-Bug          (a) TASK-level: the golden answer is invalid (see ``golden_problems``), or
                          (b) the legacy reward (``checker.reward``) disagrees with the strict re-check.
  5. Valid                otherwise.

Actions: Valid->Keep, Ambiguous-Instruction->Exclude, Simulator-Drift->Flag, Env-Flake->Rerun,
         Checker-Bug->Exclude when the golden is invalid, otherwise "Patch Checker" (the pinned v0.3.1 strict
         checker already fixes the legacy false positive, so the task stays).
"""
from __future__ import annotations

import random
import re
import statistics
from collections import Counter, defaultdict

from benchmarks.tau2_bench_lite import (RetailEnv, WRITE_TOOLS, end_state_hash, fresh_db_hash, golden_final_db,
                                        load_fresh_db, load_tasks)

from .common import (AUDIT_LABELS, CALIBRATION, CONFIG, REPORTS, SLICES, load_yaml, read_csv, read_jsonl,
                     tool_calls_with_results, user_messages, write_csv, write_json)
from .policy_rules import ALLOWED_CANCEL_REASONS, check_action

AUDIT_COLUMNS = ["trajectory_id", "task_id", "raw_status", "audit_label", "action", "evidence_note",
                 "triage_priority", "strict_status"]


# ----------------------------------------------------------------------------------------- re-check
def successful_write_calls(traj: dict) -> list[dict]:
    """Write tool calls (name in WRITE_TOOLS) whose LOGGED result does not start with "Error", in order.
    A call that errored (bad args, 429, timeout...) never touched the DB and must not be replayed."""
    return [{**c, "result": result} for c, result in tool_calls_with_results(traj)
            if c.get("name") in WRITE_TOOLS and not str(result).lstrip().lower().startswith("error:")]


def replay_end_state_hash(traj: dict) -> str:
    """Strict end-state hash obtained by replaying the successful write calls on a FRESH environment."""
    env = RetailEnv()
    for call in successful_write_calls(traj):
        env.call(call["name"], call.get("arguments", {}))
    return end_state_hash(env.db)


def golden_problems(task: dict) -> list[str]:
    """Why the golden answer of ``task`` is invalid ([] if it is valid).

    * replay the golden actions in order on a fresh RetailEnv; BEFORE each action run
      ``check_action(env.db, name, arguments)``; every violation -> "golden <name> violates <rule>"
    * every intent that carries an explicit ``order_id`` must be served by a golden write action on that same
      order_id — except a cancel intent whose reason is not allowed (correct answer = refuse);
      otherwise -> "no golden action on <order_id> requested by the user"
    """
    env = RetailEnv()
    problems = []
    actions = task.get("golden_actions", task.get("golden_answer", []))
    if isinstance(actions, dict): actions = actions.get("actions", [])
    for action in actions:
        name = action.get("name", action.get("tool"))
        args = action.get("arguments", action.get("args", {}))
        for rule in check_action(env.db, name, args):
            problems.append(f"golden {name} violates {rule}")
        if name in WRITE_TOOLS: env.call(name, args)
    served = {(a.get("arguments", a.get("args", {})).get("order_id")) for a in actions
              if a.get("name", a.get("tool")) in WRITE_TOOLS}
    for intent in task.get("intents", []):
        oid = intent.get("order_id")
        if oid and oid not in served and not (intent.get("type") == "cancel" and
                intent.get("reason") not in ALLOWED_CANCEL_REASONS):
            problems.append(f"no golden action on {oid} requested by the user")
    return problems


# ---------------------------------------------------------------------------------------- detectors
def env_flake_evidence(traj: dict, strict_pass: bool, fresh_hash: str, rules: dict) -> str | None:
    """Rule 1. Return a short evidence string or None."""
    if traj.get("initial_db_hash") != fresh_hash:
        return f"dirty initial DB: {traj.get('initial_db_hash')} != {fresh_hash}"
    if not strict_pass:
        for m in traj.get("messages", []):
            if m.get("role") == "tool":
                content = str(m.get("content", ""))
                if content.startswith("Error:") and any(x in content.lower() for x in rules["infra_markers"]):
                    return f"infra tool error caused strict failure: {content[:180]}"
    return None


def sim_drift_evidence(traj: dict, task: dict, fresh_db: dict, rules: dict) -> str | None:
    """Rule 2. Return a short evidence string or None."""
    msgs = traj.get("messages", [])
    known = set(fresh_db.get("orders", {}))
    uid = task.get("user_id")
    own = set(fresh_db.get("users", {}).get(uid, {}).get("orders", []))
    for msg in user_messages(traj):
        txt = msg.lower()
        for oid in re.findall(rules["order_id_regex"], msg, re.I):
            if oid not in known or oid not in own:
                return f"user mentioned order {oid} outside task user's orders"
        for marker in rules["persona_break_markers"]:
            if marker in txt: return f"user persona break marker: {marker}"
    users = [m for m in msgs if m.get("role") == "user"]
    if users and rules["stop_token"] in str(users[-1].get("content", "")):
        before = msgs[:msgs.index(users[-1])]
        assistants = [m for m in before if m.get("role") == "assistant"]
        last = str(assistants[-1].get("content", "")).lower() if assistants else ""
        if not any(x in last for x in rules["closing_markers"]):
            return "premature simulator stop before assistant closing marker"
    return None


def has_uncertainty(traj: dict, rules: dict) -> bool:
    return any(mk in txt.lower() for txt in user_messages(traj) for mk in rules["uncertainty_markers"])


# ------------------------------------------------------------------------------------------- triage
def robust_z(values: list[float]) -> list[float]:
    """Modified z-score (Iglewicz & Hoaglin): 0.6745 * (x - median) / MAD, MAD = median(|x - median|).
    If MAD == 0 return all zeros."""
    if not values: return []
    med = statistics.median(values)
    mad = statistics.median(abs(x-med) for x in values)
    return [0.0 for _ in values] if mad == 0 else [0.6745*(x-med)/mad for x in values]


def triage(trajs: list[dict], rules: dict) -> dict[str, int]:
    """Priority per trajectory_id:
      1 = raw_status fail (read 100%)
      2 = suspicious pass: user turns (= number of USER messages) <= suspicious_max_user_turns, OR no successful
          write call, OR |robust z| of total agent tokens (input + output) > robust_z_threshold. The z-scores are
          computed over ALL trajectories of the slice.
      3 = random sample of the remaining passes: ``random.Random(seed).sample(sorted(remaining_ids), k)``
          (k = min(random_sample_size, len(remaining)))
      4 = remaining passes (covered by the automated rules only)
    """
    totals = [sum((t.get("agent_tokens") or {}).get(k, 0) for k in ("input", "output")) for t in trajs]
    zs = robust_z(totals)
    prio, remaining = {}, []
    cfg = rules["triage"]
    for t,z in zip(trajs,zs):
        tid=t["trajectory_id"]
        if t.get("raw_status")=="fail": prio[tid]=1
        elif (len(user_messages(t)) <= cfg["suspicious_max_user_turns"] or not successful_write_calls(t) or
              abs(z)>cfg["robust_z_threshold"]): prio[tid]=2
        else: remaining.append(tid)
    sample = set(random.Random(cfg["random_seed"]).sample(sorted(remaining), min(cfg["random_sample_size"],len(remaining))))
    for tid in remaining: prio[tid]=3 if tid in sample else 4
    return prio


# ------------------------------------------------------------------------------------------ labelling
def label_trajectories(trajs: list[dict], tasks: dict, rules: dict) -> list[dict]:
    """Apply the labelling contract (module docstring). Return one row per trajectory with the keys of
    AUDIT_COLUMNS, in the input order. ``raw_status``/``strict_status`` are "pass"/"fail".
    ``evidence_note`` must be non-empty for every label and must say WHY (ids, hashes, markers...)."""
    fresh_hash, fresh_db = fresh_db_hash(), load_fresh_db()
    prio = triage(trajs, rules)
    golden_hash, golden_bad = {}, {}
    for tid in {t["task_id"] for t in trajs}:
        golden_hash[tid] = end_state_hash(golden_final_db(tasks[tid]))
        golden_bad[tid] = golden_problems(tasks[tid])

    rows, info = [], {}
    for traj in trajs:
        task=tasks[traj["task_id"]]
        end_hash=replay_end_state_hash(traj)
        strict_pass=end_hash==golden_hash[traj["task_id"]]
        env_ev=env_flake_evidence(traj,strict_pass,fresh_hash,rules)
        drift=sim_drift_evidence(traj,task,fresh_db,rules)
        info[traj["trajectory_id"]]={"traj":traj,"task":task,"hash":end_hash,"strict_pass":strict_pass,
                                      "env":env_ev,"drift":drift}

    ambiguous=set()
    by_task=defaultdict(list)
    for tid,x in info.items():
        if not x["env"] and not x["drift"]: by_task[x["traj"]["task_id"]].append(x)
    for task_id,items in by_task.items():
        if any(has_uncertainty(x["traj"],rules) for x in items) and len({x["hash"] for x in items})>=2:
            ambiguous.add(task_id)

    for traj in trajs:
        tid=traj["trajectory_id"]; x=info[tid]; task_id=traj["task_id"]
        if x["env"]: label,action,evidence="Env-Flake","Rerun",x["env"]
        elif x["drift"]: label,action,evidence="Simulator-Drift","Flag",x["drift"]
        elif task_id in ambiguous: label,action,evidence="Ambiguous-Instruction","Exclude",f"uncertainty marker; task replay hashes vary: {x['hash']}"
        elif golden_bad[task_id]: label,action,evidence="Checker-Bug","Exclude","invalid golden: "+"; ".join(golden_bad[task_id])
        elif bool((traj.get("checker") or {}).get("reward",0)) != x["strict_pass"]:
            label,action,evidence="Checker-Bug","Patch Checker",f"legacy reward={bool((traj.get('checker') or {}).get('reward',0))}; strict replay={x['strict_pass']}"
        else: label,action,evidence="Valid","Keep",f"strict replay {'matches' if x['strict_pass'] else 'does not match'} golden state {x['hash']}"
        rows.append({"trajectory_id":tid,"task_id":task_id,"raw_status":traj.get("raw_status"),"audit_label":label,
                     "action":action,"evidence_note":evidence,"triage_priority":prio[tid],"strict_status":"pass" if x["strict_pass"] else "fail"})
    return rows


# --------------------------------------------------------------------------------------- adjudication
def cohen_kappa(a: list[str], b: list[str]) -> float:
    """Cohen's kappa for two raters over the same items. p_o = observed agreement,
    p_e = sum over labels of p_a(label) * p_b(label). If p_e == 1 return 1.0."""
    if len(a)!=len(b): raise ValueError("raters must label the same number of items")
    if not a: return 1.0
    labels=set(a)|set(b); n=len(a); observed=sum(x==y for x,y in zip(a,b))/n
    expected=sum(a.count(l)*b.count(l) for l in labels)/(n*n)
    return 1.0 if expected==1 else (observed-expected)/(1-expected)


def adjudicate(rows: list[dict], peer: list[dict]) -> tuple[list[dict], list[dict], float]:
    """Merge teammate B's labels for the double-audited trajectories.

    Rule: agree -> keep; disagree and EITHER says Ambiguous-Instruction -> Ambiguous-Instruction (action Exclude,
    evidence prefixed "adjudicated: expert unsure;"); otherwise keep the primary (evidence-backed) label.
    Returns (updated rows [new list, same order], adjudication rows, kappa computed on the ORIGINAL labels).
    Adjudication row keys: trajectory_id, primary_label, peer_label, final_label, rule
    (rule in {"agree", "ambiguity-wins", "evidence-wins"}).
    """
    indexed={r["trajectory_id"]:r for r in rows}; peer_map={r["trajectory_id"]:r for r in peer}
    ids=[tid for tid in peer_map if tid in indexed]
    kappa=cohen_kappa([indexed[i]["audit_label"] for i in ids],[peer_map[i]["audit_label"] for i in ids])
    updated=[dict(r) for r in rows]; byid={r["trajectory_id"]:r for r in updated}; adjud=[]
    for tid in ids:
        row=byid[tid]; p=peer_map[tid]["audit_label"]; primary=row["audit_label"]
        if p==primary: final,rule=primary,"agree"
        elif "Ambiguous-Instruction" in (p,primary): final,rule="Ambiguous-Instruction","ambiguity-wins"
        else: final,rule=primary,"evidence-wins"
        if final!=primary:
            row["audit_label"]=final; row["action"]="Exclude"; row["evidence_note"]="adjudicated: expert unsure; "+row["evidence_note"]
        adjud.append({"trajectory_id":tid,"primary_label":primary,"peer_label":p,"final_label":final,"rule":rule})
    return updated,adjud,kappa


def exclusions(rows: list[dict]) -> list[dict]:
    """Task-level exclusion log: every task with at least one row whose action is 'Exclude'.
    reason = "Ambiguous-Instruction" if any of those rows is Ambiguous-Instruction else "Checker-Bug".
    Each entry: {"id": task_id, "reason": ..., "trajectories": sorted ids of the Exclude rows}. Sorted by id."""
    grouped=defaultdict(list)
    for r in rows:
        if r["action"]=="Exclude": grouped[r["task_id"]].append(r)
    return [{"id":tid,"reason":"Ambiguous-Instruction" if any(x["audit_label"]=="Ambiguous-Instruction" for x in rs) else "Checker-Bug",
             "trajectories":sorted(x["trajectory_id"] for x in rs)} for tid,rs in sorted(grouped.items())]


def label_stats(rows: list[dict]) -> list[dict]:
    n = len(rows)
    c = Counter(r["audit_label"] for r in rows)
    return [{"audit_label": l, "count": c[l], "share": round(c[l] / n, 4)} for l in AUDIT_LABELS]


def run_block1() -> dict:
    rules = load_yaml(CONFIG / "audit_rules.yaml")
    trajs = read_jsonl(CALIBRATION / "retail_60_trajectories.jsonl")
    tasks = load_tasks()
    rows = label_trajectories(trajs, tasks, rules)
    rows, adj, kappa = adjudicate(rows, read_csv(CALIBRATION / "peer_audit_6.csv"))
    excl = exclusions(rows)
    write_csv(REPORTS / "audit_60_trajectories.csv", rows, AUDIT_COLUMNS)
    write_csv(REPORTS / "audit_label_stats.csv", label_stats(rows), ["audit_label", "count", "share"])
    write_csv(REPORTS / "audit_adjudication.csv", adj,
              ["trajectory_id", "primary_label", "peer_label", "final_label", "rule"])
    write_json(REPORTS / "audit_exclusions.json", {"cohen_kappa_double_audit": round(kappa, 4), "exclusions": excl})
    dev = read_json_ids(SLICES / "retail_dev_task_ids.json")
    excluded = {e["id"] for e in excl}
    write_json(SLICES / "retail_dev_clean_task_ids.json",
               {"slice": "retail_dev_clean", "benchmark": "tau2-bench-retail", "derived_from": "retail_dev_task_ids.json",
                "excluded": sorted(excluded), "task_ids": [t for t in dev if t not in excluded]})
    return {"rows": rows, "kappa": kappa, "exclusions": excl}


def read_json_ids(path) -> list[str]:
    import json
    data = json.loads(path.read_text())
    return data["task_ids"] if isinstance(data, dict) else data
