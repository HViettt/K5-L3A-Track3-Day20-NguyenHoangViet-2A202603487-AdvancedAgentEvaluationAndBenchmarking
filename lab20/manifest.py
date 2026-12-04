"""Block 3.4 — build, validate and freeze baseline_manifest.yaml (Gate 4)."""
from __future__ import annotations

import hashlib
import json
import math
import re
import subprocess
import platform
from datetime import datetime, timedelta, timezone
from pathlib import Path

import yaml

from .common import BENCH_DIR, CONFIG, HARNESS_DIR, ROOT, SLICES, load_yaml
from .preflight import check_lockfile, sha256_file, tree_sha256, verify_harness_pin

SHA1_RE = re.compile(r"^[0-9a-f]{40}$")
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
ICT = timezone(timedelta(hours=7))


def harness_commit_sha(path: Path = HARNESS_DIR) -> dict:
    """Commit SHA of the team harness.
    * inside a git work tree whose top level is this lab folder: ``git rev-parse HEAD`` + ``dirty`` =
      (``git status --porcelain -- <path>`` non-empty), source "git";
    * otherwise (e.g. a zip hand-out, or the lab unpacked inside some unrelated outer repository whose HEAD says
      nothing about this harness): sha1 of the tree_sha256 string of the harness folder, source "content-sha1",
      dirty False.
    Return {"sha": 40-hex, "source": ..., "dirty": bool}."""
    try:
        top = subprocess.run(["git", "rev-parse", "--show-toplevel"], cwd=path, capture_output=True, text=True,
                             check=True).stdout.strip()
        if Path(top).resolve() != ROOT.resolve():
            raise subprocess.CalledProcessError(1, "git")
        sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=path, capture_output=True, text=True,
                             check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--", "."], cwd=path, capture_output=True,
                               text=True, check=True).stdout.strip() != ""
        if SHA1_RE.match(sha):
            return {"sha": sha, "source": "git", "dirty": dirty}
    except (OSError, subprocess.CalledProcessError):
        pass
    return {"sha": hashlib.sha1(tree_sha256(path).encode()).hexdigest(), "source": "content-sha1", "dirty": False}


def compute_budget_cap(full_run_cost_usd: float, sprint_plan: dict) -> float:
    """Hard budget cap for N21-N23 = full_run_cost x (sum of sprint full_runs + regression_runs) x (1 + safety_margin),
    rounded UP to the next cent (beware float noise: round to 6 decimals before the ceiling)."""
    from decimal import Decimal, ROUND_CEILING
    runs=sum(int(v.get("full_runs",0)) for v in sprint_plan.get("sprints",{}).values())+int(sprint_plan.get("regression_runs",0))
    value=Decimal(str(round(float(full_run_cost_usd),6)))*runs*(Decimal("1")+Decimal(str(sprint_plan.get("safety_margin",0))))
    return float(value.quantize(Decimal("0.01"),rounding=ROUND_CEILING))


def build_manifest(team_name: str, baseline: dict, exclusions: list[dict], k: int, n_trials: int,
                   harness: str = "team", simulator: str = "ref", model: str = "team",
                   frozen_at: str | None = None) -> dict:
    """Assemble the manifest following the template in the lab guide (same keys, same order).

    * benchmark.repo_commit_sha  <- PIN.json commit_sha (only if the tree hash still matches PIN.json, else raise)
    * benchmark.task_ids_sha256  <- sha256 of the ORIGINAL slices/retail_dev_task_ids.json (must match SHA256SUMS)
    * benchmark.total_tasks      <- number of ids in that file; also add evaluated_tasks (after exclusions)
    * harness.git_commit_sha     <- harness_commit_sha() (the team's own commit) + sha_source + dirty
    * harness.release_sha / release_tree_match <- agent_harness/PIN.json and verify_harness_pin(HARNESS_DIR)
    * harness.system_prompt_sha256 <- sha256 of the prompt file of the harness used for the baseline
    * models.*                   <- SNAPSHOT ids (never aliases) + params from config/models.yaml
    * protocol.hard_budget_cap_usd_n21_n23 <- compute_budget_cap(baseline full_run_cost_usd, sprint_plan)
    * baseline_metrics           <- rounded: rates 4 d.p., USD 4 d.p., seconds 2 d.p.
    * environment                <- python version, requirements.lock sha256 and the INSTALLED versions
                                    (check_lockfile); refuse to build if the lockfile check fails
    """
    registry = load_yaml(CONFIG / "models.yaml")
    guard = load_yaml(CONFIG / "eval_config.yaml")["guardrails"]
    pin = json.loads((BENCH_DIR / "PIN.json").read_text())
    rel = baseline["reliability"]
    econ = baseline["economics"]
    if not __import__("lab20.preflight",fromlist=["verify_pin"]).verify_pin(BENCH_DIR)["ok"]:
        raise ValueError("benchmark does not match its pinned tree")
    sums=__import__("lab20.preflight",fromlist=["verify_checksums"]).verify_checksums(SLICES/"SHA256SUMS")
    task_file=SLICES/"retail_dev_task_ids.json"
    if not sums.get("retail_dev_task_ids.json",False): raise ValueError("original task slice checksum mismatch")
    lock=check_lockfile(ROOT/"requirements.lock")
    if not lock["ok"]: raise ValueError("requirements.lock does not match installed packages: "+"; ".join(lock["mismatches"]))
    hc=harness_commit_sha()
    harness_cfg=registry["harnesses"][harness]
    prompt=ROOT/harness_cfg["system_prompt"]
    release=verify_harness_pin(HARNESS_DIR)
    models=registry
    frozen_at=frozen_at or datetime.now(ICT).isoformat(timespec="seconds")
    total=json.loads(task_file.read_text(encoding="utf-8"))
    ids=total["task_ids"] if isinstance(total,dict) else total
    snap=lambda section,key: registry[section][key]["snapshot"]
    plan=load_yaml(CONFIG/"sprint_plan.yaml")
    cap=compute_budget_cap(econ["full_run_cost_usd"],plan)
    m={"team_name":team_name,"frozen_at":frozen_at,
       "benchmark":{"name":"tau2-bench-retail","repo_commit_sha":pin["commit_sha"],
                    "task_ids_sha256":sha256_file(task_file),"total_tasks":len(ids),
                    "evaluated_tasks":len(ids)-len({e["id"] for e in exclusions}),"audit_exclusions":exclusions},
       "harness":{"git_commit_sha":hc["sha"],"sha_source":hc["source"],"dirty":hc["dirty"],
                 "release_sha":json.loads((HARNESS_DIR/"PIN.json").read_text())["release_sha"],
                 "release_tree_match":release["ok"],"system_prompt_sha256":sha256_file(prompt)},
       "models":{"target_model":snap("targets",model),"user_simulator":snap("simulators",simulator),
                 "target_params":models["targets"][model]["params"],"simulator_params":models["simulators"][simulator]["params"]},
       "protocol":{"k":k,"n_trials":n_trials,"hard_budget_cap_usd_n21_n23":cap},
       "baseline_metrics":{"pass_1":round(rel["pass_1"],4),"pass_k":round(rel["pass_k"],4),
          "ci_95_pass_k":[round(x,4) for x in rel["pass_k_bootstrap_ci"]],
          "cost_per_solved_task_usd":round(econ["cost_per_solved_task_usd"],4),
          "latency_per_solved_task_sec":round(econ["latency_per_solved_task_sec"],2),
          "p95_latency_sec":round(econ["p95_latency_sec"],2),"eval_overhead_usd":round(econ["eval_overhead_usd"],4)},
       "environment":{"python":platform.python_version(),"requirements_lock_sha256":sha256_file(ROOT/"requirements.lock"),
                      "installed_versions":lock["packages"]}}
    return m


def validate_manifest(m: dict) -> list[str]:
    """Gate 4 checks. Return problems (empty == OK):
      * team_name set and not a template placeholder (contains '<' or '>');
      * frozen_at parses as ISO-8601 WITH a timezone offset;
      * benchmark.repo_commit_sha and harness.git_commit_sha are 40 lowercase hex;
        benchmark.task_ids_sha256 and harness.system_prompt_sha256 are 64 lowercase hex;
      * models.target_model / models.user_simulator present and contain neither 'latest' nor 'preview';
      * protocol: 1 <= k <= n_trials (ints) and hard_budget_cap_usd_n21_n23 > 0;
      * baseline_metrics: pass_1, pass_k in [0, 1]; ci_95_pass_k = [lo, hi] with lo <= pass_k <= hi;
        cost/latency/overhead values >= 0;
      * every audit_exclusions entry has id and reason in {Ambiguous-Instruction, Checker-Bug}.
      * harness.dirty is not True: a manifest frozen from uncommitted harness changes is not reproducible.
    """
    p=[]
    def get(path):
        x=m
        try:
            for key in path:x=x[key]
            return x
        except (KeyError,TypeError): return None
    name=get(("team_name",))
    if not isinstance(name,str) or not name.strip() or any(x in name for x in "<>"):p.append("invalid team_name")
    try:
        dt=datetime.fromisoformat(get(("frozen_at",)))
        if dt.tzinfo is None:p.append("frozen_at requires timezone")
    except (ValueError,TypeError):p.append("invalid frozen_at")
    for path,regex in [(("benchmark","repo_commit_sha"),SHA1_RE),(("harness","git_commit_sha"),SHA1_RE),
                       (("benchmark","task_ids_sha256"),SHA256_RE),(("harness","system_prompt_sha256"),SHA256_RE)]:
        if not isinstance(get(path),str) or not regex.fullmatch(get(path)):p.append(f"invalid {'.'.join(path)}")
    for key in ("target_model","user_simulator"):
        val=get(("models",key))
        if not isinstance(val,str) or not val or any(x in val.lower() for x in ("latest","preview")):p.append(f"invalid models.{key}")
    k,n=get(("protocol","k")),get(("protocol","n_trials")); cap=get(("protocol","hard_budget_cap_usd_n21_n23"))
    if not isinstance(k,int) or isinstance(k,bool) or not isinstance(n,int) or isinstance(n,bool) or not 1<=k<=n:p.append("invalid protocol k/n_trials")
    if not isinstance(cap,(int,float)) or isinstance(cap,bool) or cap<=0:p.append("invalid hard budget cap")
    for key in ("pass_1","pass_k"):
        v=get(("baseline_metrics",key))
        if not isinstance(v,(int,float)) or isinstance(v,bool) or not 0<=v<=1:p.append(f"invalid baseline_metrics.{key}")
    ci=get(("baseline_metrics","ci_95_pass_k")); pk=get(("baseline_metrics","pass_k"))
    if not isinstance(ci,list) or len(ci)!=2 or not all(isinstance(v,(int,float)) for v in ci) or ci[0]>pk or pk>ci[1]:p.append("invalid ci_95_pass_k")
    for key in ("cost_per_solved_task_usd","latency_per_solved_task_sec","p95_latency_sec","eval_overhead_usd"):
        v=get(("baseline_metrics",key))
        if not isinstance(v,(int,float)) or isinstance(v,bool) or v<0:p.append(f"invalid baseline_metrics.{key}")
    exclusions=get(("benchmark","audit_exclusions"))
    if not isinstance(exclusions,list) or any(not isinstance(e,dict) or not e.get("id") or e.get("reason") not in {"Ambiguous-Instruction","Checker-Bug"} for e in exclusions):p.append("invalid audit_exclusions")
    if get(("harness","dirty")) is True:p.append("harness is dirty")
    return p


def write_manifest(m: dict, path: Path) -> None:
    problems = validate_manifest(m)
    if problems:
        raise ValueError("manifest invalid:\n - " + "\n - ".join(problems))
    path.write_text("# Frozen baseline contract — Milestone C-M1. Do NOT edit by hand after the freeze.\n"
                    + yaml.safe_dump(m, sort_keys=False, allow_unicode=True), encoding="utf-8")
