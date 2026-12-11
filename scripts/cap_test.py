"""Row-cap memory test (10 Dec 2026): the longest training row that fits the 48 GB budget.

Measure only. Each run is a few training steps with the loop's trainer settings on the longest real rows under its cap;
no adapter is kept and nothing about the loop changes. Runs, in order (from R3 on, the test stops at the first fail):
  R1 12288  the pinned-buffer fix only (always on in train_longrun.py since 10 Dec 2026)
  R2 12288  + tiled_mlp
  R3 12288  + tiled_mlp + offload_dir (offloaded checkpoints in memory-mapped files on the SSD)
  R4-R7     16384, 20480, 24576, 32768 as R3

Rows: Open-SWE V4-Flash Go steps (resolved runs in the first --swe-conversations conversations of the files) and
Tachibana4 V4-Pro rows without Python answers, built once up to 32,768 tokens; then the --rows longest rows between
0.9 x cap and cap (scripts/longest_rows.py) into data/processed/memtest/captest-CAP.jsonl.

A run passes when every step finishes with a finite loss and, from the warm-up row to the last step, Windows' free
memory never drops under 6 GiB and training's GPU memory (dedicated + shared, as Windows counts it) stays at most
44 GiB. Torch's peak reserved memory over 29 GiB is reported but, when it is the only miss, doesn't stop the ladder.
Trainer guard: free floor 4 GiB, GPU stop at 44 GiB whatever the free memory.

It runs only while the PC is idle: no loop, trainer or llama-server process, at least 20 GiB free memory and 40 GiB free
on the disk before each run. If the loop starts, commit goes over 80 GB, or a STOP file appears in the report folder
while a run goes, that run gets a STOP file and the test ends. Report: results/research/captest_DATE/report.txt, .json.

--no-disk CAP (or auto = the longest cap with the SSD copies that passed in this test) then runs that cap once more
without them (run N), to see whether the SSD copies are needed. --tag X puts a second test on one day in
captest_DATE-X. The portal's own --run-dir and --resume are taken and ignored, so the portal can start this like a
training run (it closes ComfyUI and unloads Ollama first, and brings them back after, as for training).
"""
import argparse
import json
import math
import operator
import os
import shutil
import subprocess
import sys
import time
import urllib.request

import psutil
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from anneal import mem_guard  # noqa: E402

PY = sys.executable
DAY = time.strftime("%Y-%m-%d")
OUT = os.path.join(ROOT, "results", "research", f"captest_{DAY}")
RUNS = os.path.join(ROOT, "results", f"captest-{DAY}")
DATA = os.path.join(ROOT, "data", "processed", "memtest")
OFFLOAD = os.path.join(ROOT, "scratch", "offload")
BASE_CFG = os.path.join(ROOT, "experiments", "dryrun-27b-16k.yaml")
PLAN = [("R1", 12288, False, False), ("R2", 12288, True, False), ("R3", 12288, True, True), ("R4", 16384, True, True),
        ("R5", 20480, True, True), ("R6", 24576, True, True), ("R7", 32768, True, True)]  # name, cap, tiled, disk
LIMIT_TORCH, LIMIT_FREE, LIMIT_GPU, IDLE_FREE, IDLE_DISK, COMMIT_STOP = 29.0, 6.0, 44.0, 20.0, 40.0, 80.0
PORTAL = "http://127.0.0.1:8080/api/metrics"
OPENSWE = ["--dataset", "nvidia/Open-SWE-Traces", "--revision", "1db674173119d71df45c22007af99e214600711a",
           "--files", "data/openhands/deepseek_v4_flash_0731/", "--where", "resolved=1", "--where", "language=go",
           "--turns", "each", "--require-think"]
TACHI = ["--dataset", "sequelbox/Tachibana4-DeepSeek-V4-Pro", "--prompt-field", "prompt", "--response-field",
         "completion", "--require-think", "--drop-answer-lang", "python"]
BELOW_NORMAL = 0x4000 if sys.platform == "win32" else 0


def say(msg):
    line = time.strftime("%H:%M:%S ") + msg
    print(line, flush=True)
    with open(os.path.join(OUT, "progress.log"), "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def procs():
    out = []
    for p in psutil.process_iter(["pid", "name", "cmdline", "memory_info"]):
        try:
            mi = p.info["memory_info"]
            out.append({"pid": p.info["pid"], "name": p.info["name"] or "", "cmd": p.info["cmdline"] or [],
                        "private_gib": round(getattr(mi, "private", mi.rss) / 2 ** 30, 2) if mi else 0})
        except Exception:
            continue
    return out


def busy(ps, skip=()):
    hits = []
    for p in ps:
        if p["pid"] in skip or p["pid"] == os.getpid():
            continue
        names = {os.path.basename(a).lower() for a in p["cmd"]}
        if names.intersection({"loop.py", "train_longrun.py"}) or p["name"].lower().startswith("llama-server"):
            hits.append(f"{p['name']} {p['pid']}")
    return hits


def big(ps):
    rows = sorted((p for p in ps if operator.gt(p["private_gib"], 1.0)), key=lambda p: -p["private_gib"])
    out = []
    for p in rows[:10]:
        script = next((os.path.basename(a) for a in p["cmd"][1:] if a.lower().endswith(".py")), "")
        out.append(f"{p['name']} {p['pid']}" + (f" ({script})" if script else "") + f" {p['private_gib']} GiB")
    return out


def portal_ok():
    try:
        with urllib.request.urlopen(PORTAL, timeout=5) as r:
            return bool((json.loads(r.read()).get("latest") or {}).get("gpu_ok"))
    except Exception:
        return False


def run_child(cmd, log):
    say("running " + " ".join(os.path.basename(c) if c.endswith(".py") else c for c in cmd[1:6]) + " ...")
    with open(log, "a", encoding="utf-8") as fh:
        return subprocess.call(cmd, stdout=fh, stderr=subprocess.STDOUT, cwd=ROOT, creationflags=BELOW_NORMAL)


def build(snap, conversations):
    src = os.path.join(DATA, "captest-src")
    os.makedirs(src, exist_ok=True)
    jobs = [("openswe-go-32k", [PY, "-u", os.path.join(ROOT, "scripts", "public_source.py")] + OPENSWE
             + ["--row-range", f"0:{conversations}"]),
            ("tachibana4-nopy-32k", [PY, "-u", os.path.join(ROOT, "scripts", "prepare_dataset.py")] + TACHI)]
    for name, cmd in jobs:
        d = os.path.join(src, name)
        if os.path.exists(os.path.join(d, "built.json")):
            continue
        rc = run_child(cmd + ["--tokenizer", snap, "--max-tokens", "32768", "--out", d],
                       os.path.join(OUT, "logs", f"build-{name}.log"))
        if rc:
            raise SystemExit(f"building {name} failed (exit {rc}); log in {OUT}\\logs")
        with open(os.path.join(d, "built.json"), "w", encoding="utf-8") as fh:
            json.dump({"cmd": cmd, "time": time.strftime("%Y-%m-%d %H:%M:%S")}, fh)
    cand = os.path.join(src, "candidates.jsonl")
    if not os.path.exists(cand):
        with open(cand + ".tmp", "w", encoding="utf-8") as out:
            for name, _ in jobs:
                for part in ("train.jsonl", "val.jsonl"):
                    path = os.path.join(src, name, part)
                    if os.path.exists(path):
                        with open(path, encoding="utf-8") as fh:
                            shutil.copyfileobj(fh, out)
        os.replace(cand + ".tmp", cand)
    return cand


def pick(cand, snap, cap, n):
    out = os.path.join(DATA, f"captest-{cap}.jsonl")
    r = subprocess.run([PY, os.path.join(ROOT, "scripts", "longest_rows.py"), "--in", cand, "--tokenizer", snap,
                        "--max-tokens", str(cap), "--min-tokens", str(int(cap * 0.9)), "--n", str(n), "--out", out],
                       capture_output=True, text=True, cwd=ROOT)
    lines = [x for x in r.stdout.splitlines() if x.startswith("{")]
    info = json.loads(lines[-1]) if lines else {"kept": 0, "error": (r.stderr or "")[-500:]}
    return out, info


def read_jsonl(path):
    rows = []
    if os.path.exists(path):
        with open(path, encoding="utf-8", errors="replace") as fh:
            for line in fh:
                try:
                    rows.append(json.loads(line))
                except ValueError:
                    pass
    return rows


def peak(vals, f=max):
    vals = [v for v in vals if v is not None]
    return round(f(vals), 3) if vals else None


def window(trace, pre, a, b):
    inside = [r for r in trace if operator.lt(a, r.get("t", 0)) and operator.le(r.get("t", 0), b)]
    gpu = [r["gpu_train_ded_gib"] + r["gpu_train_shr_gib"] for r in inside
           if r.get("gpu_train_ded_gib") is not None and r.get("gpu_train_shr_gib") is not None]
    gpu += [r["win_dedicated_gib"] + r["win_shared_gib"] for r in pre
            if operator.lt(a, r["t"]) and operator.le(r["t"], b) and "win_dedicated_gib" in r]
    return {"gpu_gib": peak(gpu), "min_free_gib": peak([r.get("avail_gib") for r in inside], min),
            "max_commit_gib": peak([r.get("commit_gib") for r in inside])}


def analyse(run_dir, steps, rc):
    met = read_jsonl(os.path.join(run_dir, "metrics.jsonl"))
    trace = read_jsonl(os.path.join(run_dir, "mem_trace.jsonl"))
    pre = [m for m in met if m.get("event") == "pre_loss_mem"]
    micro = [m for m in met if m.get("event") == "micro_mem"]
    begin = [m["t"] for m in met if m.get("event") in ("plan", "train_begin")]  # plan: just before the warm-up row
    step_rows = [m for m in met if "event" not in m and "seconds" in m and "step" in m]
    t0 = begin[0] if begin else (met[0]["t"] if met else 0)
    rows, last = [], t0
    first_start = step_rows[0]["t"] - step_rows[0]["seconds"] if step_rows else time.time()
    w = window(trace, pre, t0, first_start)
    rows.append(dict(step="warm-up", tokens=None, seconds=None, loss=None,
                     torch_peak_gib=peak([m.get("peak_reserved_gib") for m in micro if m.get("where") == "warm_up"]),
                     **w))
    for s in step_rows:
        a = s["t"] - s["seconds"]
        w = window(trace, pre, a, s["t"])
        rows.append(dict(step=s["step"], tokens=s.get("tokens"), seconds=s["seconds"], loss=s.get("loss"),
                         torch_peak_gib=peak([m.get("peak_reserved_gib") for m in micro
                                              if m.get("step") == s["step"] and m.get("where") != "warm_up"]),
                         **w))
        last = s["t"]
    end = last if step_rows else time.time()
    whole = window(trace, pre, t0, end + 5)
    summ = {}
    if os.path.exists(os.path.join(run_dir, "summary.json")):
        with open(os.path.join(run_dir, "summary.json"), encoding="utf-8") as fh:
            summ = json.load(fh)
    torch_peak = peak([m.get("peak_reserved_gib") for m in micro] + [summ.get("peak_reserved_gib")])
    why = []
    if rc:
        why.append(f"trainer exit code {rc}")
    why += ["trainer error: " + str(m.get("error"))[:300] for m in met if m.get("event") == "failed"]
    if operator.lt(len(step_rows), steps):
        why.append(f"only {len(step_rows)} of {steps} steps finished")
    if summ.get("any_nan_loss") or any(isinstance(r["loss"], float) and not math.isfinite(r["loss"]) for r in rows):
        why.append("NaN or infinite loss")
    if whole["min_free_gib"] is None or operator.lt(whole["min_free_gib"], LIMIT_FREE):
        why.append(f"free memory fell to {whole['min_free_gib']} GiB (limit {LIMIT_FREE})")
    if whole["gpu_gib"] is None or operator.gt(whole["gpu_gib"], LIMIT_GPU):
        why.append(f"GPU dedicated + shared {whole['gpu_gib']} GiB (limit {LIMIT_GPU})")
    if os.path.exists(os.path.join(run_dir, "STOP")):
        why.append("a STOP file ended it (memory guard or this test)")
    torch_over = torch_peak is None or operator.gt(torch_peak, LIMIT_TORCH)
    offload = [m for m in met if m.get("event") == "offload_buffers"]
    return {"pass": not why, "why": why, "torch_over_29": torch_over, "steps": rows, "torch_peak_gib": torch_peak,
            **whole, "guard_min_free_gib": summ.get("mem_guard_min_free_gib"), "windows_peak": summ.get("windows_peak"),
            "session_seconds": summ.get("session_seconds"), "offload_buffers": offload[-1] if offload else None}


def folder_bytes(path):
    total = 0
    for dirpath, _, files in os.walk(path):
        for f in files:
            try:
                total += os.path.getsize(os.path.join(dirpath, f))
            except OSError:
                pass
    return total


def run_one(name, cap, tiled, disk, rows_file, steps, trainer):
    run_dir = os.path.join(RUNS, f"{name}-{cap}")
    if os.path.exists(run_dir):
        run_dir += time.strftime("-%H%M%S")
    sets = {"run_name": f"captest-{name}", "train_file": rows_file.replace("\\", "/"), "seq_len": cap,
            "max_steps": steps, "grad_accum": 2, "batch_size": 1, "save_steps": 1000, "warmup_steps": 1,
            "mem_debug": "true", "ce_target_gb": 0.5, "mem_guard_free_gib": 4, "mem_guard_gpu_gib": 44,
            "mem_guard_gpu_free_gib": 64, "pinned_offload": "false", "tiled_mlp": "true" if tiled else "false"}
    if disk:
        sets["offload_dir"] = OFFLOAD.replace("\\", "/")
    cmd = [PY, "-u", trainer, "--config", BASE_CFG, "--run-dir", run_dir]
    for k, v in sets.items():
        cmd += ["--set", f"{k}={v}"]
    os.makedirs(run_dir, exist_ok=True)
    log = open(os.path.join(run_dir, "stdout.txt"), "a", encoding="utf-8")
    child = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=ROOT)
    say(f"{name} cap {cap} tiled {tiled} disk {disk}: trainer pid {child.pid}, folder {run_dir}")
    stop_why, t_start, t_stop, disk_max, n = None, time.time(), None, 0, 0
    low, low_others = None, []  # the lowest free reading this test saw while the run went, and who else held memory
    while child.poll() is None:
        time.sleep(10)
        n += 1
        if disk and n % 6 == 0:
            disk_max = max(disk_max, folder_bytes(OFFLOAD))
        if stop_why:
            if operator.gt(time.time() - t_stop, 3600):
                say(f"{name}: still running an hour after STOP; left running, test ends")
                break
            continue
        sysm = mem_guard.read_system()
        try:
            mine = {child.pid} | {c.pid for c in psutil.Process(child.pid).children(recursive=True)}
        except psutil.Error:
            mine = {child.pid}
        ps_now = procs()
        av = sysm.get("avail_gib")
        if av is not None and (low is None or operator.lt(av, low)):
            low, low_others = av, big([p for p in ps_now if p["pid"] not in mine])
        if os.path.exists(os.path.join(OUT, "STOP")):
            stop_why = "STOP file in the report folder"
        elif busy(ps_now, skip=mine):
            stop_why = "the loop or another trainer started"
        elif operator.gt(sysm.get("commit_gib") or 0, COMMIT_STOP):
            stop_why = f"commit {sysm.get('commit_gib')} GB over {COMMIT_STOP}"
        elif operator.gt(time.time() - t_start, 3 * 3600):
            stop_why = "over 3 hours"
        if stop_why:
            t_stop = time.time()
            say(f"{name}: writing STOP ({stop_why})")
            with open(os.path.join(run_dir, "STOP"), "w", encoding="utf-8") as fh:
                fh.write(f"cap_test: {stop_why}\n")
    log.close()
    rc = child.poll()
    res = analyse(run_dir, steps, rc)
    if stop_why:
        res["pass"] = False
        res["why"].append("stopped by this test: " + stop_why)
    if rc is not None:  # the trainer is gone: its adapter, checkpoints and any offload files it left are ours to remove
        shutil.rmtree(os.path.join(run_dir, "adapter"), ignore_errors=True)
        shutil.rmtree(os.path.join(run_dir, "checkpoints"), ignore_errors=True)
        if disk:
            shutil.rmtree(OFFLOAD, ignore_errors=True)
    res.update(name=name, cap=cap, tiled=tiled, disk=disk, run_dir=run_dir, stopped=stop_why, rc=rc,
               low_free_seen=low, others_at_low=low_others,
               offload_disk_max_gib=round(disk_max / 2 ** 30, 2) if disk else None)
    return res


def fmt(v):
    return "-" if v is None else str(v)


def report(results, meta):
    with open(os.path.join(OUT, "report.json"), "w", encoding="utf-8") as fh:
        json.dump({"meta": meta, "results": results}, fh, indent=1, default=str)
    lines = ["Row-cap memory test, started " + meta["started"] + (", finished " + meta["finished"]
                                                                 if meta.get("finished") else " (still running)"),
             "Pass: all steps, finite loss, free memory at least 6 GiB, GPU dedicated + shared at most 44 GiB.",
             "Torch peak over 29 GiB is flagged, not failed. All runs: ce_target_gb 0.5, grad_accum 2, pinned fix on.",
             "r007's 12k figures for comparison: torch peak reserved 28.70 GiB, GPU 43.96 GiB, lowest free 2.14 GiB.",
             ""]
    for r in results:
        head = f"{r.get('name')} cap {r['cap']}"
        if "steps" not in r:
            lines += [f"{head}: NOT RUN, {r.get('why')}", ""]
            continue
        verdict = "PASS" if r["pass"] else "FAIL - " + "; ".join(r["why"])
        flag = f" (torch peak {r['torch_peak_gib']} over 29)" if r["torch_over_29"] else ""
        lines.append(f"{head} tiled {r['tiled']} disk {r['disk']}: {verdict}{flag}")
        lines.append(f"  rows {r['rows'].get('kept')}, tokens {r['rows'].get('kept_tokens')}")
        lines.append(f"  torch peak {fmt(r['torch_peak_gib'])}, GPU max {fmt(r['gpu_gib'])}, lowest free "
                     f"{fmt(r['min_free_gib'])} (guard {fmt(r['guard_min_free_gib'])}), max commit "
                     f"{fmt(r['max_commit_gib'])}, session {fmt(r['session_seconds'])} s, offload folder max "
                     f"{fmt(r['offload_disk_max_gib'])} GiB")
        lines.append(f"  offload buffers after load: {fmt(r['offload_buffers'])}")
        lines.append(f"  free at start {r['free_at_start']} GiB; other processes over 1 GiB: "
                     + (", ".join(r["others"]) or "none"))
        if "others_at_low" in r:
            lines.append(f"  at the lowest free reading this test took every 10 s ({fmt(r['low_free_seen'])} GiB), "
                         "other processes over 1 GiB: " + (", ".join(r["others_at_low"]) or "none"))
        lines.append("  step | tokens | seconds | loss | torch peak | GPU ded+shr | lowest free | max commit")
        for s in r["steps"]:
            lines.append("  " + " | ".join(fmt(s[k]) for k in ("step", "tokens", "seconds", "loss", "torch_peak_gib",
                                                               "gpu_gib", "min_free_gib", "max_commit_gib")))
        lines.append("")
    with open(os.path.join(OUT, "report.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", default="R1,R2,R3,R4,R5,R6,R7")
    ap.add_argument("--steps", type=int, default=3)
    ap.add_argument("--rows", type=int, default=12)
    ap.add_argument("--swe-conversations", type=int, default=6000)
    ap.add_argument("--trainer", default=os.path.join(ROOT, "scripts", "train_longrun.py"))
    ap.add_argument("--no-portal-check", action="store_true", help="tests only")
    ap.add_argument("--no-disk", default="0", help="a cap, or auto: run it again without the SSD copies at the end")
    ap.add_argument("--tag", default="", help="folder suffix for a second test on one day")
    ap.add_argument("--run-dir", help="set by the portal; not used")
    ap.add_argument("--resume", action="store_true", help="set by the portal; not used")
    args = ap.parse_args()
    global OUT, RUNS
    if args.tag:
        OUT, RUNS = OUT + "-" + args.tag, RUNS + "-" + args.tag
    os.makedirs(os.path.join(OUT, "logs"), exist_ok=True)
    os.makedirs(RUNS, exist_ok=True)
    with open(BASE_CFG, encoding="utf-8") as fh:
        snap = yaml.safe_load(fh)["base_model"]
    meta = {"started": time.strftime("%Y-%m-%d %H:%M:%S"), "runs": args.runs, "steps": args.steps, "rows": args.rows}
    hits = busy(procs())
    if hits:
        raise SystemExit("not idle: " + ", ".join(hits))
    if not args.no_portal_check and not portal_ok():
        raise SystemExit("the portal gives no GPU readings (http://127.0.0.1:8080/api/metrics)")
    say("building candidate rows (skipped if already built)")
    cand = build(snap, args.swe_conversations)
    picked, results = {}, []
    wanted = set(args.runs.split(","))

    def attempt(name, cap, tiled, disk):
        if cap not in picked:
            picked[cap] = pick(cand, snap, cap, args.rows)
            say(f"cap {cap}: rows {picked[cap][1].get('kept')} tokens {picked[cap][1].get('kept_tokens')}")
        rows_file, info = picked[cap]
        free = mem_guard.read_system()["avail_gib"]
        for _ in range(30):  # up to 5 minutes for the last run's memory to come back
            if not operator.lt(free, IDLE_FREE):
                break
            time.sleep(10)
            free = mem_guard.read_system()["avail_gib"]
        ps = procs()
        disk_free = round(shutil.disk_usage(ROOT).free / 2 ** 30, 1)
        why = None
        if not info.get("kept"):
            why = f"no rows between {int(cap * 0.9)} and {cap} tokens ({info})"
        elif busy(ps):
            why = "not idle: " + ", ".join(busy(ps))
        elif operator.lt(free, IDLE_FREE):
            why = f"only {free} GiB free memory (needs {IDLE_FREE})"
        elif operator.lt(disk_free, IDLE_DISK):
            why = f"only {disk_free} GiB free on the disk (needs {IDLE_DISK})"
        if why:
            results.append({"name": name, "cap": cap, "why": why})
            report(results, meta)
            say(f"{name}: not run, {why}")
            return None
        res = run_one(name, cap, tiled, disk, rows_file, args.steps, args.trainer)
        res.update(rows=info, others=big(ps), free_at_start=free, disk_free_at_start_gib=disk_free)
        results.append(res)
        report(results, meta)
        say(f"{name}: " + ("PASS" if res["pass"] else "FAIL " + "; ".join(res["why"]))
            + (" (torch peak over 29)" if res["torch_over_29"] else ""))
        return res

    for name, cap, tiled, disk in PLAN:
        if name not in wanted:
            continue
        res = attempt(name, cap, tiled, disk)
        if res is None:
            break
        if not res["pass"] and name not in ("R1", "R2"):  # R1 and R2 only show what each switch saves at 12k
            break
    if args.no_disk == "auto":
        caps = [r["cap"] for r in results if r.get("pass") and r.get("disk") and operator.gt(r["cap"], 12288)]
        nd_cap = max(caps) if caps else 0
    else:
        nd_cap = int(args.no_disk)
    if nd_cap:
        attempt("N", nd_cap, True, False)
    meta["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    report(results, meta)
    say("done; report " + os.path.join(OUT, "report.txt"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
