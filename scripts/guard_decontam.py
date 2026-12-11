"""Check the loop's pools against the BFCL and CWEval items with the word-overlap rule, and add those items to the
lists that check new pools (11 Dec 2026, my rule: no training on the tests or close to them).

The pools were prepared before the BFCL and CWEval checks existed, so their rows were checked by the word-overlap rule
(anneal/evalsets.py OverlapIndex: at least 30% of an item's 13-grams, or word-set Jaccard over 0.8) against the gate,
the MMLU-Pro check and EvalPlus only. This script:
  1. appends every BFCL item (its user question, and its function docs) and every CWEval task (its prompt) to
     data/eval/decontam_extra.jsonl, so pools prepared from now on leave out rows that overlap them (a copy of the old
     file first: decontam_extra.before-guards-TIME.jsonl; items already there are not added twice);
  2. writes data/eval/paraphrase_tests/bfcl.jsonl and cweval.jsonl (id + prompt) for the reworded-copy check
     (scripts/paraphrase_check.py --test bfcl=... --test cweval=...);
  3. reads every pool (data/processed/loop/NAME/train.jsonl; folders with a dot are set-aside copies) and writes the row
     key of each row that overlaps a BFCL or CWEval item to data/eval/guard_overlap_keys.txt, which the loop never hands
     out or replays (scripts/loop.py blocked_keys); results/guard_decontam/report.json says how many per pool and
     which items (no row text).
Steps 1 and 2 are skipped with --scan-only. Run it with the loop stopped (it reads the pools the loop writes).

  python scripts/guard_decontam.py [--scan-only] [--pools data/processed/loop]
"""
import argparse
import glob
import hashlib
import json
import os
import shutil
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from anneal import evalsets as E  # noqa: E402
from anneal.rowkeys import row_key  # noqa: E402

BFCL = os.path.join(E.EVAL_DIR, "bfcl_java_js.jsonl")
CWEVAL = os.path.join(E.EVAL_DIR, "cweval_go_js.jsonl")
KEYS_OUT = os.path.join(E.EVAL_DIR, "guard_overlap_keys.txt")
TESTS_DIR = os.path.join(E.EVAL_DIR, "paraphrase_tests")
REPORT_DIR = os.path.join(ROOT, "results", "guard_decontam")


def user_text(messages):
    return "\n".join(str(m.get("content") or "") for m in messages if m.get("role") == "user")


def guard_items():
    """[(id, text)]: each BFCL item's question and its function docs, each CWEval task's prompt."""
    items = []
    for r in E.read_jsonl(BFCL):
        items.append(("bfcl/" + r["id"], user_text(r["messages"])))
        items.append(("bfcl/" + r["id"] + "/functions", json.dumps(r.get("function") or [], ensure_ascii=False)))
    for r in E.read_jsonl(CWEVAL):
        items.append(("cweval/" + r["id"], user_text(r["messages"])))
    return [(i, t) for i, t in items if t.strip()]


def extend_decontam(items):
    """Add the items to decontam_extra.jsonl (a copy of it first). Returns how many were added."""
    have = {r.get("id") for r in E.read_jsonl(E.DECONTAM_EXTRA)}
    add = [{"id": i, "prompt": t} for i, t in items if i not in have]
    if not add:
        return 0
    back = E.DECONTAM_EXTRA[:-len(".jsonl")] + time.strftime(".before-guards-%Y%m%d-%H%M%S.jsonl")
    shutil.copyfile(E.DECONTAM_EXTRA, back)
    tmp = E.DECONTAM_EXTRA + ".tmp"
    shutil.copyfile(E.DECONTAM_EXTRA, tmp)
    with open(tmp, "a", encoding="utf-8") as fh:
        for r in add:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, E.DECONTAM_EXTRA)
    print(f"{E.DECONTAM_EXTRA}: {len(add)} BFCL and CWEval items added (copy of the old file: {back})")
    return len(add)


def write_tests():
    os.makedirs(TESTS_DIR, exist_ok=True)
    for name, path in (("bfcl", BFCL), ("cweval", CWEVAL)):
        rows = [{"id": r["id"], "prompt": user_text(r["messages"])} for r in E.read_jsonl(path)]
        E.write_jsonl(os.path.join(TESTS_DIR, name + ".jsonl"), rows)
        print(f"{os.path.join(TESTS_DIR, name + '.jsonl')}: {len(rows)} items")


def first_user(messages):
    return next((str(m.get("content") or "") for m in messages if m.get("role") == "user"), "")


def target_text(messages):
    last = messages[-1] if messages else {}
    return str(last.get("content") or "") + json.dumps(last.get("tool_calls") or [], ensure_ascii=False)


def scan(pools, index):
    """{pool: {"rows": n, "flagged": n, "items": {item id: rows}}} and the flagged row keys. A row's text is all its
    user text and its trained turn (the 13-gram rule), its first user message for the Jaccard rule: what
    scripts/public_source.py checks at preparation. Prompt-and-answer rows (prepare_dataset.py) read the same way."""
    report, keys = {}, set()
    seen = {}  # the same text in several rows (steps of one session share their user text) is checked once
    for path in sorted(glob.glob(os.path.join(pools, "*", "train.jsonl"))):
        name = os.path.basename(os.path.dirname(path))
        if "." in name:
            continue
        rows = flagged = 0
        items = {}
        t0 = time.time()
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                rows += 1
                row = json.loads(line)
                msgs = row.get("messages") or []
                text = user_text(msgs) + "\n" + target_text(msgs)
                h = hashlib.sha1(text.encode("utf-8")).hexdigest()
                if h not in seen:
                    seen[h] = sorted(index.hits(text, jaccard_text=first_user(msgs)))
                hit = seen[h]
                if hit:
                    flagged += 1
                    k = row_key(row)
                    if k:
                        keys.add(k)
                    for i in hit:
                        items[i] = items.get(i, 0) + 1
        report[name] = {"rows": rows, "flagged": flagged, "items": items, "seconds": round(time.time() - t0)}
        print(f"  {name}: {flagged} of {rows} rows overlap a BFCL or CWEval item"
              + (f" {sorted(items)[:5]}" if items else "") + f" ({report[name]['seconds']} s)")
    return report, keys


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--scan-only", action="store_true", help="only step 3")
    ap.add_argument("--pools", default=os.path.join(ROOT, "data", "processed", "loop"))
    args = ap.parse_args()
    for p in (BFCL, CWEVAL, E.DECONTAM_EXTRA):
        if not os.path.exists(p):
            raise SystemExit(f"{p} is missing")
    items = guard_items()
    print(f"{len(items)} BFCL and CWEval texts")
    added = 0
    if not args.scan_only:
        added = extend_decontam(items)
        write_tests()
    index = E.OverlapIndex(items)
    report, keys = scan(args.pools, index)
    tmp = KEYS_OUT + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write("".join(k + "\n" for k in sorted(keys)))
    os.replace(tmp, KEYS_OUT)
    os.makedirs(REPORT_DIR, exist_ok=True)
    out = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "items": len(items), "decontam_added": added,
           "keys": len(keys), "keys_file": KEYS_OUT, "pools": report,
           "rule": "anneal/evalsets.py OverlapIndex: 30% of an item's 13-grams, or word-set Jaccard over 0.8"}
    with open(os.path.join(REPORT_DIR, "report.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    print(f"{len(keys)} row keys in {KEYS_OUT}; report {os.path.join(REPORT_DIR, 'report.json')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
