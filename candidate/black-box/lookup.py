#!/usr/bin/env python3
"""ATLAS-6R Black Box lookup. Reads handover.json (on disk) every call.
Usage: python3 lookup.py summary|facts|debunked|unresolved|changes|files|next
       python3 lookup.py show <ID>      e.g. show D-01
       python3 lookup.py search <text>
       python3 lookup.py note "text"    (appends to notes.jsonl; persists)
"""
import json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "handover.json")
NOTES = os.path.join(HERE, "notes.jsonl")

def load():
    with open(DATA, encoding="utf-8") as f:
        return json.load(f)

def entries(d):
    for k in ("verified_facts", "outdated_or_false_claims", "unresolved", "workcell_changes", "key_files", "next_actions"):
        for e in d.get(k, []):
            yield k, e

def fmt(e):
    return "\n".join(f"  {k}: {v}" for k, v in e.items())

def main():
    a = sys.argv[1:] or ["summary"]
    cmd, d = a[0], load()
    if cmd == "summary":
        m = d["meta"]
        print(f"{m['workcell']} handover ({m['written']}, {m['author']})\n{m['how_to_read']}\nController: {m['controller']}\n")
        print("VERIFIED FACTS:")
        for e in d["verified_facts"]: print(f"  {e['id']} [{e['status']}] {e['fact'][:110]}")
        print("\nFALSE / OUTDATED / MISDIAGNOSED CLAIMS:")
        for e in d["outdated_or_false_claims"]: print(f"  {e['id']} [{e['status']}] {e['claim'][:100]}  ({', '.join(e['where'])})")
        print("\nUNRESOLVED:")
        for e in d["unresolved"]: print(f"  {e['id']} {e['issue'][:110]}")
        print("\nNEXT:")
        for e in d["next_actions"]: print(f"  {e['n']}. {e['action'][:120]}")
    elif cmd in ("facts", "debunked", "unresolved", "changes", "files", "next"):
        key = {"facts": "verified_facts", "debunked": "outdated_or_false_claims", "unresolved": "unresolved",
               "changes": "workcell_changes", "files": "key_files", "next": "next_actions"}[cmd]
        for e in d[key]: print(fmt(e)); print()
    elif cmd == "show" and len(a) > 1:
        want = a[1].upper()
        hit = [e for _, e in entries(d) if str(e.get("id", "")).upper() == want]
        print(fmt(hit[0]) if hit else f"no entry {want}")
    elif cmd == "search" and len(a) > 1:
        q = " ".join(a[1:]).lower()
        n = 0
        for k, e in entries(d):
            if q in json.dumps(e).lower():
                print(f"[{k}] {e.get('id', e.get('n', ''))}: {fmt(e)}\n"); n += 1
        print(f"{n} match(es)")
    elif cmd == "note" and len(a) > 1:
        with open(NOTES, "a", encoding="utf-8") as f:
            f.write(json.dumps({"t": time.strftime("%Y-%m-%dT%H:%M:%S"), "note": " ".join(a[1:])}) + "\n")
        print("saved to", NOTES)
    else:
        print(__doc__)

if __name__ == "__main__":
    main()
