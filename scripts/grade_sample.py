"""Interactive terminal grader for eval/human_sample.tsv (fills the `label` column, saving after every grade).

  uv run python scripts/grade_sample.py [--sample eval/human_sample.tsv]

Keys: 0-3 grade, b back one, s skip, q quit. Resumes at the first unlabeled row. The scale matches the
judge's (UMBRELA, situation wording; DECISIONS V8). No judge grades or retrieval modes are shown (blind).
"""
import argparse
import csv
import os
import shutil
import sys
import textwrap
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cfpb_hyde.config import ROOT  # noqa: E402

SCALE = """  3 = dedicated to the query and describes the SAME situation
  2 = describes a SIMILAR situation (partial match, or buried in extra detail)
  1 = related to the query but NOT the same situation
  0 = nothing to do with the query"""


def read(p: Path) -> tuple[list[str], list[dict]]:
    with open(p, newline="", encoding="utf-8") as f:
        r = csv.DictReader(f, delimiter="\t")
        return list(r.fieldnames or []), list(r)


def write(p: Path, fields: list[str], rows: list[dict]) -> None:
    tmp = p.with_suffix(".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fields, delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, p)  # atomic: a crash never leaves a half-written sample


def show(i: int, rows: list[dict]) -> None:
    r, width = rows[i], min(shutil.get_terminal_size().columns, 110)
    done = sum(1 for x in rows if x["label"].strip())
    print("\033[2J\033[H", end="")  # clear screen
    print(f"[{i + 1}/{len(rows)}]  graded {done}/{len(rows)}   qid={r['qid']} docid={r['docid']}")
    print("=" * width)
    print("QUERY:\n" + textwrap.fill(r["query"], width, initial_indent="  ", subsequent_indent="  "))
    print("-" * width + "\nCOMPLAINT:")
    for para in r["narrative"].splitlines():
        print(textwrap.fill(para, width, initial_indent="  ", subsequent_indent="  ") if para.strip() else "")
    print("-" * width + "\n" + SCALE)
    if r["label"].strip():
        print(f"  (current grade: {r['label']})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", type=Path, default=ROOT / "eval" / "human_sample.tsv")
    a = ap.parse_args()
    fields, rows = read(a.sample)
    todo = [i for i, r in enumerate(rows) if not r["label"].strip()]
    i = todo[0] if todo else 0
    while 0 <= i < len(rows):
        show(i, rows)
        k = input("grade [0-3], b=back, s=skip, q=quit > ").strip().lower()
        if k in {"0", "1", "2", "3"}:
            rows[i]["label"] = k
            write(a.sample, fields, rows)
            i += 1
        elif k == "b":
            i = max(0, i - 1)
        elif k == "s":
            i += 1
        elif k == "q":
            break
    left = sum(1 for r in rows if not r["label"].strip())
    print(f"saved {a.sample}: {len(rows) - left}/{len(rows)} graded" + ("" if left else " - done"))


if __name__ == "__main__":
    main()
