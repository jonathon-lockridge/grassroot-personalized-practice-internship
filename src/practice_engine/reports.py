"""Read students' "Report a problem" notes, and put a checked problem back (T7i).

A reported problem is not picked for anyone until its reports are cleared, so after
fixing or checking a problem, clear it here:

    python -m practice_engine.reports                 # the reports still standing
    python -m practice_engine.reports --all           # cleared ones too
    python -m practice_engine.reports --clear ID      # put problem ID back

It reads the saved file the server uses: PRACTICE_DB, or practice.db in the repo.
"""

import argparse
import os
from collections.abc import Sequence
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path

from practice_engine.storage import clear_reports, load_reports, open_storage

REPO = Path(__file__).resolve().parents[2]

# The reasons as the page says them.
REASON_WORDS = {
    "wrong_answer": "the answer marked right is wrong",
    "confusing": "confusing or unclear",
    "other": "something else",
}


def main(argv: Sequence[str] | None = None, db_path: str | Path | None = None) -> int:
    """The command. Gives back 0, or 2 when --clear names a problem with no standing
    report (nothing changed)."""
    parser = argparse.ArgumentParser(description="Read and clear reported problems.")
    parser.add_argument("--all", action="store_true", help="also list cleared reports")
    parser.add_argument("--clear", metavar="ID", help="put problem ID back after checking it")
    args = parser.parse_args(argv)
    path = db_path or os.environ.get("PRACTICE_DB") or REPO / "practice.db"
    with closing(open_storage(path)) as db:
        if args.clear:
            cleared = clear_reports(db, args.clear, datetime.now(UTC))
            if not cleared:
                print(f"'{args.clear}' has no standing report; nothing changed.")
                return 2
            print(f"Cleared {cleared} report(s): '{args.clear}' can be picked again.")
            return 0
        reports = load_reports(db, include_cleared=args.all)
    if not reports:
        print("No reports." if args.all else "No standing reports.")
        return 0
    for report in reports:
        when = report.reported_at.strftime("%Y-%m-%d %H:%M UTC")
        state = "" if report.cleared_at is None else " (cleared)"
        print(f"{report.course_id} / {report.problem_id}{state}")
        print(f"  {when}, {report.nickname}: {REASON_WORDS.get(report.reason, report.reason)}")
        if report.note:
            print(f"  “{report.note}”")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
