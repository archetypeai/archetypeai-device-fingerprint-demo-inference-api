"""PASS / WARN / FAIL / INFO lines for the preflight checks; exit non-zero only on FAIL."""
from __future__ import annotations


class Report:
    def __init__(self, title: str):
        self.rows = []
        print(f"== {title}")

    def add(self, level: str, check: str, detail: str) -> None:
        self.rows.append(level)
        print(f"  {level:<4}  {check:<34} {detail}")

    def check(self, ok: bool, check: str, good: str, bad: str, level: str = "FAIL") -> None:
        self.add("PASS" if ok else level, check, good if ok else bad)

    def finish(self) -> int:
        counts = {k: self.rows.count(k) for k in ("PASS", "WARN", "FAIL", "INFO")}
        print("  " + ", ".join(f"{v} {k}" for k, v in counts.items()))
        return 1 if counts["FAIL"] else 0
