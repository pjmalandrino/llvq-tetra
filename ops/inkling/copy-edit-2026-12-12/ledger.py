"""A small double-entry ledger kept in memory, with a text report.

Accounts are named with a dotted path ("assets.bank", "expenses.food"). Every
transaction moves an amount between two accounts and keeps the books balanced:
the sum of every account is always zero. Amounts are integers in cents, so no
rounding ever happens inside the ledger.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
from collections import defaultdict
from typing import Iterable, Iterator


class LedgerError(ValueError):
    """Raised when a transaction or a query is malformed."""


@dataclasses.dataclass(frozen=True)
class Transaction:
    day: dt.date
    debit: str
    credit: str
    cents: int
    memo: str = ""

    def __post_init__(self) -> None:
        if self.cents <= 0:
            raise LedgerError(f"amount must be positive, got {self.cents}")
        if self.debit == self.credit:
            raise LedgerError(f"debit and credit are the same account: {self.debit}")
        for name in (self.debit, self.credit):
            check_account_name(name)


def check_account_name(name: str) -> None:
    parts = name.split(".")
    if not parts or any(not p or not p.isidentifier() for p in parts):
        raise LedgerError(f"bad account name: {name!r}")


def format_cents(cents: int) -> str:
    sign = "-" if cents < 0 else ""
    whole, frac = divmod(abs(cents), 100)
    return f"{sign}{whole:,}.{frac:02d}"


def parse_amount(text: str) -> int:
    text = text.strip().replace(",", "")
    if not text:
        raise LedgerError("empty amount")
    negative = text.startswith("-")
    if negative:
        text = text[1:]
    whole, _, frac = text.partition(".")
    if not whole.isdigit() or (frac and (not frac.isdigit() or len(frac) > 2)):
        raise LedgerError(f"bad amount: {text!r}")
    cents = int(whole) * 100 + int(frac.ljust(2, "0") or 0)
    return -cents if negative else cents


class Ledger:
    def __init__(self) -> None:
        self._entries: list[Transaction] = []

    def record(self, day: dt.date, debit: str, credit: str, amount: str, memo: str = "") -> Transaction:
        tx = Transaction(day, debit, credit, parse_amount(amount), memo)
        self._entries.append(tx)
        return tx

    def extend(self, rows: Iterable[tuple[str, str, str, str, str]]) -> int:
        added = 0
        for day, debit, credit, amount, memo in rows:
            self.record(dt.date.fromisoformat(day), debit, credit, amount, memo)
            added += 1
        return added

    def balances(self, until: dt.date | None = None) -> dict[str, int]:
        out: dict[str, int] = defaultdict(int)
        for tx in self._entries:
            if until is not None and tx.day > until:
                continue
            out[tx.debit] += tx.cents
            out[tx.credit] -= tx.cents
        return dict(out)

    def rollup(self, until: dt.date | None = None) -> dict[str, int]:
        """Balances summed up every prefix of the account names."""
        out: dict[str, int] = defaultdict(int)
        for name, cents in self.balances(until).items():
            parts = name.split(".")
            for i in range(1, len(parts) + 1):
                out[".".join(parts[:i])] += cents
        return dict(out)

    def monthly_totals(self, prefix: str) -> dict[str, int]:
        """Net movement of every account under `prefix`, month by month."""
        check_account_name(prefix)
        out: dict[str, int] = defaultdict(int)
        for tx in self._entries:
            month = f"{tx.day.year:04d}-{tx.day.month:02d}"
            if under(tx.debit, prefix):
                out[month] += tx.cents
            if under(tx.credit, prefix):
                out[month] -= tx.cents
        return dict(sorted(out.items()))

    def is_balanced(self) -> bool:
        return sum(self.balances().values()) == 0


def under(name: str, prefix: str) -> bool:
    return name == prefix or name.startswith(prefix + ".")


def report(ledger: Ledger, until: dt.date | None = None) -> str:
    totals = ledger.rollup(until)
    if not totals:
        return "(empty ledger)\n"
    width = max(len(name) for name in totals)
    lines = []
    for name in sorted(totals):
        depth = name.count(".")
        label = "  " * depth + name.rsplit(".", 1)[-1]
        lines.append(f"{label:<{width + 2}} {format_cents(totals[name]):>14}")
    lines.append("-" * (width + 17))
    lines.append(f"{'balanced':<{width + 2}} {str(ledger.is_balanced()):>14}")
    return "\n".join(lines) + "\n"


def read_rows(text: str) -> Iterator[tuple[str, str, str, str, str]]:
    """Rows of `day;debit;credit;amount;memo`, blank lines and `#` comments skipped."""
    for number, line in enumerate(text.splitlines(), start=1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        fields = [f.strip() for f in line.split(";")]
        if len(fields) == 4:
            fields.append("")
        if len(fields) != 5:
            raise LedgerError(f"line {number}: expected 4 or 5 fields, got {len(fields)}")
        yield fields[0], fields[1], fields[2], fields[3], fields[4]


SAMPLE = """
# day; debit; credit; amount; memo
2026-01-03; assets.bank; income.salary; 2,500.00; January pay
2026-01-05; expenses.rent; assets.bank; 900; rent
2026-01-09; expenses.food; assets.cash; 42.50; market
2026-02-03; assets.bank; income.salary; 2,500.00; February pay
2026-02-05; expenses.rent; assets.bank; 900; rent
2026-02-14; expenses.food.restaurant; assets.bank; 61.20; dinner
"""


def main() -> int:
    ledger = Ledger()
    ledger.extend(read_rows(SAMPLE))
    print(report(ledger), end="")
    for month, cents in ledger.monthly_totals("expenses").items():
        print(f"{month}  expenses {format_cents(cents)}")
    return 0 if ledger.is_balanced() else 1


if __name__ == "__main__":
    raise SystemExit(main())
