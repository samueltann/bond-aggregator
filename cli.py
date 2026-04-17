from __future__ import annotations

import argparse
import bisect
import re
import sys
from dataclasses import dataclass

import pandas as pd

from ingestion import load_input_data
from metrics import DEFAULT_FACE_VALUE, OUTPUT_COLUMNS, compute_metrics

_HELP = (
    "Commands:\n"
    "  show bond <ID>                  latest state for a bond\n"
    "  show bond <ID> at event <N>     state at or before event N\n"
    "  pnl bond <ID> since event <N>   P&L from event N onwards\n"
    "  help                            show this message\n"
    "  quit / exit                     exit"
)


class CommandError(Exception):
    pass


# ---------------------------------------------------------------------------
# In-memory index
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class EventSnapshot:
    event_id: int
    bond_id: str
    position: float
    clean_price: float
    accrued_interest: float
    dirty_price: float
    pv: float
    delta_pv: float


class BondIndex:
    """Sorted, hashmap-backed store for one bond's events."""

    def __init__(self, snapshots: list[EventSnapshot]) -> None:
        self._ids: list[int] = [s.event_id for s in snapshots]   # sorted ascending
        self._map: dict[int, EventSnapshot] = {s.event_id: s for s in snapshots}

    def latest(self) -> EventSnapshot:
        return self._map[self._ids[-1]]

    def at_or_before(self, event_id: int) -> EventSnapshot | None:
        idx = bisect.bisect_right(self._ids, event_id) - 1
        return self._map[self._ids[idx]] if idx >= 0 else None

    def since(self, event_id: int) -> list[EventSnapshot]:
        idx = bisect.bisect_left(self._ids, event_id)
        return [self._map[eid] for eid in self._ids[idx:]]

    @property
    def last_event_id(self) -> int:
        return self._ids[-1]


def build_index(result: pd.DataFrame) -> dict[str, BondIndex]:
    index: dict[str, BondIndex] = {}
    for bond_id, group in result.groupby("BondID", sort=False):
        snapshots = [
            EventSnapshot(
                event_id=int(row.EventID),
                bond_id=str(bond_id),
                position=float(row.Position),
                clean_price=float(row.CleanPrice),
                accrued_interest=float(row.AccruedInterest),
                dirty_price=float(row.DirtyPrice),
                pv=float(row.PV),
                delta_pv=float(row.DeltaPV),
            )
            for row in group.sort_values("EventID").itertuples()
        ]
        index[str(bond_id)] = BondIndex(snapshots)
    return index


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

def _print_snapshot(s: EventSnapshot) -> None:
    rows = [
        ("Position",          s.position),
        ("Clean Price",       s.clean_price),
        ("Accrued Interest",  s.accrued_interest),
        ("Dirty Price",       s.dirty_price),
        ("PV (Present Value)", s.pv),
        ("Delta PV",          s.delta_pv),
    ]
    table = pd.DataFrame({"Metric": [r[0] for r in rows], "Value": [r[1] for r in rows]})
    print(f"EventID: {s.event_id}  BondID: {s.bond_id}")
    print(table.to_string(index=False))
    print()


# ---------------------------------------------------------------------------
# Lookup helpers
# ---------------------------------------------------------------------------

def _resolve_bond(index: dict[str, BondIndex], query: str) -> BondIndex:
    q = query.strip()
    for key, bond_index in index.items():
        if key.strip().upper() == q.upper():
            return bond_index
        if key.strip().replace(" ", "").upper() == q.replace(" ", "").upper():
            return bond_index
    available = ", ".join(sorted(index))
    raise CommandError(f"Bond '{query}' not found. Available: {available}")


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------

def _cmd_show(index: dict[str, BondIndex], bond_query: str, event_id: int | None = None) -> None:
    bond = _resolve_bond(index, bond_query)
    if event_id is not None:
        if event_id < 0:
            raise CommandError(f"Event ID must be a positive integer, got {event_id}")
        snapshot = bond.at_or_before(event_id)
        if snapshot is None:
            raise CommandError(f"No data for bond {bond_query} at event {event_id}")
    else:
        snapshot = bond.latest()
    _print_snapshot(snapshot)


def _cmd_pnl_since(index: dict[str, BondIndex], bond_query: str, since_event_id: int) -> None:
    if since_event_id < 0:
        raise CommandError(f"Event ID must be a positive integer, got {since_event_id}")
    bond = _resolve_bond(index, bond_query)
    snapshots = bond.since(since_event_id)
    if not snapshots:
        raise CommandError(
            f"No data for bond {bond_query} after event {since_event_id}. "
            f"Last event: {bond.last_event_id}"
        )
    cumulative, rows = 0.0, []
    for s in snapshots:
        cumulative += s.delta_pv
        rows.append((s.event_id, s.delta_pv, cumulative))

    table = pd.DataFrame(rows, columns=["Event ID", "Delta PV", "Cumulative PnL"])
    print(f"PnL for {snapshots[0].bond_id} since event {since_event_id}\n")
    print(table.to_string(index=False))
    print(f"\nTotal PnL: {cumulative:.4f}")


# ---------------------------------------------------------------------------
# Command parsing & dispatch
# ---------------------------------------------------------------------------

_COMMANDS = [
    (re.compile(r'show\s+bond\s+(.+?)\s+at\s+event\s+(\d+)$', re.IGNORECASE), "show_at"),
    (re.compile(r'show\s+bond\s+(.+)$', re.IGNORECASE), "show"),
    (re.compile(r'pnl\s+bond\s+(.+?)\s+since\s+event\s+(\d+)$', re.IGNORECASE), "pnl_since"),
]


def _parse_command(tokens: list[str]) -> tuple | None:
    text = " ".join(tokens).strip()
    for pattern, name in _COMMANDS:
        m = pattern.match(text)
        if m:
            return (name, *[g.strip() for g in m.groups()])
    return None


def _dispatch(index: dict[str, BondIndex], tokens: list[str]) -> None:
    parsed = _parse_command(tokens)
    if parsed is None:
        print("Unrecognised command. Type 'help' for usage.")
        return
    try:
        if parsed[0] == "show":
            _cmd_show(index, parsed[1])
        elif parsed[0] == "show_at":
            _cmd_show(index, parsed[1], event_id=int(parsed[2]))
        elif parsed[0] == "pnl_since":
            _cmd_pnl_since(index, parsed[1], since_event_id=int(parsed[2]))
    except CommandError as e:
        print(f"Error: {e}")


def _run_repl(index: dict[str, BondIndex]) -> None:
    print("Bond aggregator — interactive mode  (type 'help' for commands)\n")
    while True:
        try:
            line = input(">> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not line:
            continue
        if line.lower() in {"quit", "exit"}:
            break
        if line.lower() == "help":
            print(_HELP)
            continue
        _dispatch(index, line.split())


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def run_cli() -> None:
    parser = argparse.ArgumentParser(
        description="Event-driven bond aggregation CLI",
        epilog=_HELP,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--events", required=True, help="Path to events file (.csv/.xlsx)")
    parser.add_argument("--bonds", required=True, help="Path to bond metadata file (.csv/.xlsx)")
    parser.add_argument("--output", help="Save full results to CSV")
    parser.add_argument(
        "--face-value",
        type=float,
        default=DEFAULT_FACE_VALUE,
        help=f"Face value used in AI formula (default: {DEFAULT_FACE_VALUE})",
    )
    parser.add_argument("command", nargs="*", help="Single command to run (omit to enter interactive mode)")
    args = parser.parse_args()

    enriched = load_input_data(args.events, args.bonds)
    result = compute_metrics(enriched, face_value=args.face_value)

    if args.output:
        result[OUTPUT_COLUMNS].to_csv(args.output, index=False)
        print(f"Wrote output to {args.output}")
        return

    index = build_index(result)

    if not args.command:
        _run_repl(index)
        return

    parsed = _parse_command(args.command)
    if parsed is None:
        sys.exit(f"Error: unrecognised command: '{' '.join(args.command)}'\n{_HELP}")
    try:
        _dispatch(index, args.command)
    except CommandError as e:
        sys.exit(f"Error: {e}")


if __name__ == "__main__":
    run_cli()
