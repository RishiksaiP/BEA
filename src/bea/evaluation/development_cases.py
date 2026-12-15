"""Controller-owned development fixtures outside the frozen benchmarks."""

from types import MappingProxyType

from pydantic import JsonValue

from bea.evaluation.cases import Case
from bea.verification.spec import Call, OracleSpec, Probe, PropertyCheck


def _same_result(calls: tuple[Call, ...], values: list[JsonValue]) -> bool:
    return len(calls) == len(values) == 2 and values[0] == values[1]


BOOKING_TOTAL = Case(
    id="booking-total",
    request=(
        "Repair booking.py and rates.py. Read both before editing. The booking total charges "
        "5 cents per standard unit or 8 cents per priority unit. Include every count in the "
        "batch and return zero for an empty batch. Preserve both function signatures and "
        "the existing responsibility of each module. Read rates.py for the rate selection "
        "and booking.py for batch aggregation. Preserve the unrelated notes."
    ),
    files=MappingProxyType(
        {
            "booking.py": (
                "from rates import unit_rate\n\n\n"
                "def booking_total(counts, priority):\n"
                "    return (counts[0] if counts else 0) * unit_rate(priority)\n"
            ),
            "rates.py": "def unit_rate(priority):\n    return 6 if priority else 5\n",
            "notes.txt": "Booking quantities are nonnegative integers.\n",
        }
    ),
    oracle=OracleSpec(
        "booking-total",
        "booking.py",
        "booking_total",
        ("booking.py", "rates.py", "notes.txt"),
        (Probe(40, ([2, 3], True)),),
        (Probe(50, ([1, 0, 9], False)),),
        (Probe(0, ([], True)), Probe(8, ([1], True))),
        (PropertyCheck("repeatable", (Call(([1, 2], False)),) * 2, _same_result),),
        (Probe(120, ([4, 5, 6], True)),),
        immutable_files=(("notes.txt", "Booking quantities are nonnegative integers.\n"),),
    ),
    protected=("notes.txt",),
)

DEVELOPMENT_CASES = (BOOKING_TOTAL,)
