"""Records of how an anytime mining run spent its budget."""

from dataclasses import dataclass

from .reinforced import SliceOutcome

__all__ = ["AnytimeReport", "LengthReport"]


@dataclass(frozen=True, slots=True)
class LengthReport:
    """What one rule length cost and yielded.

    Parameters
    ----------
    length : int
        The rule body length mined.
    batches : int
        Batches run at this length.
    new_rules : int
        Candidate rules first seen at this length.
    seconds : float
        Wall-clock time spent.
    saturated : bool
        ``True`` if mining stopped because new rules dried up, ``False``
        if the budget ran out first.
    reward : float
        Summed slice rewards, from :func:`~anyburl.reinforced.slice_reward`.
    """

    length: int
    batches: int
    new_rules: int
    seconds: float
    saturated: bool
    reward: float = 0.0

    def after(self, outcome: SliceOutcome, new_rules: int) -> "LengthReport":
        """Return this report extended by one more slice."""
        return LengthReport(
            length=self.length,
            batches=self.batches + 1,
            new_rules=self.new_rules + new_rules,
            seconds=self.seconds + outcome.seconds,
            saturated=outcome.saturated,
            reward=self.reward + outcome.reward,
        )


@dataclass(frozen=True, slots=True)
class AnytimeReport:
    """A record of how a mining run spent its budget.

    Parameters
    ----------
    lengths : tuple[LengthReport, ...]
        Per-length detail, in the order mined.
    seconds : float
        Total wall-clock time.
    completed : bool
        ``True`` if every length saturated within the budget. ``False``
        means the run was cut off, and a larger budget would find more.
    """

    lengths: tuple[LengthReport, ...]
    seconds: float
    completed: bool

    @property
    def new_rules(self) -> int:
        """Return the total candidate rules found across all lengths."""
        return sum(report.new_rules for report in self.lengths)

    def describe(self) -> str:
        """Return a short human-readable summary of the run."""
        status = "saturated" if self.completed else "budget exhausted"
        per_length = ", ".join(
            f"len {r.length}: {r.new_rules} rules in {r.batches} batch(es), "
            f"{r.seconds:.1f}s"
            f"{'' if r.saturated else ' (cut off)'}"
            for r in self.lengths
        )
        return f"{self.seconds:.1f}s, {status}; {per_length}"
