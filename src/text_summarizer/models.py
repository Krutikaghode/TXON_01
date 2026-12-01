from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass(frozen=True)
class Summary:
    """A parsed summary: one short paragraph plus exactly three takeaways."""

    summary: str
    takeaways: list[str] = field(default_factory=list)
    provider: str = ""
    model: str = ""

    def to_dict(self) -> dict:
        return asdict(self)
