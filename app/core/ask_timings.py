from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from time import perf_counter_ns
from typing import Literal


Stage = Literal["search", "context", "ollama"]


@dataclass
class AskTimings:
    stage_ms: dict[Stage, float] = field(default_factory=dict)
    failed_stage: Stage | None = None
    matches_count: int | None = None
    sources_count: int | None = None
    truncated_sources_count: int | None = None

    def log_fields(self) -> dict[str, float | int | str]:
        fields: dict[str, float | int | str] = {
            f"{stage}_ms": elapsed for stage, elapsed in self.stage_ms.items()
        }
        if self.failed_stage is not None:
            fields["failed_stage"] = self.failed_stage
        for key in ("matches_count", "sources_count", "truncated_sources_count"):
            count = getattr(self, key)
            if count is not None:
                fields[key] = count
        return fields


@contextmanager
def measure_stage(timings: AskTimings | None, stage: Stage) -> Iterator[None]:
    if timings is None:
        yield
        return
    started = perf_counter_ns()
    try:
        yield
    except Exception:
        timings.failed_stage = stage
        raise
    finally:
        timings.stage_ms[stage] = round((perf_counter_ns() - started) / 1_000_000, 3)
