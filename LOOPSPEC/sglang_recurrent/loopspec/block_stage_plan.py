"""Stage-count-independent placement of a q1 block continuation."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Q1BlockStagePlan:
    loops: int
    prefix_stages: tuple[int, ...]
    final_stage: int

    @classmethod
    def for_loops(cls, loops: int) -> "Q1BlockStagePlan":
        if loops < 4:
            raise ValueError("q1 block continuation needs at least four loops")
        return cls(loops, tuple(range(1, loops - 1)), loops - 1)

    def reusable_root_stages(
        self, root_next_stage: int, start_stage: int = 1,
    ) -> tuple[int, ...]:
        """Prefix stages already executed by the ordinary root lane.

        `root_next_stage` is the lane's next zero-based loop, not a fixed q
        label. The remaining prefix stages still need the root in the block
        graph, so this works for any supported number of loops.
        """
        if not 1 <= root_next_stage <= self.final_stage:
            raise ValueError("root next stage is outside the block pipeline")
        if start_stage < 1:
            raise ValueError("first reusable root stage must be positive")
        return tuple(
            stage for stage in self.prefix_stages
            if start_stage <= stage < root_next_stage
        )
