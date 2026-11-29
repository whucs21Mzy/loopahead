"""Model profiles and the small public decoding configuration."""

import json
import os
from dataclasses import dataclass, field, replace
from pathlib import Path


@dataclass(frozen=True)
class Profile:
    name: str
    model_id: str
    recurrence: int
    step_size: int
    second_depth: int | None
    tree_nodes: int
    tree_depth: int
    reserve: int
    breadth: int
    mem_fraction_static: float
    ngram: int = 4
    max_breadth: int = 8
    warmup_tokens: int = 32
    yield_threshold: float = 2.0
    environment: dict[str, str] = field(default_factory=dict)

    def __post_init__(self):
        if self.step_size <= 0 or self.recurrence <= 0 or self.recurrence % self.step_size:
            raise ValueError("step_size must divide the full recurrence count")
        if self.second_depth is not None and not (
            self.step_size < self.second_depth < self.recurrence
            and self.second_depth % self.step_size == 0
        ):
            raise ValueError("second_depth must be a later pipeline boundary before FINAL")
        if not 1 <= self.tree_depth <= self.tree_nodes or not 0 <= self.reserve < self.tree_nodes:
            raise ValueError("invalid tree node, depth or reserve budget")
        if not 1 <= self.breadth <= self.max_breadth or self.ngram < 2:
            raise ValueError("invalid candidate breadth or context length")
        if not 0 < self.mem_fraction_static < 1:
            raise ValueError("mem_fraction_static must be between zero and one")
        if self.warmup_tokens < 0 or self.yield_threshold < 0:
            raise ValueError("warmup and yield threshold must be nonnegative")
        if any(not key.startswith('LOOPAHEAD_') for key in self.environment):
            raise ValueError("profile environment keys must use the LOOPAHEAD_ prefix")

    def override(self, **values):
        return replace(self, **{k: v for k, v in values.items() if v is not None})

    def apply_environment(self):
        for key, value in self.environment.items():
            if value.startswith('package:'):
                value = str(Path(__file__).parent / value.removeprefix('package:'))
            os.environ.setdefault(key, value)
        os.environ['LOOPAHEAD_Q1_TREE_EXPANSION_BREADTH'] = str(self.breadth)
        os.environ['LOOPAHEAD_Q1_TREE_SPINE_RESERVE'] = str(self.reserve)


def profiles():
    data = json.loads(Path(__file__).with_name('profiles.json').read_text())
    environments = data['environments']
    result = {}
    for name, values in data['profiles'].items():
        values = dict(values)
        family = values.pop('family')
        values['environment'] = (environments['common'] | environments[family]
                                 | values.get('environment', {}))
        result[name] = values
    return result


def load_profile(name):
    path = Path(name)
    if path.is_file():
        data = json.loads(path.read_text())
    else:
        available = profiles()
        if name not in available:
            raise ValueError(f"unknown profile {name!r}, choose from {', '.join(available)}")
        data = available[name]
    return Profile(**data)
