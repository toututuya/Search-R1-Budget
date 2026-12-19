"""A closed, synthetic two-hop library catalog for tool-use experiments."""

from dataclasses import dataclass
import random

ACTIONS = ("catalog", "inventory", "archive", "answer_A", "answer_B")
LETTERS = "ABCDE"
MAX_TURNS = 5


@dataclass(frozen=True)
class Task:
    title: str
    record: str
    field: str
    answer: int


def tasks(split: str, count: int) -> list[Task]:
    if split not in {"train", "evaluation"} or count < 1:
        raise ValueError("Use a known split and a positive size")
    rng = random.Random(81 if split == "train" else 290)
    return [
        Task(f"{split}-book-{i}", f"{split}-record-{rng.getrandbits(48):012x}",
             rng.choice(("inventory", "archive")), rng.randrange(2))
        for i in range(count)
    ]


@dataclass
class Episode:
    task: Task
    has_catalog: bool = False
    observed: int | None = None
    answer: int | None = None
    calls: int = 0
    failed_calls: int = 0

    @property
    def state(self) -> int:
        stage = 0 if not self.has_catalog else 1 if self.observed is None else 2 + self.observed
        return 4 * (self.task.field == "archive") + stage

    def prompt(self, history: list[str]) -> str:
        context = "\n".join(history) if history else "(empty)"
        return (
            "Select one action. A: catalog lookup. B: inventory lookup. "
            "C: archive lookup. D: final answer A. E: final answer B.\n"
            "First find the record for the title. Use the requested field's tool "
            "to read its value (A or B), then answer.\n"
            f"Title: {self.task.title}. Requested field: {self.task.field}.\n"
            f"History:\n{context}\nAction:"
        )

    def step(self, action: int) -> str:
        if action >= 3:
            self.answer = action - 3
            return "Finished"
        self.calls += 1
        if action == 0:
            if self.has_catalog:
                self.failed_calls += 1
            self.has_catalog = True
            return f"catalog: record={self.task.record}"
        if not self.has_catalog or ACTIONS[action] != self.task.field or self.observed is not None:
            self.failed_calls += 1
            return f"{ACTIONS[action]}: no new matching evidence"
        self.observed = self.task.answer
        return f"{ACTIONS[action]}: record={self.task.record}, value={LETTERS[self.observed]}"

    @property
    def correct(self) -> bool:
        return self.answer == self.task.answer

    @property
    def grounded(self) -> bool:
        return self.correct and self.observed == self.answer

    def reward(self, variant: str) -> float:
        if variant == "outcome":
            return float(self.correct)
        if variant != "grounded":
            raise ValueError(f"Unknown reward: {variant}")
        return (
            float(self.grounded) + 0.15 * (self.observed is not None)
            + 0.05 * self.has_catalog - 0.03 * self.calls - 0.06 * self.failed_calls
        )
