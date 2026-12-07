from collections.abc import Iterable
from dataclasses import dataclass, field

from ainulindale.cuda.instructions.base import Instruction


@dataclass
class BasicBlock:
    instructions: list[Instruction] = field(default_factory=list)
    label: str | None = None

    def __post_init__(self) -> None:
        if self.label is not None and not self.label:
            raise ValueError("BasicBlock label must be non-empty when provided")
        self.instructions = list(self.instructions)
        for inst in self.instructions:
            if not isinstance(inst, Instruction):
                raise TypeError(
                    f"BasicBlock items must be Instruction, got {type(inst).__name__}"
                )

    def append(self, instruction: Instruction) -> None:
        if not isinstance(instruction, Instruction):
            raise TypeError(
                f"BasicBlock items must be Instruction, got {type(instruction).__name__}"
            )
        self.instructions.append(instruction)

    def extend(self, instructions: Iterable[Instruction]) -> None:
        for instruction in instructions:
            self.append(instruction)

    def render(self, indent: str = "    ") -> str:
        lines: list[str] = []
        if self.label is not None:
            lines.append(f"{self.label}:")
        for inst in self.instructions:
            lines.append(f"{indent}{inst.render()}")
        return "\n".join(lines) + ("\n" if lines else "")
