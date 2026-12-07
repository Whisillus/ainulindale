from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from ainulindale.cuda.registers import Registers, RegisterType


@dataclass
class Instruction(ABC):
    predicate: Registers | None = field(default=None, kw_only=True)
    negate: bool = field(default=False, kw_only=True)

    def __post_init__(self) -> None:
        if self.predicate is None:
            if self.negate:
                raise ValueError("negate requires a predicate register")
        elif (
            not isinstance(self.predicate, Registers)
            or self.predicate.type is not RegisterType.PRED
            or len(self.predicate) != 1
        ):
            raise ValueError("predicate must be a single PRED register")

    @property
    @abstractmethod
    def writes(self) -> tuple[Registers, ...]:
        """Single-element registers written by this instruction."""

    @property
    @abstractmethod
    def operand_reads(self) -> tuple[Registers | str, ...]:
        """Registers, special registers, or symbols read by this instruction's operands."""

    @property
    def reads(self) -> tuple[Registers | str, ...]:
        """All inputs read by this instruction, including any guard predicate."""
        if self.predicate is None:
            return self.operand_reads
        return (self.predicate, *self.operand_reads)

    @abstractmethod
    def render_op(self) -> str:
        """Render the unpredicated PTX instruction without a trailing newline."""

    def render(self) -> str:
        """Render this single PTX instruction without a trailing newline."""
        if self.predicate is None:
            return self.render_op()
        prefix = "!" if self.negate else ""
        return f"@{prefix}{self.predicate.render()} {self.render_op()}"
