from abc import ABC, abstractmethod

from ainulindale.cuda.registers import Registers


class Instruction(ABC):
    @property
    @abstractmethod
    def writes(self) -> tuple[Registers, ...]:
        """Single-element registers written by this instruction."""

    @property
    @abstractmethod
    def reads(self) -> tuple[Registers | str, ...]:
        """Single-element registers, special registers, or parameters read by this instruction."""

    @abstractmethod
    def render(self) -> str:
        """Render this single PTX instruction without a trailing newline."""
