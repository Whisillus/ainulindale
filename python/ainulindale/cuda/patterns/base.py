from abc import ABC, abstractmethod

from ainulindale.cuda.instructions.base import Instruction


class Pattern(ABC):
    @abstractmethod
    def expand(self) -> tuple[Instruction, ...]:
        """Expand this pattern into 1:1 physical PTX instructions."""

    def render(self) -> str:
        return "\n".join(inst.render() for inst in self.expand())
