from dataclasses import dataclass

from ainulindale.arch import Arch
from ainulindale.cuda.instructions.add import AddF32
from ainulindale.cuda.patterns.base import Pattern
from ainulindale.cuda.registers import Registers, RegisterType


@dataclass
class AddF32Batch(Pattern):
    arch: Arch
    dst: Registers
    lhs: Registers
    rhs: Registers

    def __post_init__(self) -> None:
        if self.arch.kind is not Arch.Kind.SM:
            raise ValueError(
                f"AddF32Batch requires an SM target, got {self.arch.kind!r}"
            )
        if any(
            registers.type is not RegisterType.B32
            for registers in (self.dst, self.lhs, self.rhs)
        ):
            raise ValueError("AddF32Batch requires B32 destination and source registers")
        if not self.dst or not (len(self.dst) == len(self.lhs) == len(self.rhs)):
            raise ValueError(
                "AddF32Batch requires non-empty equal register counts, got "
                f"dst={len(self.dst)}, lhs={len(self.lhs)}, rhs={len(self.rhs)}"
            )

    def expand(self) -> tuple[AddF32, ...]:
        return tuple(
            AddF32(self.arch, dst, lhs, rhs)
            for dst, lhs, rhs in zip(self.dst, self.lhs, self.rhs)
        )
