from dataclasses import dataclass

from ainulindale.arch import Arch
from ainulindale.cuda.registers import Registers, RegisterType


@dataclass
class AddF32:
    arch: Arch
    dst: Registers
    lhs: Registers
    rhs: Registers

    def render(self) -> str:
        if self.arch.kind is not Arch.Kind.SM:
            raise ValueError(f"AddF32 requires an SM target, got {self.arch.kind!r}")
        if any(
            registers.type is not RegisterType.B32
            for registers in (self.dst, self.lhs, self.rhs)
        ):
            raise ValueError("AddF32 requires B32 destination and source registers")
        if not len(self.dst) == len(self.lhs) == len(self.rhs):
            raise ValueError(
                "AddF32 requires equal register counts, got "
                f"dst={len(self.dst)}, lhs={len(self.lhs)}, rhs={len(self.rhs)}"
            )
        return "\n".join(
            f"add.f32 {dst}, {lhs}, {rhs};"
            for dst, lhs, rhs in zip(self.dst, self.lhs, self.rhs)
        )
