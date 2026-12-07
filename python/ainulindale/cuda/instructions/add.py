from dataclasses import dataclass

from ainulindale.arch import Arch
from ainulindale.cuda.instructions.base import Instruction
from ainulindale.cuda.registers import Registers, RegisterType


@dataclass
class AddF32(Instruction):
    arch: Arch
    dst: Registers
    lhs: Registers
    rhs: Registers

    def __post_init__(self) -> None:
        if self.arch.kind is not Arch.Kind.SM:
            raise ValueError(f"AddF32 requires an SM target, got {self.arch.kind!r}")
        if any(
            registers.type is not RegisterType.B32
            for registers in (self.dst, self.lhs, self.rhs)
        ):
            raise ValueError("AddF32 requires B32 destination and source registers")
        if any(len(registers) != 1 for registers in (self.dst, self.lhs, self.rhs)):
            raise ValueError(
                "AddF32 requires single-register operands, got "
                f"dst={len(self.dst)}, lhs={len(self.lhs)}, rhs={len(self.rhs)}"
            )

    @property
    def writes(self) -> tuple[Registers, ...]:
        return (self.dst,)

    @property
    def reads(self) -> tuple[Registers, ...]:
        return (self.lhs, self.rhs)

    def render(self) -> str:
        return f"add.f32 {self.dst.render()}, {self.lhs.render()}, {self.rhs.render()};"
