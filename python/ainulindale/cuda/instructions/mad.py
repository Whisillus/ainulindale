from dataclasses import dataclass
from enum import Enum
from typing import ClassVar

from ainulindale.arch import Arch
from ainulindale.cuda.instructions.base import Instruction
from ainulindale.cuda.instructions.common import DataType
from ainulindale.cuda.registers import Registers


class MadMode(Enum):
    LO = "lo"


@dataclass
class Mad(Instruction):
    supported_dtypes: ClassVar[dict[MadMode, frozenset[DataType]]] = {
        MadMode.LO: frozenset({DataType.S32, DataType.U32, DataType.S64, DataType.U64}),
    }

    arch: Arch
    mode: MadMode
    dtype: DataType
    dst: Registers
    a: Registers
    b: Registers
    c: Registers

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.arch.kind is not Arch.Kind.SM:
            raise ValueError(f"Mad requires an SM target, got {self.arch.kind!r}")
        if self.mode not in self.supported_dtypes:
            raise ValueError(f"Mad does not support mode {self.mode!r}")
        if self.dtype not in self.supported_dtypes[self.mode]:
            raise ValueError(
                f"Mad.{self.mode.value} does not support dtype {self.dtype!r}"
            )
        expected_reg = self.dtype.register_type
        if any(
            registers.type is not expected_reg
            for registers in (self.dst, self.a, self.b, self.c)
        ):
            raise ValueError(
                f"Mad.{self.mode.value}.{self.dtype.value} requires {expected_reg.name} registers"
            )
        if any(len(registers) != 1 for registers in (self.dst, self.a, self.b, self.c)):
            raise ValueError(
                "Mad requires single-register operands, got "
                f"dst={len(self.dst)}, a={len(self.a)}, b={len(self.b)}, c={len(self.c)}"
            )

    @property
    def writes(self) -> tuple[Registers, ...]:
        return (self.dst,)

    @property
    def operand_reads(self) -> tuple[Registers, ...]:
        return (self.a, self.b, self.c)

    def render_op(self) -> str:
        return (
            f"mad.{self.mode.value}.{self.dtype.value} {self.dst.render()}, "
            f"{self.a.render()}, {self.b.render()}, {self.c.render()};"
        )
