from dataclasses import dataclass
from enum import Enum
from typing import ClassVar

from ainulindale.arch import Arch
from ainulindale.cuda.instructions.base import Instruction
from ainulindale.cuda.instructions.common import DataType
from ainulindale.cuda.registers import Registers, RegisterType


class MulMode(Enum):
    WIDE = "wide"


@dataclass
class Mul(Instruction):
    supported_dtypes: ClassVar[dict[MulMode, frozenset[DataType]]] = {
        MulMode.WIDE: frozenset({DataType.U32, DataType.S32}),
    }

    arch: Arch
    mode: MulMode
    dtype: DataType
    dst: Registers
    lhs: Registers
    rhs: Registers | int

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.arch.kind is not Arch.Kind.SM:
            raise ValueError(f"Mul requires an SM target, got {self.arch.kind!r}")
        if self.mode not in self.supported_dtypes:
            raise ValueError(f"Mul does not support mode {self.mode!r}")
        if self.dtype not in self.supported_dtypes[self.mode]:
            raise ValueError(
                f"Mul.{self.mode.value} does not support dtype {self.dtype!r}"
            )
        if self.dst.type is not RegisterType.B64 or len(self.dst) != 1:
            raise ValueError("Mul.wide requires a single B64 destination register")
        if self.lhs.type is not RegisterType.B32 or len(self.lhs) != 1:
            raise ValueError("Mul.wide requires a single B32 lhs register")
        if isinstance(self.rhs, Registers):
            if self.rhs.type is not RegisterType.B32 or len(self.rhs) != 1:
                raise ValueError("Mul.wide requires a single B32 rhs register")
        elif isinstance(self.rhs, bool) or not isinstance(self.rhs, int):
            raise TypeError(
                f"Mul rhs must be Registers or int, got {type(self.rhs).__name__}"
            )
        elif self.dtype is DataType.U32 and not 0 <= self.rhs <= 0xFFFFFFFF:
            raise ValueError(
                f"Mul.wide.u32 immediate rhs must fit u32, got {self.rhs!r}"
            )
        elif self.dtype is DataType.S32 and not -(1 << 31) <= self.rhs < (1 << 31):
            raise ValueError(
                f"Mul.wide.s32 immediate rhs must fit s32, got {self.rhs!r}"
            )

    @property
    def writes(self) -> tuple[Registers, ...]:
        return (self.dst,)

    @property
    def operand_reads(self) -> tuple[Registers, ...]:
        if isinstance(self.rhs, Registers):
            return (self.lhs, self.rhs)
        return (self.lhs,)

    def render_op(self) -> str:
        rhs = self.rhs.render() if isinstance(self.rhs, Registers) else str(self.rhs)
        return (
            f"mul.{self.mode.value}.{self.dtype.value} "
            f"{self.dst.render()}, {self.lhs.render()}, {rhs};"
        )
