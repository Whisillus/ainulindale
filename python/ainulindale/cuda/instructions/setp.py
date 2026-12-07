from dataclasses import dataclass
from typing import ClassVar

from ainulindale.arch import Arch
from ainulindale.cuda.instructions.base import Instruction
from ainulindale.cuda.instructions.common import CompareOp, DataType
from ainulindale.cuda.registers import Registers, RegisterType


@dataclass
class Setp(Instruction):
    bitwise_dtypes: ClassVar[frozenset[DataType]] = frozenset(
        {DataType.B32, DataType.B64}
    )
    bitwise_cmps: ClassVar[frozenset[CompareOp]] = frozenset(
        {CompareOp.EQ, CompareOp.NE}
    )

    arch: Arch
    cmp: CompareOp
    dtype: DataType
    dst: Registers
    lhs: Registers
    rhs: Registers

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.arch.kind is not Arch.Kind.SM:
            raise ValueError(f"Setp requires an SM target, got {self.arch.kind!r}")
        if not isinstance(self.cmp, CompareOp):
            raise TypeError(
                f"Setp cmp must be CompareOp, got {type(self.cmp).__name__}"
            )
        if not isinstance(self.dtype, DataType):
            raise TypeError(
                f"Setp dtype must be DataType, got {type(self.dtype).__name__}"
            )
        if self.dtype in self.bitwise_dtypes and self.cmp not in self.bitwise_cmps:
            raise ValueError(
                f"Setp.{self.dtype.value} only supports eq/ne, got {self.cmp!r}"
            )
        if self.dst.type is not RegisterType.PRED or len(self.dst) != 1:
            raise ValueError("Setp requires a single PRED destination register")
        expected_reg = self.dtype.register_type
        if any(
            registers.type is not expected_reg or len(registers) != 1
            for registers in (self.lhs, self.rhs)
        ):
            raise ValueError(
                f"Setp.{self.cmp.value}.{self.dtype.value} requires single "
                f"{expected_reg.name} source registers"
            )

    @property
    def writes(self) -> tuple[Registers, ...]:
        return (self.dst,)

    @property
    def operand_reads(self) -> tuple[Registers, ...]:
        return (self.lhs, self.rhs)

    def render_op(self) -> str:
        return (
            f"setp.{self.cmp.value}.{self.dtype.value} "
            f"{self.dst.render()}, {self.lhs.render()}, {self.rhs.render()};"
        )
