from dataclasses import dataclass
from typing import ClassVar

from ainulindale.arch import Arch
from ainulindale.cuda.instructions.base import Instruction
from ainulindale.cuda.instructions.common import DataType
from ainulindale.cuda.registers import Registers


@dataclass
class Add(Instruction):
    supported_dtypes: ClassVar[frozenset[DataType]] = frozenset(
        {DataType.S32, DataType.U32, DataType.S64, DataType.U64, DataType.F32}
    )

    arch: Arch
    dtype: DataType
    dst: Registers
    lhs: Registers
    rhs: Registers

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.arch.kind is not Arch.Kind.SM:
            raise ValueError(f"Add requires an SM target, got {self.arch.kind!r}")
        if self.dtype not in self.supported_dtypes:
            raise ValueError(f"Add does not support dtype {self.dtype!r}")
        expected_reg = self.dtype.register_type
        if any(
            registers.type is not expected_reg
            for registers in (self.dst, self.lhs, self.rhs)
        ):
            raise ValueError(
                f"Add.{self.dtype.value} requires {expected_reg.name} registers"
            )
        if any(len(registers) != 1 for registers in (self.dst, self.lhs, self.rhs)):
            raise ValueError(
                "Add requires single-register operands, got "
                f"dst={len(self.dst)}, lhs={len(self.lhs)}, rhs={len(self.rhs)}"
            )

    @property
    def writes(self) -> tuple[Registers, ...]:
        return (self.dst,)

    @property
    def operand_reads(self) -> tuple[Registers, ...]:
        return (self.lhs, self.rhs)

    def render_op(self) -> str:
        return (
            f"add.{self.dtype.value} "
            f"{self.dst.render()}, {self.lhs.render()}, {self.rhs.render()};"
        )
