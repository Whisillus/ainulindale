from dataclasses import dataclass
from typing import ClassVar

from ainulindale.arch import Arch
from ainulindale.cuda.instructions.base import Instruction
from ainulindale.cuda.instructions.common import DataType, StateSpace
from ainulindale.cuda.registers import Registers


@dataclass
class Cvta(Instruction):
    supported_dtypes: ClassVar[frozenset[DataType]] = frozenset(
        {DataType.U32, DataType.U64}
    )

    arch: Arch
    space: StateSpace
    dtype: DataType
    dst: Registers
    src: Registers
    to: bool = False

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.arch.kind is not Arch.Kind.SM:
            raise ValueError(f"Cvta requires an SM target, got {self.arch.kind!r}")
        if self.space is not StateSpace.GLOBAL:
            raise ValueError(f"Cvta does not support state space {self.space!r}")
        if self.dtype not in self.supported_dtypes:
            raise ValueError(f"Cvta does not support dtype {self.dtype!r}")
        expected_reg = self.dtype.register_type
        if any(
            registers.type is not expected_reg for registers in (self.dst, self.src)
        ):
            raise ValueError(
                f"Cvta.{self.dtype.value} requires {expected_reg.name} registers"
            )
        if any(len(registers) != 1 for registers in (self.dst, self.src)):
            raise ValueError(
                "Cvta requires single-register operands, got "
                f"dst={len(self.dst)}, src={len(self.src)}"
            )

    @property
    def writes(self) -> tuple[Registers, ...]:
        return (self.dst,)

    @property
    def operand_reads(self) -> tuple[Registers, ...]:
        return (self.src,)

    def render_op(self) -> str:
        direction = ".to" if self.to else ""
        return (
            f"cvta{direction}.{self.space.value}.{self.dtype.value} "
            f"{self.dst.render()}, {self.src.render()};"
        )
