from dataclasses import dataclass

from ainulindale.arch import Arch
from ainulindale.cuda.instructions.base import Instruction
from ainulindale.cuda.instructions.common import DataType, StateSpace
from ainulindale.cuda.registers import Registers, RegisterType


@dataclass
class Ld(Instruction):
    arch: Arch
    space: StateSpace
    dtype: DataType
    dst: Registers
    src: Registers | str

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.arch.kind is not Arch.Kind.SM:
            raise ValueError(f"Ld requires an SM target, got {self.arch.kind!r}")
        if not isinstance(self.space, StateSpace):
            raise TypeError(
                f"Ld space must be StateSpace, got {type(self.space).__name__}"
            )
        if not isinstance(self.dtype, DataType):
            raise TypeError(
                f"Ld dtype must be DataType, got {type(self.dtype).__name__}"
            )
        expected_reg = self.dtype.register_type
        if self.dst.type is not expected_reg or len(self.dst) != 1:
            raise ValueError(
                f"Ld.{self.space.value}.{self.dtype.value} requires a single "
                f"{expected_reg.name} destination register"
            )
        if self.space is StateSpace.PARAM:
            if not isinstance(self.src, str) or not self.src:
                raise ValueError("Ld.param requires a non-empty parameter name")
        elif self.space is StateSpace.GLOBAL:
            if (
                not isinstance(self.src, Registers)
                or self.src.type is not RegisterType.B64
                or len(self.src) != 1
            ):
                raise ValueError("Ld.global requires a single B64 address register")

    @property
    def writes(self) -> tuple[Registers, ...]:
        return (self.dst,)

    @property
    def operand_reads(self) -> tuple[Registers | str, ...]:
        return (self.src,)

    def render_op(self) -> str:
        src = self.src.render() if isinstance(self.src, Registers) else self.src
        return f"ld.{self.space.value}.{self.dtype.value} {self.dst.render()}, [{src}];"
