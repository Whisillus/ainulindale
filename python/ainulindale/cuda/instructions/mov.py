from dataclasses import dataclass

from ainulindale.arch import Arch
from ainulindale.cuda.instructions.base import Instruction
from ainulindale.cuda.instructions.common import DataType, SpecialRegister
from ainulindale.cuda.registers import Registers


@dataclass
class Mov(Instruction):
    arch: Arch
    dtype: DataType
    dst: Registers
    src: Registers | SpecialRegister

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.arch.kind is not Arch.Kind.SM:
            raise ValueError(f"Mov requires an SM target, got {self.arch.kind!r}")
        if not isinstance(self.dtype, DataType):
            raise TypeError(
                f"Mov dtype must be DataType, got {type(self.dtype).__name__}"
            )
        expected_reg = self.dtype.register_type
        if self.dst.type is not expected_reg or len(self.dst) != 1:
            raise ValueError(
                f"Mov.{self.dtype.value} requires a single {expected_reg.name} destination register"
            )
        if isinstance(self.src, SpecialRegister):
            if self.dtype is not DataType.U32:
                raise ValueError(
                    f"Mov from {self.src.value} requires DataType.U32, got {self.dtype!r}"
                )
        elif isinstance(self.src, Registers):
            if self.src.type is not expected_reg or len(self.src) != 1:
                raise ValueError(
                    f"Mov.{self.dtype.value} requires a single {expected_reg.name} source register"
                )
        else:
            raise TypeError(
                "Mov src must be Registers or SpecialRegister, "
                f"got {type(self.src).__name__}"
            )

    @property
    def writes(self) -> tuple[Registers, ...]:
        return (self.dst,)

    @property
    def operand_reads(self) -> tuple[Registers | str, ...]:
        if isinstance(self.src, SpecialRegister):
            return (self.src.value,)
        return (self.src,)

    def render_op(self) -> str:
        src = (
            self.src.value
            if isinstance(self.src, SpecialRegister)
            else self.src.render()
        )
        return f"mov.{self.dtype.value} {self.dst.render()}, {src};"
