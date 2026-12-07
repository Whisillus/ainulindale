from dataclasses import dataclass

from ainulindale.arch import Arch
from ainulindale.cuda.instructions.base import Instruction
from ainulindale.cuda.instructions.common import DataType, StateSpace
from ainulindale.cuda.registers import Registers, RegisterType


@dataclass
class St(Instruction):
    arch: Arch
    space: StateSpace
    dtype: DataType
    addr: Registers
    value: Registers

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.arch.kind is not Arch.Kind.SM:
            raise ValueError(f"St requires an SM target, got {self.arch.kind!r}")
        if self.space is not StateSpace.GLOBAL:
            raise ValueError(f"St does not support state space {self.space!r}")
        if not isinstance(self.dtype, DataType):
            raise TypeError(
                f"St dtype must be DataType, got {type(self.dtype).__name__}"
            )
        if self.addr.type is not RegisterType.B64 or len(self.addr) != 1:
            raise ValueError("St.global requires a single B64 address register")
        expected_reg = self.dtype.register_type
        if self.value.type is not expected_reg or len(self.value) != 1:
            raise ValueError(
                f"St.{self.space.value}.{self.dtype.value} requires a single "
                f"{expected_reg.name} value register"
            )

    @property
    def writes(self) -> tuple[Registers, ...]:
        return ()

    @property
    def operand_reads(self) -> tuple[Registers, ...]:
        return (self.addr, self.value)

    def render_op(self) -> str:
        return (
            f"st.{self.space.value}.{self.dtype.value} "
            f"[{self.addr.render()}], {self.value.render()};"
        )
