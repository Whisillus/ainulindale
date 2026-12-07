from dataclasses import dataclass

from ainulindale.arch import Arch
from ainulindale.cuda.instructions.add import Add
from ainulindale.cuda.instructions.common import DataType
from ainulindale.cuda.patterns.base import Pattern
from ainulindale.cuda.registers import Registers


@dataclass
class AddBatch(Pattern):
    arch: Arch
    dtype: DataType
    dst: Registers
    lhs: Registers
    rhs: Registers

    def __post_init__(self) -> None:
        if self.arch.kind is not Arch.Kind.SM:
            raise ValueError(
                f"AddBatch requires an SM target, got {self.arch.kind!r}"
            )
        if self.dtype not in Add.supported_dtypes:
            raise ValueError(f"AddBatch does not support dtype {self.dtype!r}")
        expected_reg = self.dtype.register_type
        if any(
            registers.type is not expected_reg
            for registers in (self.dst, self.lhs, self.rhs)
        ):
            raise ValueError(
                f"AddBatch.{self.dtype.value} requires {expected_reg.name} registers"
            )
        if not self.dst or not (len(self.dst) == len(self.lhs) == len(self.rhs)):
            raise ValueError(
                "AddBatch requires non-empty equal register counts, got "
                f"dst={len(self.dst)}, lhs={len(self.lhs)}, rhs={len(self.rhs)}"
            )

    def expand(self) -> tuple[Add, ...]:
        return tuple(
            Add(self.arch, self.dtype, dst, lhs, rhs)
            for dst, lhs, rhs in zip(self.dst, self.lhs, self.rhs)
        )
