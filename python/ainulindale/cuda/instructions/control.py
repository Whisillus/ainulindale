from dataclasses import dataclass

from ainulindale.arch import Arch
from ainulindale.cuda.instructions.base import Instruction
from ainulindale.cuda.registers import Registers


@dataclass
class Bra(Instruction):
    arch: Arch
    target: str

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.arch.kind is not Arch.Kind.SM:
            raise ValueError(f"Bra requires an SM target, got {self.arch.kind!r}")
        if not self.target:
            raise ValueError("Bra requires a non-empty target label")

    @property
    def writes(self) -> tuple[Registers, ...]:
        return ()

    @property
    def operand_reads(self) -> tuple[Registers, ...]:
        return ()

    def render_op(self) -> str:
        return f"bra {self.target};"


@dataclass
class Ret(Instruction):
    arch: Arch

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.arch.kind is not Arch.Kind.SM:
            raise ValueError(f"Ret requires an SM target, got {self.arch.kind!r}")

    @property
    def writes(self) -> tuple[Registers, ...]:
        return ()

    @property
    def operand_reads(self) -> tuple[Registers, ...]:
        return ()

    def render_op(self) -> str:
        return "ret;"
