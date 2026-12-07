from dataclasses import dataclass

from ainulindale.arch import Arch
from ainulindale.cuda.instructions.base import Instruction
from ainulindale.cuda.registers import Registers, RegisterType


@dataclass
class Bra(Instruction):
    arch: Arch
    target: str
    predicate: Registers | None = None
    negate: bool = False

    def __post_init__(self) -> None:
        if self.arch.kind is not Arch.Kind.SM:
            raise ValueError(f"Bra requires an SM target, got {self.arch.kind!r}")
        if not self.target:
            raise ValueError("Bra requires a non-empty target label")
        if self.predicate is None:
            if self.negate:
                raise ValueError("Bra negate requires a predicate register")
        elif self.predicate.type is not RegisterType.PRED or len(self.predicate) != 1:
            raise ValueError("Bra predicate must be a single PRED register")

    @property
    def writes(self) -> tuple[Registers, ...]:
        return ()

    @property
    def reads(self) -> tuple[Registers, ...]:
        if self.predicate is None:
            return ()
        return (self.predicate,)

    def render(self) -> str:
        if self.predicate is None:
            return f"bra {self.target};"
        prefix = "!" if self.negate else ""
        return f"@{prefix}{self.predicate.render()} bra {self.target};"


@dataclass
class Ret(Instruction):
    arch: Arch

    def __post_init__(self) -> None:
        if self.arch.kind is not Arch.Kind.SM:
            raise ValueError(f"Ret requires an SM target, got {self.arch.kind!r}")

    @property
    def writes(self) -> tuple[Registers, ...]:
        return ()

    @property
    def reads(self) -> tuple[Registers, ...]:
        return ()

    def render(self) -> str:
        return "ret;"
