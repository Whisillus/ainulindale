from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import ClassVar, Iterator


class RegisterType(Enum):
    PRED = "pred"
    B16 = "b16"
    B32 = "b32"
    B64 = "b64"

    @property
    def bit_width(self) -> int | None:
        if self is RegisterType.B16:
            return 16
        if self is RegisterType.B32:
            return 32
        if self is RegisterType.B64:
            return 64
        return None


@dataclass
class RegisterCountDeclaration:
    prefixes: ClassVar[dict[RegisterType, str]] = {
        RegisterType.PRED: "p",
        RegisterType.B16: "rs",
        RegisterType.B32: "r",
        RegisterType.B64: "rd",
    }

    type: RegisterType
    count: int

    def render(self) -> str:
        return f".reg .{self.type.value} %{self.prefixes[self.type]}<{self.count}>;\n"


@dataclass
class Registers:
    type: RegisterType
    indices: list[int]

    def __post_init__(self) -> None:
        if any(index < 0 for index in self.indices):
            raise ValueError(
                f"register indices must be non-negative, got {self.indices!r}"
            )

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int) -> Registers:
        if not 0 <= index < len(self):
            raise IndexError(
                f"register index must be in [0, {len(self)}), got {index!r}"
            )
        return Registers(type=self.type, indices=[self.indices[index]])

    def __iter__(self) -> Iterator[Registers]:
        for index in range(len(self)):
            yield self[index]

    def render(self) -> str:
        if len(self) != 1:
            raise ValueError(
                f"render() requires a single register, got {len(self)} registers"
            )
        return f"%{RegisterCountDeclaration.prefixes[self.type]}{self.indices[0]}"

    def __str__(self) -> str:
        return self.render()


class RegisterAllocator:
    def __init__(self) -> None:
        self._declarations = {
            reg_type: RegisterCountDeclaration(type=reg_type, count=0)
            for reg_type in RegisterType
        }

    def alloc(self, reg_type: RegisterType, count: int) -> Registers:
        if count <= 0:
            raise ValueError(f"register count must be positive, got {count!r}")
        declaration = self._declarations[reg_type]
        start = declaration.count
        registers = Registers(type=reg_type, indices=list(range(start, start + count)))
        declaration.count += count
        return registers

    def render(self) -> str:
        return "".join(
            declaration.render()
            for declaration in self._declarations.values()
            if declaration.count
        )
