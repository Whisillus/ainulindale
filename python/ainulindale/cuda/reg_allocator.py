from dataclasses import dataclass
from enum import Enum
from typing import ClassVar


class RegisterType(Enum):
    PRED = "pred"
    B32 = "b32"
    B64 = "b64"


@dataclass
class RegisterCountDeclaration:
    prefixes: ClassVar[dict[RegisterType, str]] = {
        RegisterType.PRED: "p",
        RegisterType.B32: "r",
        RegisterType.B64: "rd",
    }

    type: RegisterType
    count: int

    def render(self) -> str:
        return f".reg .{self.type.value} %{self.prefixes[self.type]}<{self.count}>;\n"


class RegisterAllocator:
    def __init__(self) -> None:
        self._declarations = {
            reg_type: RegisterCountDeclaration(type=reg_type, count=0)
            for reg_type in RegisterType
        }

    def alloc(self, reg_type: RegisterType, count: int) -> None:
        self._declarations[reg_type].count = count

    def render(self) -> str:
        return "".join(
            declaration.render()
            for declaration in self._declarations.values()
            if declaration.count
        )
