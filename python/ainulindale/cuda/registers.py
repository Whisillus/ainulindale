from dataclasses import dataclass
from enum import Enum
from typing import ClassVar, Iterator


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


@dataclass
class Registers:
    type: RegisterType
    indices: list[int]

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int) -> str:
        if not 0 <= index < len(self):
            raise IndexError(
                f"register index must be in [0, {len(self)}), got {index!r}"
            )
        return f"%{RegisterCountDeclaration.prefixes[self.type]}{self.indices[index]}"

    def __iter__(self) -> Iterator[str]:
        for index in range(len(self)):
            yield self[index]
