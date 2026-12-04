from dataclasses import dataclass
from enum import Enum


class ParameterType(Enum):
    U32 = "u32"
    U64 = "u64"


@dataclass
class ParameterDeclaration:
    name: str
    type: ParameterType
    pointer: bool = False
    alignment: int | None = None

    def render(self) -> str:
        declaration = f".param .{self.type.value}"
        if self.pointer:
            declaration += " .ptr"
        if self.alignment is not None:
            declaration += f" .align {self.alignment}"
        return f"{declaration} {self.name}"


@dataclass
class KernelSignature:
    name: str
    parameters: list[ParameterDeclaration]

    def render(self) -> str:
        parameters = ",\n".join(
            f"    {parameter.render()}" for parameter in self.parameters
        )
        if parameters:
            parameters += "\n"
        return f".visible .entry {self.name}(\n{parameters})\n"
