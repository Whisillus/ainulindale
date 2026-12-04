from ainulindale.cuda.registers import (
    RegisterCountDeclaration,
    Registers,
    RegisterType,
)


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
