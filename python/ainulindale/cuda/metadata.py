from dataclasses import dataclass

from ainulindale.arch import Arch


@dataclass
class Metadata:
    target: Arch
    version: str = "9.4"
    address_size: int = 64

    def __post_init__(self) -> None:
        if self.address_size not in (32, 64):
            raise ValueError(
                f"address_size must be 32 or 64, got {self.address_size!r}"
            )

    def render(self) -> str:
        return (
            f".version {self.version}\n"
            f".target {self.target.kind.value}_{self.target.version}\n"
            f".address_size {self.address_size}\n"
        )
