from dataclasses import dataclass
from enum import Enum


@dataclass
class Arch:
    class Kind(Enum):
        SM = "sm"

    kind: Kind
    version: int
