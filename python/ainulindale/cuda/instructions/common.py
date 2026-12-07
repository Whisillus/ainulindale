from enum import Enum

from ainulindale.cuda.registers import RegisterType


class DataType(Enum):
    B32 = "b32"
    B64 = "b64"
    U32 = "u32"
    U64 = "u64"
    S32 = "s32"
    S64 = "s64"
    F32 = "f32"

    @property
    def register_type(self) -> RegisterType:
        if self in (DataType.B32, DataType.U32, DataType.S32, DataType.F32):
            return RegisterType.B32
        return RegisterType.B64


class StateSpace(Enum):
    PARAM = "param"
    GLOBAL = "global"


class CompareOp(Enum):
    EQ = "eq"
    NE = "ne"
    LT = "lt"
    LE = "le"
    GT = "gt"
    GE = "ge"


class SpecialRegister(Enum):
    CTAID_X = "%ctaid.x"
    NTID_X = "%ntid.x"
    TID_X = "%tid.x"
