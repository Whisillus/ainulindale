from enum import Enum

from ainulindale.cuda.registers import RegisterType


class DataType(Enum):
    PRED = "pred"
    B8 = "b8"
    B16 = "b16"
    B32 = "b32"
    B64 = "b64"
    U8 = "u8"
    U16 = "u16"
    U32 = "u32"
    U64 = "u64"
    S8 = "s8"
    S16 = "s16"
    S32 = "s32"
    S64 = "s64"
    F32 = "f32"
    F64 = "f64"
    F32X2 = "f32x2"
    U16X2 = "u16x2"
    S16X2 = "s16x2"
    U8X4 = "u8x4"
    S8X4 = "s8x4"

    @property
    def bit_width(self) -> int | None:
        if self in (DataType.B8, DataType.U8, DataType.S8):
            return 8
        if self in (DataType.B16, DataType.U16, DataType.S16):
            return 16
        if self in (
            DataType.B32,
            DataType.U32,
            DataType.S32,
            DataType.F32,
            DataType.U16X2,
            DataType.S16X2,
            DataType.U8X4,
            DataType.S8X4,
        ):
            return 32
        if self in (
            DataType.B64,
            DataType.U64,
            DataType.S64,
            DataType.F64,
            DataType.F32X2,
        ):
            return 64
        return None

    @property
    def register_type(self) -> RegisterType:
        if self is DataType.PRED:
            return RegisterType.PRED
        if self.bit_width == 16:
            return RegisterType.B16
        if self.bit_width == 32:
            return RegisterType.B32
        if self.bit_width == 64:
            return RegisterType.B64
        raise ValueError(
            f"{self!r} has no exact register type; use bit_width for relaxed width checks"
        )


class StateSpace(Enum):
    CONST = "const"
    GLOBAL = "global"
    LOCAL = "local"
    PARAM = "param"
    PARAM_ENTRY = "param::entry"
    PARAM_FUNC = "param::func"
    SHARED = "shared"
    SHARED_CTA = "shared::cta"
    SHARED_CLUSTER = "shared::cluster"


class RoundingMode(Enum):
    RN = "rn"
    RZ = "rz"
    RM = "rm"
    RP = "rp"


class VectorWidth(Enum):
    V2 = "v2"
    V4 = "v4"

    @property
    def count(self) -> int:
        return 2 if self is VectorWidth.V2 else 4


class CompareOp(Enum):
    EQ = "eq"
    NE = "ne"
    LT = "lt"
    LE = "le"
    GT = "gt"
    GE = "ge"
    LO = "lo"
    LS = "ls"
    HI = "hi"
    HS = "hs"
    EQU = "equ"
    NEU = "neu"
    LTU = "ltu"
    LEU = "leu"
    GTU = "gtu"
    GEU = "geu"
    NUM = "num"
    NAN = "nan"


class BoolOp(Enum):
    AND = "and"
    OR = "or"
    XOR = "xor"


class SpecialRegister(Enum):
    TID_X = "%tid.x"
    TID_Y = "%tid.y"
    TID_Z = "%tid.z"
    NTID_X = "%ntid.x"
    NTID_Y = "%ntid.y"
    NTID_Z = "%ntid.z"
    CTAID_X = "%ctaid.x"
    CTAID_Y = "%ctaid.y"
    CTAID_Z = "%ctaid.z"
    NCTAID_X = "%nctaid.x"
    NCTAID_Y = "%nctaid.y"
    NCTAID_Z = "%nctaid.z"
    LANEID = "%laneid"
    WARPID = "%warpid"
    NWARPID = "%nwarpid"
