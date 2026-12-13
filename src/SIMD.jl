module SIMD

using Base: @propagate_inbounds
using Core: LLVMPtr

export Vec, vload, vloada, vloadnt, vloadx, vstore, vstorea, vstorent, vstorec,
       vgather, vgathera, vscatter, vscattera, shufflevector, vifelse, valloc,
       VecRange, bitmask, prefix_mask, vload_prefix, vstore_prefix

const VE         = Base.VecElement
const LVec{N, T} = NTuple{N, VE{T}}
const AnyPtr{T}  = Union{Ptr{T}, LLVMPtr{T}}

const IntTypes      = Union{Int8, Int16, Int32, Int64} # Int128 and UInt128 does not get passed as LLVM vectors
const BIntTypes     = Union{IntTypes, Bool}
const UIntTypes     = Union{UInt8, UInt16, UInt32, UInt64}
const IntegerTypes  = Union{IntTypes, UIntTypes}
const BIntegerTypes = Union{IntegerTypes, Bool}
# `Core.BFloat16` (Julia ≥ 1.11) is passed to LLVM as `bfloat`, but not every LLVM target
# can generate code for vectors of it:
# - x86_64: LLVM 16 (Julia 1.11) fails to select vector loads ("Cannot select"); LLVM 18
#   (Julia 1.12) works.
# - aarch64: LLVM 18 (Julia 1.12) fails to select vector arithmetic; LLVM 20 (Julia 1.13)
#   works. (BFloat16s.jl uses `Core.BFloat16` from LLVM 19 on.)
# - i686 and other architectures: not supported (BFloat16s.jl does not use `Core.BFloat16`
#   there either; on i686 `bfloat` is miscompiled).
const SUPPORTS_BFLOAT16 = isdefined(Core, :BFloat16) &&
    ((Sys.ARCH === :x86_64 && Base.libllvm_version >= v"18") ||
     (Sys.ARCH === :aarch64 && Base.libllvm_version >= v"19"))
@static if SUPPORTS_BFLOAT16
    const BFloat16 = Core.BFloat16
    const FloatingTypes = Union{Float16, BFloat16, Float32, Float64}
else
    const FloatingTypes = Union{Float16, Float32, Float64}
end
const ScalarTypes   = Union{IntegerTypes, FloatingTypes}
const BScalarTypes  = Union{BIntegerTypes, FloatingTypes}
const PtrTypes      = Union{Ptr, LLVMPtr}
const VecTypes      = Union{BScalarTypes, PtrTypes}
include("LLVM_intrinsics.jl")
include("simdvec.jl")
include("arrayops.jl")
include("precompile.jl")

end
