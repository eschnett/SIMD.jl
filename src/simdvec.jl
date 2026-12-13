struct Vec{N, T<:VecTypes}
    data::LVec{N, T}
end

# Constructors
@inline Vec(v::NTuple{N, T}) where {N, T<:VecTypes} = Vec(VE.(v))
@inline Vec(v::Vararg{T, N}) where {N, T<:VecTypes} = Vec(v)
@inline Vec(v::Vec) = v
# Numbers defines this and it is needed in power_by_squaring...
Base.copy(v::Vec) = v

# No throwing versions of convert
@inline _unsafe_convert(::Type{T}, v) where {T <: IntegerTypes} = v % T
@inline _unsafe_convert(::Type{T}, v) where {T <: VecTypes} = convert(T, v)
@inline constantvector(v::T1, ::Type{Vec{N, T2}}) where {N, T1, T2} =
    Vec(Intrinsics.constantvector(_unsafe_convert(T2, v), Intrinsics.LVec{N, T2}))

@inline Vec{N, T}(v::Vec{N, T}) where {N, T<:VecTypes} = v
@inline Vec{N, T}(v::Vec{N, T}) where {N, T<:FloatingTypes} = v
@inline Vec{N, T1}(v::T2) where {N, T1<:VecTypes, T2<:VecTypes} = constantvector(v, Vec{N, T1})
@inline Vec{N, T1}(v::Vec{N, T2}) where {N, T1<:Union{IntegerTypes, Ptr}, T2<:Union{IntegerTypes, Ptr}} =
    convert(Vec{N, T1}, v)

# Promotion: a scalar promotes to a vector, and the element types promote as
# for scalars. There is no rule if the promoted element type cannot be stored
# in a `Vec`, or if the vector lengths differ.
@inline _promote_vec(::Val{N}, ::Type{T}) where {N, T} = T <: VecTypes ? Vec{N, T} : Union{}
Base.promote_rule(::Type{Vec{N, T1}}, ::Type{T2}) where {N, T1, T2<:BScalarTypes} =
    _promote_vec(Val(N), promote_type(T1, T2))
Base.promote_rule(::Type{Vec{N, T1}}, ::Type{Vec{N, T2}}) where {N, T1, T2} =
    _promote_vec(Val(N), promote_type(T1, T2))

# Converting a scalar converts it to the element type, which may throw an
# `InexactError`, and broadcasts it
@inline Base.convert(::Type{Vec{N,T}}, x::BScalarTypes) where {N,T} = Vec{N,T}(convert(T, x))
@inline Base.convert(::Type{Vec{N,T}}, v::Vec{N,T}) where {N,T} = v
@inline function Base.convert(::Type{Vec{N, T1}}, v::Vec{N, T2}) where {T1, T2, N}
    if T1 <: Ptr || T1 <: LLVMPtr
        return Vec(Intrinsics.inttoptr(Intrinsics.LVec{N, T1}, v.data))
    elseif T1 <: BIntegerTypes
        if T2 <: Ptr || T2 <: LLVMPtr
            return Vec(Intrinsics.ptrtoint(Intrinsics.LVec{N, T1}, v.data))
        elseif T2 <: BIntegerTypes
            if sizeof(T1) < sizeof(T2)
                return Vec(Intrinsics.trunc(Intrinsics.LVec{N, T1}, v.data))
            elseif sizeof(T1) == sizeof(T2)
                return Vec(Intrinsics.bitcast(Intrinsics.LVec{N, T1}, v.data))
            else
                if T2 <: Union{UIntTypes, Bool}
                    return Vec(Intrinsics.zext(Intrinsics.LVec{N, T1}, v.data))
                else
                    return Vec(Intrinsics.sext(Intrinsics.LVec{N, T1}, v.data))
                end
            end
        elseif T2 <: FloatingTypes
            if T1 <: Union{UIntTypes, Bool}
                return Vec(Intrinsics.fptoui(Intrinsics.LVec{N, T1}, v.data))
            elseif T1 <: IntTypes
                return Vec(Intrinsics.fptosi(Intrinsics.LVec{N, T1}, v.data))
            end
        end
    elseif T1 <: FloatingTypes
        if T2 <: Union{UIntTypes, Bool}
            return Vec(Intrinsics.uitofp(Intrinsics.LVec{N, T1}, v.data))
        elseif T2 <: IntTypes
            return Vec(Intrinsics.sitofp(Intrinsics.LVec{N, T1}, v.data))
        elseif T2 <: FloatingTypes
            if sizeof(T1) < sizeof(T2)
                return Vec(Intrinsics.fptrunc(Intrinsics.LVec{N, T1}, v.data))
            elseif sizeof(T1) == sizeof(T2)
                # Float16 <-> BFloat16: Float32 represents both exactly
                vf = Intrinsics.fpext(Intrinsics.LVec{N, Float32}, v.data)
                return Vec(Intrinsics.fptrunc(Intrinsics.LVec{N, T1}, vf))
            else
                return Vec(Intrinsics.fpext(Intrinsics.LVec{N, T1}, v.data))
            end
        end
    end
    _unreachable()
end
@noinline _unreachable() = error("unreachable")

Base.Tuple(v::Vec) = map(i -> i.value, v.data)
Base.NTuple{N, T}(v::Vec{N}) where {T, N} = map(i -> convert(T, i.value), v.data)

Base.eltype(::Type{Vec{N,T}}) where {N,T} = T
Base.ndims( ::Type{Vec{N,T}}) where {N,T} = 1
Base.length(::Type{Vec{N,T}}) where {N,T} = N
Base.size(  ::Type{Vec{N,T}}) where {N,T} = (N,)
Base.size(  ::Type{Vec{N,T}}, n::Integer) where {N,T} = n > N ? 1 : (N,)[n]

Base.eltype(V::Vec) = eltype(typeof(V))
Base.ndims(V::Vec) = ndims(typeof(V))
Base.length(V::Vec) = length(typeof(V))
Base.size(V::Vec) = size(typeof(V))
Base.size(V::Vec, n::Integer) = size(typeof(V), n)


function Base.show(io::IO, ::MIME"text/plain", v::Vec{N,T}) where {N,T}
    io = IOContext(io, :typeinfo => eltype(v))
    print(io, "<$N x $T>[")
    join(io, [sprint(show, x.value; context=io) for x in v.data], ", ")
    print(io, "]")
end

function Base.show(io::IO, v::Vec{N,T}) where {N, T}
    show(io, Vec{N,T})
    write(io, "(")
    show(io, Tuple(v))
    write(io, ")")
end

@inline Base.checkbounds(v::Vec, i::IntegerTypes) =
(i < 1 || i > length(v.data)) && Base.throw_boundserror(v, i)

@propagate_inbounds function Base.getindex(v::Vec, i::IntegerTypes)
    @boundscheck checkbounds(v, i)
    return Intrinsics.extractelement(v.data, i-1)
end

@propagate_inbounds function Base.setindex(v::Vec{N,T}, x, i::IntegerTypes) where {N,T}
    @boundscheck checkbounds(v, i)
    Vec(Intrinsics.insertelement(v.data, _unsafe_convert(T, x), i-1))
end

Base.zero(::Type{Vec{N,T}}) where {N, T} = Vec{N,T}(zero(T))
Base.zero(::Vec{N,T}) where {N, T} = zero(Vec{N, T})
Base.one(::Type{Vec{N,T}}) where {N, T} = Vec{N, T}(one(T))
Base.one(::Vec{N,T}) where {N, T} = one(Vec{N, T})

Base.reinterpret(::Type{Vec{N, T}}, v::Vec) where {T, N} = Vec(Intrinsics.bitcast(Intrinsics.LVec{N, T}, v.data))
Base.reinterpret(::Type{Vec{N, T}}, v::ScalarTypes) where {T, N} = Vec(Intrinsics.bitcast(Intrinsics.LVec{N, T}, v))
Base.reinterpret(::Type{T}, v::Vec) where {T} = Intrinsics.bitcast(T, v.data)

bitmask(v::Vec{<:Any,Bool}) = Intrinsics.bitmask(v.data)

const FASTMATH = Intrinsics.FastMathFlags(Intrinsics.FastMath.fast)

###################
# Unary operators #
###################

const UNARY_OPS = [
    (:sqrt           , FloatingTypes , Intrinsics.sqrt)       ,
    (:sin            , FloatingTypes , Intrinsics.sin)        ,
    (:trunc          , FloatingTypes , Intrinsics.trunc)      ,
    (:cos            , FloatingTypes , Intrinsics.cos)        ,
    (:exp            , FloatingTypes , Intrinsics.exp)        ,
    (:exp2           , FloatingTypes , Intrinsics.exp2)       ,
    (:log            , FloatingTypes , Intrinsics.log)        ,
    (:log10          , FloatingTypes , Intrinsics.log10)      ,
    (:log2           , FloatingTypes , Intrinsics.log2)       ,
    (:abs            , FloatingTypes , Intrinsics.fabs)       ,
    (:floor          , FloatingTypes , Intrinsics.floor)      ,
    (:ceil           , FloatingTypes , Intrinsics.ceil)       ,

    (:bswap          , IntegerTypes  , Intrinsics.bswap)      ,
    (:count_ones     , IntegerTypes  , Intrinsics.ctpop)      ,
    (:leading_zeros  , IntegerTypes  , Intrinsics.ctlz)       ,
    (:trailing_zeros , IntegerTypes  , Intrinsics.cttz)       ,
]

if isdefined(Base, :bitreverse)
    push!(UNARY_OPS,
        (:bitreverse   , IntegerTypes  , Intrinsics.bitreverse)
    )
end

for (op, constraint, llvmop) in UNARY_OPS
    @eval @inline (Base.$op)(x::Vec{<:Any, <:$constraint}) =
        Vec($(llvmop)(x.data))
end

# Fix up bswap (see <https://github.com/eschnett/SIMD.jl/issues/122>):
# bswap for 1-byte types is a no-op
Base.bswap(x::Vec{<:Any, <:Union{Int8,UInt8}}) = x

Base.:+(v::Vec{<:Any, <:ScalarTypes}) = v
Base.:-(v::Vec{<:Any, <:IntegerTypes}) = zero(v) - v
Base.:-(v::Vec{<:Any, <:FloatingTypes}) = Vec(Intrinsics.fneg(v.data))
Base.FastMath.sub_fast(v::Vec{<:Any, <:FloatingTypes}) = Vec(Intrinsics.fneg(v.data, FASTMATH))
Base.:~(v::Vec{N, T}) where {N, T<:IntegerTypes} = Vec(Intrinsics.xor(v.data, Vec{N, T}(-1).data))
Base.:~(v::Vec{N, Bool}) where {N} = Vec(Intrinsics.xor(v.data, Vec{N, Bool}(true).data))
Base.abs(v::Vec{N, T}) where {N, T} = Vec(vifelse(v < zero(T), -v, v))
Base.abs2(v::Vec{N, T}) where {N, T} = v*v
Base.:!(v1::Vec{N,Bool}) where {N} = ~v1
Base.inv(v::Vec{N, T}) where {N, T<:FloatingTypes} = one(T) / v

_unsigned(::Type{Float16}) = UInt16
_unsigned(::Type{Float32}) = UInt32
_unsigned(::Type{Float64}) = UInt64
@static if SUPPORTS_BFLOAT16
    _unsigned(::Type{BFloat16}) = UInt16
end

# Floating-point formats. Base does not define these for `Core.BFloat16`.
_significand_bits(::Type{Float16}) = 10
_significand_bits(::Type{Float32}) = 23
_significand_bits(::Type{Float64}) = 52
@static if SUPPORTS_BFLOAT16
    _significand_bits(::Type{BFloat16}) = 7
end
_exponent_bits(::Type{T}) where {T} = 8 * sizeof(T) - 1 - _significand_bits(T)
_exponent_bias(::Type{T}) where {T} = (1 << (_exponent_bits(T) - 1)) - 1
_sign_mask(::Type{T}) where {T} = one(_unsigned(T)) << (8 * sizeof(T) - 1)
_significand_mask(::Type{T}) where {T} = (one(_unsigned(T)) << _significand_bits(T)) - one(_unsigned(T))
_exponent_mask(::Type{T}) where {T} = ~(_sign_mask(T) | _significand_mask(T))

function Base.issubnormal(x::Vec{N, T}) where {N, T<:FloatingTypes}
    y = reinterpret(Vec{N, _unsigned(T)}, x)
    (y & _exponent_mask(T) == 0) & (y & _significand_mask(T) != 0)
end

@inline Base.signbit(x::Vec{N, <:IntegerTypes}) where {N} = x < 0

@inline Base.leading_ones(x::Vec{<:Any, <:IntegerTypes})  = leading_zeros(~(x))
@inline Base.trailing_ones(x::Vec{<:Any, <:IntegerTypes}) = trailing_zeros(~(x))
@inline Base.count_zeros(x::Vec{<:Any, <:IntegerTypes}) = count_ones(~(x))

@inline Base.isnan(v::Vec{<:Any, <:FloatingTypes}) = v != v
@inline Base.isfinite(v::Vec{<:Any, <:FloatingTypes}) = v - v == zero(v)
@inline Base.isinf(v::Vec{<:Any, <:FloatingTypes}) = !isnan(v) & !isfinite(v)
# As in Base, zeros (including -0.0) and NaNs are returned unchanged
@inline Base.sign(v1::Vec{N,T}) where {N,T} =
    vifelse(v1 < zero(Vec{N,T}), -one(Vec{N,T}),
            vifelse(zero(Vec{N,T}) < v1, one(Vec{N,T}), v1))

@inline Base.isnan(v::Vec{N, <:IntegerTypes}) where {N} = zero(Vec{N,Bool})
@inline Base.isfinite(v::Vec{N, <:IntegerTypes}) where {N} = one(Vec{N, Bool})
@inline Base.isinf(v::Vec{N, <:IntegerTypes}) where {N} = zero(Vec{N, Bool})

# Rounding. As in Base, `round` rounds ties to even.
@inline Base.round(v::Vec{<:Any, <:FloatingTypes}) = Vec(Intrinsics.rint(v.data))
@inline Base.round(v::Vec{<:Any, <:FloatingTypes}, ::RoundingMode{:Nearest}) = round(v)
@inline Base.round(v::Vec{<:Any, <:FloatingTypes}, ::RoundingMode{:NearestTiesAway}) =
    Vec(Intrinsics.round(v.data))
@inline Base.round(v::Vec{<:Any, <:FloatingTypes}, ::RoundingMode{:ToZero}) = trunc(v)
@inline Base.round(v::Vec{<:Any, <:FloatingTypes}, ::RoundingMode{:Down}) = floor(v)
@inline Base.round(v::Vec{<:Any, <:FloatingTypes}, ::RoundingMode{:Up}) = ceil(v)

# Conversion to integers. As in Base, `unsafe_trunc` returns arbitrary values for lanes that
# are out of range, and the other functions throw an `InexactError`.
@inline Base.unsafe_trunc(::Type{I}, v::Vec{N, <:FloatingTypes}) where {N, I<:IntegerTypes} =
    convert(Vec{N, I}, v)

# Whether all lanes of `x`, which are integers, infinite or NaN, can be represented as `I`.
# Compare in `Float32` or `Float64`, where the bounds are exact.
@inline function _fits_integer(::Type{I}, x::Vec{N, T}) where {N, I, T}
    F = T === Float64 ? Float64 : Float32
    y = convert(Vec{N, F}, x)
    lo = F(typemin(I))                                         # 0 or -2^(nbits-1)
    hi = ldexp(one(F), 8 * sizeof(I) - (I <: Signed ? 1 : 0))  # typemax(I) + 1
    all((lo <= y) & (y < hi))
end
@noinline _throw_inexact(f::Symbol, ::Type{I}, v) where {I} = throw(InexactError(f, I, v))

@inline function Base.round(::Type{I}, v::Vec{N, <:FloatingTypes}, r::RoundingMode) where {N, I<:IntegerTypes}
    t = round(v, r)
    _fits_integer(I, t) || _throw_inexact(:trunc, I, v)
    unsafe_trunc(I, t)
end
# Julia 1.11 and later define `trunc(T, x)`, `floor(T, x)`, `ceil(T, x)` and `round(T, x)`
# generically as `round(T, x, r)`. Methods for `Vec` would only add to the methods of these
# Base functions, and `floor` would invalidate Base code that calls `floor(Int, x)` with an
# `x` of unknown type (in `precision`).
@static if VERSION < v"1.11"
    @inline Base.trunc(::Type{I}, v::Vec{<:Any, <:FloatingTypes}) where {I<:IntegerTypes} =
        round(I, v, RoundToZero)
    @inline Base.floor(::Type{I}, v::Vec{<:Any, <:FloatingTypes}) where {I<:IntegerTypes} =
        round(I, v, RoundDown)
    @inline Base.ceil(::Type{I}, v::Vec{<:Any, <:FloatingTypes}) where {I<:IntegerTypes} =
        round(I, v, RoundUp)
    @inline Base.round(::Type{I}, v::Vec{<:Any, <:FloatingTypes}) where {I<:IntegerTypes} =
        round(I, v, RoundNearest)
end

# Exponents and significands

# `2^k` for `k` in the range of normal numbers
@inline _pow2(::Type{T}, k::Integer) where {T} =
    reinterpret(T, _unsigned(T)(k + _exponent_bias(T)) << _significand_bits(T))

# Clamp `e` to `-L:L` and convert it to `S`
@inline function _clamp_exponent(::Type{S}, e::Vec{N, E}, L::Int) where {S, N, E}
    if typemax(E) > L
        e = vifelse(E(L) < e, Vec{N, E}(E(L)), e)
        if E <: Signed
            e = vifelse(e < E(-L), Vec{N, E}(E(-L)), e)
        end
    end
    convert(Vec{N, S}, e)
end

# One step of `ldexp`: if `n` is out of the range of normal exponents, multiply `y` by a
# power of 2 that moves it towards that range
@inline function _ldexp_step(y::Vec{N, T}, n::Vec{N, S}) where {N, T, S}
    emax = S(_exponent_bias(T))
    emin = S(1) - emax
    p = S(_significand_bits(T) + 1)
    up = emax < n
    down = n < emin
    y *= vifelse(up, Vec{N, T}(_pow2(T, emax)),
                 vifelse(down, Vec{N, T}(_pow2(T, emin + p)), one(Vec{N, T})))
    n -= vifelse(up, Vec{N, S}(emax), vifelse(down, Vec{N, S}(emin + p), zero(Vec{N, S})))
    y, n
end

# This follows `scalbn` from musl libc: when the result is subnormal, it is rounded only once.
@inline function Base.ldexp(x::Vec{N, T}, e::Vec{N, <:IntegerTypes}) where {N, T<:Union{Float32, Float64}}
    S = _signed(T)
    emax = S(_exponent_bias(T))
    emin = S(1) - emax
    # Exponents larger than this give the same results as this
    n = _clamp_exponent(S, e, 4 * (_exponent_bias(T) + _significand_bits(T) + 1))
    y, n = _ldexp_step(x, n)
    y, n = _ldexp_step(y, n)
    n = vifelse(emax < n, Vec{N, S}(emax), vifelse(n < emin, Vec{N, S}(emin), n))
    y * reinterpret(Vec{N, T}, (n + emax) << Base.unsigned(S(_significand_bits(T))))
end
# For `Float16` and `BFloat16`, `x * 2^e` is exact in `Float32` whenever it can round to a
# nonzero finite number, so converting back rounds only once
@inline Base.ldexp(x::Vec{N, T}, e::Vec{N, <:IntegerTypes}) where {N, T<:FloatingTypes} =
    convert(Vec{N, T}, ldexp(convert(Vec{N, Float32}, x), e))
@inline Base.ldexp(x::Vec{N, <:FloatingTypes}, e::Integer) where {N} =
    ldexp(x, Vec{N, Int32}(Int32(clamp(e, -10000, 10000))))

# The exponent of `x`, without checking for zero, Inf or NaN
@inline function _exponent(x::Vec{N, T}) where {N, T}
    U = _unsigned(T)
    S = _signed(T)
    u = reinterpret(Vec{N, U}, x) & ~_sign_mask(T)
    biased = reinterpret(Vec{N, S}, u >> U(_significand_bits(T)))
    # A subnormal `x` is `u * 2^(1 - bias - significand_bits)`
    lz = reinterpret(Vec{N, S}, leading_zeros(u))
    vifelse(biased == zero(S),
            S(8 * sizeof(T) - _exponent_bias(T) - _significand_bits(T)) - lz,
            biased - S(_exponent_bias(T)))
end
@noinline function _throw_exponent(x::Vec)
    any(x == zero(x)) && throw(DomainError(x, "Cannot be ±0.0."))
    throw(DomainError(x, "Cannot be NaN or Inf."))
end
@inline function Base.exponent(x::Vec{N, T}) where {N, T<:FloatingTypes}
    any((x == zero(x)) | !isfinite(x)) && _throw_exponent(x)
    convert(Vec{N, Int}, _exponent(x))
end

# The significand of `x`, without special cases for zero, Inf or NaN
@inline function _significand(x::Vec{N, T}) where {N, T}
    U = _unsigned(T)
    u = reinterpret(Vec{N, U}, x)
    a = u & ~_sign_mask(T)
    # Shift the leading one of a subnormal `x` into the implicit bit
    shift = leading_zeros(a) - U(_exponent_bits(T))
    a = vifelse(a & _exponent_mask(T) == zero(U), a << shift, a)
    a = (a & _significand_mask(T)) | (U(_exponent_bias(T)) << U(_significand_bits(T)))
    reinterpret(Vec{N, T}, (u & _sign_mask(T)) | a)
end
@inline Base.significand(x::Vec{<:Any, <:FloatingTypes}) =
    vifelse((x == zero(x)) | !isfinite(x), x, _significand(x))

@inline function Base.frexp(x::Vec{N, T}) where {N, T<:FloatingTypes}
    special = (x == zero(x)) | !isfinite(x)
    # Halving the significand is exact
    fr = vifelse(special, x, _significand(x) * Vec{N, T}(_pow2(T, -1)))
    e = vifelse(special, zero(Vec{N, Int}), convert(Vec{N, Int}, _exponent(x)) + 1)
    fr, e
end


####################
# Binary operators #
####################

const BINARY_OPS = [
    (:(Base.:+)        , IntegerTypes  , Intrinsics.add),
    (:(Base.:-)        , IntegerTypes  , Intrinsics.sub),
    (:(Base.:*)        , IntegerTypes  , Intrinsics.mul),
    (:(Base.div)       , UIntTypes     , Intrinsics.udiv),
    (:(Base.div)       , IntTypes      , Intrinsics.sdiv),
    (:(Base.rem)       , UIntTypes     , Intrinsics.urem),
    (:(Base.rem)       , IntTypes      , Intrinsics.srem),

    (:(add_saturate) , IntTypes  , Intrinsics.sadd_sat),
    (:(add_saturate) , UIntTypes , Intrinsics.uadd_sat),
    (:(sub_saturate) , IntTypes  , Intrinsics.ssub_sat),
    (:(sub_saturate) , UIntTypes , Intrinsics.usub_sat),

    (:(Base.:+)        , FloatingTypes , Intrinsics.fadd),
    (:(Base.:-)        , FloatingTypes , Intrinsics.fsub),
    (:(Base.:*)        , FloatingTypes , Intrinsics.fmul),
    (:(Base.:^)        , FloatingTypes , Intrinsics.pow),
    (:(Base.:/)        , FloatingTypes , Intrinsics.fdiv),
    (:(Base.rem)       , FloatingTypes , Intrinsics.frem),
    (:(Base.min)       , FloatingTypes , Intrinsics.minnum),
    (:(Base.max)       , FloatingTypes , Intrinsics.maxnum),
    (:(Base.copysign)  , FloatingTypes , Intrinsics.copysign),
    (:(Base.:~)        , BIntegerTypes , Intrinsics.xor),
    (:(Base.:&)        , BIntegerTypes , Intrinsics.and),
    (:(Base.:|)        , BIntegerTypes , Intrinsics.or),
    (:(Base.:⊻)        , BIntegerTypes , Intrinsics.xor),

    (:(Base.:(==))   , BIntegerTypes  , Intrinsics.icmp_eq),
    (:(Base.:!=)     , BIntegerTypes  , Intrinsics.icmp_ne),
    (:(Base.:>)      , BIntTypes      , Intrinsics.icmp_sgt),
    (:(Base.:>=)     , BIntTypes      , Intrinsics.icmp_sge),
    (:(Base.:<)      , BIntTypes      , Intrinsics.icmp_slt),
    (:(Base.:<=)     , BIntTypes      , Intrinsics.icmp_sle),
    (:(Base.:>)      , UIntTypes      , Intrinsics.icmp_ugt),
    (:(Base.:>=)     , UIntTypes      , Intrinsics.icmp_uge),
    (:(Base.:<)      , UIntTypes      , Intrinsics.icmp_ult),
    (:(Base.:<=)     , UIntTypes      , Intrinsics.icmp_ule),

    # Pointers compare as unsigned addresses, as in Base
    (:(Base.:(==))   , PtrTypes       , Intrinsics.icmp_eq),
    (:(Base.:!=)     , PtrTypes       , Intrinsics.icmp_ne),
    (:(Base.:>)      , PtrTypes       , Intrinsics.icmp_ugt),
    (:(Base.:>=)     , PtrTypes       , Intrinsics.icmp_uge),
    (:(Base.:<)      , PtrTypes       , Intrinsics.icmp_ult),
    (:(Base.:<=)     , PtrTypes       , Intrinsics.icmp_ule),

    (:(Base.:(==))   , FloatingTypes , Intrinsics.fcmp_oeq),
    (:(Base.:!=)     , FloatingTypes , Intrinsics.fcmp_une),
    (:(Base.:>)      , FloatingTypes , Intrinsics.fcmp_ogt),
    (:(Base.:>=)     , FloatingTypes , Intrinsics.fcmp_oge),
    (:(Base.:<)      , FloatingTypes , Intrinsics.fcmp_olt),
    (:(Base.:<=)     , FloatingTypes , Intrinsics.fcmp_ole),
]

function get_fastmath_function(op)
    if op isa Expr && op.head == Symbol(".") && op.args[1] == :Base &&
        op.args[2].value in keys(Base.FastMath.fast_op)
        return :(Base.FastMath.$(Base.FastMath.fast_op[op.args[2].value]))
    end
    return nothing
end

# Base defines `>`, `>=` and `!=` generically as `y < x`, `y <= x` and `!(x == y)`,
# which compile to the same vector comparisons. Base has so few methods for these
# functions that inference resolves calls with abstract arguments (e.g. `x > 0` with
# `x::Any`) to those fallbacks, so adding `Vec` methods would invalidate all such
# code whenever SIMD is loaded. Their fast-math versions do get methods, so that
# `@fastmath` comparisons keep their flags.
is_fallback_op(op) = op in (:(Base.:>), :(Base.:>=), :(Base.:!=))

for (op, constraint, llvmop) in BINARY_OPS
    if !is_fallback_op(op)
        @eval @inline function $op(x::Vec{N, T}, y::Vec{N, T}) where {N, T <: $constraint}
            Vec($(llvmop)(x.data, y.data))
        end
    end

    # Add a fast math version if applicable
    if (fast_op = get_fastmath_function(op)) !== nothing
        @eval @inline function $(fast_op)(x::Vec{N, T}, y::Vec{N, T}) where {N, T <: $constraint}
            Vec($(llvmop)(x.data, y.data, FASTMATH))
        end
    end
end

# overflow
const OVERFLOW_INTRINSICS = [
    (:(Base.Checked.add_with_overflow) , IntTypes  , Intrinsics.sadd_with_overflow),
    (:(Base.Checked.add_with_overflow) , UIntTypes , Intrinsics.uadd_with_overflow),
    (:(Base.Checked.sub_with_overflow) , IntTypes  , Intrinsics.ssub_with_overflow),
    (:(Base.Checked.sub_with_overflow) , UIntTypes , Intrinsics.usub_with_overflow),
    (:(Base.Checked.mul_with_overflow) , IntTypes  , Intrinsics.smul_with_overflow),
    (:(Base.Checked.mul_with_overflow) , UIntTypes , Intrinsics.umul_with_overflow),
]
for (op, constraint, llvmop) in OVERFLOW_INTRINSICS
    @eval @inline function $op(x::Vec{N, T}, y::Vec{N, T}) where {N, T <: $constraint}
        val, overflows = $(llvmop)(x.data, y.data)
        return Vec(val), Vec(overflows)
    end
end

# max min
@inline Base.max(v1::Vec{N,T}, v2::Vec{N,T}) where {N,T<:IntegerTypes} =
    Vec(vifelse(v1 >= v2, v1, v2))
@inline Base.min(v1::Vec{N,T}, v2::Vec{N,T}) where {N,T<:IntegerTypes} =
    Vec(vifelse(v1 >= v2, v2, v1))

# Pow

# `x^p` by repeated squaring. Like `llvm.powi`, this does not compensate for
# rounding errors, so for floating-point `x` and large `p` the result can
# differ from Base's scalar `x[i]^p` by more than one ulp.
@inline function _pow_by_squaring(x::Vec, p::Unsigned)
    iszero(p) && return one(x)
    while iseven(p)
        x *= x
        p >>= 1
    end
    y = x
    while !iszero(p >>= 1)
        x *= x
        isodd(p) && (y *= x)
    end
    return y
end
@inline function _pow(x::Vec{N,T}, p::Integer) where {N,T}
    p >= 0 && return _pow_by_squaring(x, Base.unsigned(p))
    T <: FloatingTypes ||
        throw(DomainError(p, "Cannot raise an integer vector to a negative power."))
    # `unsigned(abs(p))` is also correct for `p == typemin(p)`
    return inv(_pow_by_squaring(x, Base.unsigned(abs(p))))
end

@inline function Base.:^(x::Vec{N,T}, y::IntegerTypes) where {N,T<:FloatingTypes}
    # `llvm.powi` takes a signed 32-bit exponent
    typemin(Int32) <= y <= typemax(Int32) && return Vec(Intrinsics.powi(x.data, y % Int32))
    return _pow(x, y)
end
# Literal integer exponents, including negative ones, are expanded into
# multiplications at compile time. Other exponents go to `^`, as in Base.
@inline Base.literal_pow(::typeof(^), x::Vec, ::Val{P}) where {P} =
    P isa Integer ? _pow(x, P) : x^P

# Sign
@inline Base.flipsign(v1::Vec{N,T}, v2::Vec{N,T}) where {N,T} =
    vifelse(signbit(v2), -v1, v1)
@inline Base.copysign(v1::Vec{N,T}, v2::Vec{N,T}) where {N,T<:IntTypes} =
    vifelse(signbit(v2), -abs(v1), abs(v1))
_signed(::Type{Float16}) = Int16
_signed(::Type{Float32}) = Int32
_signed(::Type{Float64}) = Int64
@static if SUPPORTS_BFLOAT16
    _signed(::Type{BFloat16}) = Int16
end
@inline Base.signbit(x::Vec{N, T}) where {N, T <:FloatingTypes} =
    signbit(reinterpret(Vec{N, _signed(T)}, x))

# Pointer arithmetic
# Cast pointer to Int and back. Vector offsets are first converted to Int
# (sign- or zero-extended), so that the pointer is not truncated.
@inline Base.:+(x::Vec{N,Ptr{T}}, y::Vec{N,<:IntegerTypes}) where {N,T} =
    convert(Vec{N,Ptr{T}}, convert(Vec{N,Int}, x) + convert(Vec{N,Int}, y))
@inline Base.:-(x::Vec{N,Ptr{T}}, y::Vec{N,<:IntegerTypes}) where {N,T} =
    convert(Vec{N,Ptr{T}}, convert(Vec{N,Int}, x) - convert(Vec{N,Int}, y))
@inline Base.:+(x::Ptr{T}, y::Vec{N,<:IntegerTypes}) where {N,T} =
    convert(Vec{N,Ptr{T}}, UInt(x) % Int + convert(Vec{N,Int}, y))
@inline Base.:-(x::Ptr{T}, y::Vec{N,<:IntegerTypes}) where {N,T} =
    convert(Vec{N,Ptr{T}}, UInt(x) % Int - convert(Vec{N,Int}, y))
@inline Base.:+(x::Vec{N,Ptr{T}}, y::IntegerTypes) where {N,T} = convert(Vec{N,Ptr{T}}, convert(Vec{N,UInt}, x) + y)
@inline Base.:-(x::Vec{N,Ptr{T}}, y::IntegerTypes) where {N,T} = convert(Vec{N,Ptr{T}}, convert(Vec{N,UInt}, x) - y)

# use gep
@inline Base.:+(x::Vec{N,LLVMPtr{T, AS}}, y::Vec{N,<:IntegerTypes}) where {N,T,AS} = Vec(Intrinsics.add_ptr(x.data, y.data))
@inline Base.:-(x::Vec{N,LLVMPtr{T, AS}}, y::Vec{N,<:IntegerTypes}) where {N,T,AS} = Vec(Intrinsics.add_ptr(x.data, (-y).data))
@inline Base.:+(x::LLVMPtr{T, AS}, y::Vec{N,<:IntegerTypes}) where {N,T,AS} = Vec(Intrinsics.add_ptr(x, y.data))
@inline Base.:-(x::LLVMPtr{T, AS}, y::Vec{N,<:IntegerTypes}) where {N,T,AS} = Vec(Intrinsics.add_ptr(x, (-y).data))
@inline Base.:+(x::Vec{N,LLVMPtr{T, AS}}, y::IntegerTypes) where {N,T,AS} = Vec(Intrinsics.add_ptr(x.data, y))
@inline Base.:-(x::Vec{N,LLVMPtr{T, AS}}, y::IntegerTypes) where {N,T,AS} = Vec(Intrinsics.add_ptr(x.data, -y))

@inline Base.:+(y::Vec{N,<:IntegerTypes}, x::Vec{N,<:AnyPtr{T}}) where {N,T} = x + y
@inline Base.:+(y::Vec{N,<:IntegerTypes}, x::AnyPtr{T}) where {N,T} = x + y
@inline Base.:+(y::IntegerTypes, x::Vec{N,<:AnyPtr{T}}) where {N,T} = x + y

@inline Base.:-(x::Vec{N,<:AnyPtr{T}}, y::Vec{N,<:AnyPtr{T}}) where {N,T} = convert(Vec{N,Int}, x) - convert(Vec{N,Int}, y)
@inline Base.:-(x::AnyPtr{T}, y::Vec{N,<:AnyPtr{T}}) where {N,T} = UInt(x) % Int - convert(Vec{N,Int}, y)
@inline Base.:-(x::Vec{N,<:AnyPtr{T}}, y::AnyPtr{T}) where {N,T} = convert(Vec{N,Int}, x) - UInt(y) % Int

# Bitshifts
# See https://github.com/JuliaLang/julia/blob/7426625b5c07b0d93110293246089a259a0a677d/src/intrinsics.cpp#L1179-L1196
# Shifting with a value larger than the number of bits in the type is undefined behavior
# so set to zero in those cases.
@inline function shl_int(x::Vec{N, T1}, y::Vec{N, T2}) where {N, T1<:IntegerTypes, T2<:IntegerTypes}
    vifelse(y >= sizeof(T1) * 8,
        zero(Vec{N, T1}),
        Vec(Intrinsics.shl(x.data, convert(Vec{N,T1}, y).data)))
end

@inline function lshr_int(x::Vec{N, T1}, y::Vec{N, T2}) where {N, T1<:IntegerTypes, T2<:IntegerTypes}
    vifelse(y >= sizeof(T1) * 8,
        zero(Vec{N, T1}),
        Vec(Intrinsics.lshr(x.data, convert(Vec{N,T1}, y).data)))
end

@inline function ashr_int(x::Vec{N, T1}, y::Vec{N, T2}) where {N, T1<:IntegerTypes, T2<:IntegerTypes}
    vifelse(y >= sizeof(T1) * 8,
            Vec(Intrinsics.ashr(x.data, Vec{N,T1}(sizeof(T1)*8-1).data)),
            Vec(Intrinsics.ashr(x.data, Vec{N,T1}(y).data)))
end

# See https://github.com/JuliaLang/julia/blob/a211abcdfacc05cb93c15774a59ce8961c16dac4/base/int.jl#L422-L435
@inline Base.:>>(x::Vec{N, <:IntTypes}, y::Vec{N, <:UIntTypes}) where {N} =
    ashr_int(x, y)
@inline Base.:>>(x::Vec{N, T1}, y::Vec{N, T2}) where {N, T1<:UIntTypes, T2<:UIntTypes} =
    lshr_int(x, y)
@inline Base.:<<(x::Vec{N, T1}, y::Vec{N, T2}) where {N, T1<:IntegerTypes, T2<:UIntTypes} =
    shl_int(x, y)
@inline Base.:>>>(x::Vec{N, T1}, y::Vec{N, T2}) where {N, T1<:IntegerTypes, T2<:UIntTypes} =
    lshr_int(x, y)

@inline unsigned(v::Vec{<:Any, <:UIntTypes}) = v
@inline unsigned(v::Vec{N, Int32}) where {N} = convert(Vec{N, UInt32}, v)
@inline unsigned(v::Vec{N, Int64}) where {N} = convert(Vec{N, UInt64}, v)

@inline Base.:>>(x::Vec{N, T1}, y::Vec{N, Int}) where {N, T1<:IntegerTypes} =
    vifelse(0 <= y, x >> unsigned(y), x << unsigned(-y))
@inline Base.:<<(x::Vec{N, T1}, y::Vec{N, Int}) where {N, T1<:IntegerTypes} =
    vifelse(0 <= y, x << unsigned(y), x >> unsigned(-y))
@inline Base.:>>>(x::Vec{N, T1}, y::Vec{N, Int}) where {N, T1<:IntegerTypes} =
    vifelse(0 <= y, x >>> unsigned(y), x << unsigned(-y))

for v in (:<<, :>>, :>>>)
    @eval begin
        @inline Base.$v(x::Vec{N,T}, y::ScalarTypes) where {N, T} = $v(x, Vec{N,T}(y))
        @inline Base.$v(x::Vec{N,T}, y::T2) where {N, T<:IntegerTypes, T2<:UIntTypes} = $v(x, Vec{N,T2}(y))
        @inline Base.$v(x::ScalarTypes, y::Vec{N,T}) where {N, T} = $v(Vec{N,T}(x), y)
        @inline Base.$v(x::Vec{N,T1}, y::Vec{N,T2}) where {N, T1<:IntegerTypes, T2<:IntegerTypes} =
            $v(x, convert(Vec{N, Int}, y))
    end
end


# Vectorize binary functions
# One method pair per operator, covering all element types it supports, keeps the
# number of methods added to Base functions (and thus load time) down.
const VECTORIZED_BINARY_OPS = Dict{Any, Any}()
# Pointer vectors are not compared with scalar numbers
for (op, constraint) in [filter(e -> e[2] !== PtrTypes, BINARY_OPS); [
        (:(Base.flipsign) , ScalarTypes),
        (:(Base.copysign) , ScalarTypes),
        (:(Base.signbit)  , ScalarTypes),
        (:(Base.min)      , IntegerTypes),
        (:(Base.max)      , IntegerTypes),
        (:(Base.:<<)      , IntegerTypes),
        (:(Base.:>>)      , IntegerTypes),
        (:(Base.:>>>)     , IntegerTypes),
        (:(Base.Checked.add_with_overflow) , IntTypes),
        (:(Base.Checked.add_with_overflow) , UIntTypes),
        (:(Base.Checked.sub_with_overflow) , IntTypes),
        (:(Base.Checked.sub_with_overflow) , UIntTypes),
        (:(Base.Checked.mul_with_overflow) , IntTypes),
        (:(Base.Checked.mul_with_overflow) , UIntTypes),
    ]]
    VECTORIZED_BINARY_OPS[op] = Union{get(VECTORIZED_BINARY_OPS, op, Union{}), constraint}
end
for (op, constraint) in VECTORIZED_BINARY_OPS
    ops = is_fallback_op(op) ? [] : [op]
    if (fast_op = get_fastmath_function(op)) !== nothing
        push!(ops, fast_op)
    end
    for op in ops
        @eval @inline function $op(x::T2, y::Vec{N, T}) where {N, T2<:ScalarTypes, T <: $constraint}
            $op(Vec{N, T}(x), y)
        end
        @eval @inline function $op(x::Vec{N, T}, y::T2) where {N, T2 <:ScalarTypes, T <: $constraint}
            $op(x, Vec{N, T}(y))
        end
    end
end

# Pointer vectors compare with a single pointer of the same type (`!=`, `>` and `>=` use
# Base's generic fallbacks, see `is_fallback_op`)
for op in (:(Base.:(==)), :(Base.:<), :(Base.:<=))
    @eval @inline $op(x::Vec{N, T}, y::T) where {N, T <: PtrTypes} = $op(x, Vec{N, T}(y))
    @eval @inline $op(x::T, y::Vec{N, T}) where {N, T <: PtrTypes} = $op(Vec{N, T}(x), y)
end

# Comparing two vectors of different types (element type or length) is an error, as for
# arithmetic operators. Without this method, Base's generic `==` would return `false`. Two
# vectors of the same type use the methods above, which are more specific.
@inline Base.:(==)(x::Vec, y::Vec) = throw(MethodError(==, (x, y)))

#####################
# Ternary operators #
#####################

@inline vifelse(v::Bool, v1::Vec{N, T}, v2::Vec{N, T}) where {N, T} = ifelse(v, v1, v2)
@inline vifelse(v::Bool, v1::Vec{N, T}, v2::ScalarTypes) where {N, T} = ifelse(v, v1, Vec{N,T}(v2))
@inline vifelse(v::Bool, v1::ScalarTypes, v2::Vec{N, T}) where {N, T} = ifelse(v, Vec{N,T}(v1), v2)

@inline vifelse(v::Bool, v1::T, v2::T) where {T} = ifelse(v, v1, v2)
@inline vifelse(v::Vec{N, Bool}, v1::Vec{N, T}, v2::Vec{N, T}) where {N, T} =
    Vec(Intrinsics.select(v.data, v1.data, v2.data))
# Two scalars are converted to a vector of their promoted type
@inline function vifelse(v::Vec{N, Bool}, v1::BScalarTypes, v2::BScalarTypes) where {N}
    T = promote_type(typeof(v1), typeof(v2))
    return vifelse(v, Vec{N, T}(v1), Vec{N, T}(v2))
end
@inline vifelse(v::Vec{N, Bool}, v1::ScalarTypes, v2::Vec{N, T}) where {N, T} = vifelse(v, Vec{N, T}(v1), v2)
@inline vifelse(v::Vec{N, Bool}, v1::Vec{N, T}, v2::ScalarTypes) where {N, T} = vifelse(v, v1, Vec{N, T}(v2))

@static if VERSION >= v"1.8"
    @inline Base.ifelse(v::Vec{N, Bool}, v1, v2) where {N} = vifelse(v, v1, v2)
end

# Comparing tuples that contain `Vec`s (#115)
#
# `==` for `Vec`s returns a `Vec{N,Bool}`. Base's `==` for short tuples
# (`Base._eq`) treats every result other than `false` or `missing` as `true`,
# so that `(Vec(1, 2),) == (Vec(3, 4),)` would be `true`. Arrays and long
# tuples throw a `TypeError` instead. These methods make short tuples behave
# the same way. They are called for each element in turn, so a `Vec` in any
# position is handled.
const _VecTuple = Tuple{Vec, Vararg{Any}}
# Base uses a loop instead of recursion for tuples with at least 32 elements
# (16 elements in Julia 1.6); that loop already throws a `TypeError`
const _LongTuple = VERSION >= v"1.7" ? Base.Any32 : Base.Any16
const _LongVecTuple = Tuple{Vec, ntuple(_ -> Any, VERSION >= v"1.7" ? 31 : 15)..., Vararg{Any}}
@inline function _eq_vec(t1::Tuple, t2::Tuple)
    eq = t1[1] == t2[1]
    ismissing(eq) && return Base._eq_missing(Base.tail(t1), Base.tail(t2))
    eq || return false          # throws a TypeError if `eq` is not a `Bool`
    return Base._eq(Base.tail(t1), Base.tail(t2))
end
@inline function _eq_missing_vec(t1::Tuple, t2::Tuple)
    eq = t1[1] == t2[1]
    ismissing(eq) || eq || return false
    return Base._eq_missing(Base.tail(t1), Base.tail(t2))
end
for (T1, T2) in [(_VecTuple, Tuple), (Tuple, _VecTuple), (_VecTuple, _VecTuple)]
    @eval Base._eq(t1::$T1, t2::$T2) = _eq_vec(t1, t2)
    @eval Base._eq_missing(t1::$T1, t2::$T2) = _eq_missing_vec(t1, t2)
end
# Resolve ambiguities with Base's method for long tuples
for (T1, T2) in [(_LongVecTuple, _LongTuple), (_LongTuple, _LongVecTuple), (_LongVecTuple, _LongVecTuple)]
    @eval Base._eq(t1::$T1, t2::$T2) = invoke(Base._eq, Tuple{_LongTuple, _LongTuple}, t1, t2)
end

# fma, muladd and vectorization of these
for (op, llvmop) in [(:fma, Intrinsics.fma), (:muladd, Intrinsics.fmuladd)]
    @eval begin
        @inline Base.$op(a::Vec{N, T}, b::Vec{N, T}, c::Vec{N, T}) where {N,T<:FloatingTypes} =
            Vec($llvmop(a.data, b.data, c.data))
        @inline Base.$op(s1::ScalarTypes, v2::Vec{N,T}, v3::Vec{N,T}) where {N,T<:FloatingTypes} =
            $op(Vec{N,T}(s1), v2, v3)
        @inline Base.$op(v1::Vec{N,T}, s2::ScalarTypes, v3::Vec{N,T}) where {N,T<:FloatingTypes} =
            $op(v1, Vec{N,T}(s2), v3)
        @inline Base.$op(s1::ScalarTypes, s2::ScalarTypes, v3::Vec{N,T}) where {N,T<:FloatingTypes} =
            $op(Vec{N,T}(s1), Vec{N,T}(s2), v3)
        @inline Base.$op(v1::Vec{N,T}, v2::Vec{N,T}, s3::ScalarTypes) where {N,T<:FloatingTypes} =
            $op(v1, v2, Vec{N,T}(s3))
        @inline Base.$op(s1::ScalarTypes, v2::Vec{N,T}, s3::ScalarTypes) where {N,T<:FloatingTypes} =
            $op(Vec{N,T}(s1), v2, Vec{N,T}(s3))
        @inline Base.$op(v1::Vec{N,T}, s2::ScalarTypes, s3::ScalarTypes) where {N,T<:FloatingTypes} =
            $op(v1, Vec{N,T}(s2), Vec{N,T}(s3))
    end
end

if isdefined(Base, :bitrotate)
    @inline Base.bitrotate(x::Vec, k::Vec) = Vec(Intrinsics.fshl(x.data, x.data, k.data))
    @inline Base.bitrotate(x::Vec{N, T}, k::Integer) where {N, T} = bitrotate(x, Vec{N, T}(k))
end


##############
# Reductions #
##############
const HORZ_REDUCTION_OPS = [
    (&   , Union{IntegerTypes, Bool}  , Intrinsics.reduce_and),
    (|   , Union{IntegerTypes, Bool}  , Intrinsics.reduce_or),
    (max , IntTypes      , Intrinsics.reduce_smax),
    (max , UIntTypes     , Intrinsics.reduce_umax),
    (max , FloatingTypes , Intrinsics.SUPPORTS_FMAXIMUM_FMINIMUM ? Intrinsics.reduce_fmaximum : Intrinsics.reduce_fmax),
    (min , IntTypes      , Intrinsics.reduce_smin),
    (min , UIntTypes     , Intrinsics.reduce_umin),
    (min , FloatingTypes , Intrinsics.SUPPORTS_FMAXIMUM_FMINIMUM ? Intrinsics.reduce_fminimum : Intrinsics.reduce_fmin),
    (+   , Union{IntegerTypes, Bool}  , Intrinsics.reduce_add),
    (*   , IntegerTypes  , Intrinsics.reduce_mul),
    (+   , FloatingTypes , Intrinsics.reduce_fadd),
    (*   , FloatingTypes , Intrinsics.reduce_fmul),
]

for (op, constraint, llvmop) in HORZ_REDUCTION_OPS
    @eval @inline Base.reduce(::typeof($op), x::Vec{<:Any, <:$constraint}) =
        $(llvmop)(x.data)
end
Base.reduce(F::Any, v::Vec) = error("reduction not defined for SIMD.Vec on $F")

@inline Base.all(v::Vec{<:Any,Bool}) = reduce(&, v)
@inline Base.any(v::Vec{<:Any,Bool}) = reduce(|, v)
@inline Base.maximum(v::Vec) = reduce(max, v)
@inline Base.minimum(v::Vec) = reduce(min, v)
@inline Base.prod(v::Vec) = reduce(*, v)
@inline Base.sum(v::Vec) = reduce(+, v)
@inline Base.prod(v::Vec{<:Any, <:FloatingTypes}) = Intrinsics.reduce_fmul(v.data, Intrinsics.FastMathFlags(Intrinsics.FastMath.reassoc))
@inline Base.sum(v::Vec{<:Any, <:FloatingTypes}) = Intrinsics.reduce_fadd(v.data, Intrinsics.FastMathFlags(Intrinsics.FastMath.reassoc))

############
# Shuffles #
############

@inline function shufflevector(x::Vec{N, T}, ::Val{I}) where {N, T, I}
    Vec(Intrinsics.shufflevector(x.data, Val(I)))
end
@inline function shufflevector(x::Vec{N, T}, y::Vec{N, T}, ::Val{I}) where {N, T, I}
    Vec(Intrinsics.shufflevector(x.data, y.data, Val(I)))
end

############################
# Complex Number functions #
############################

@inline Base.real(v::Vec{N, T}) where {N, T<:ScalarTypes} = v
@inline Base.conj(v::Vec{N, T}) where {N, T<:ScalarTypes} = v
@inline Base.angle(v::Vec{N, T}) where {N, T <: FloatingTypes} = vifelse(signbit(v), Vec{N, T}(T(pi)), zero(v))
@inline Base.imag(v::Vec{N, T}) where {N, T <: ScalarTypes} = zero(v)

#Same implementation as in Base for IEEEFloats
@inline function Base.eps(x::Vec{N, T}) where {N, T<:FloatingTypes}
    TU = _unsigned(T)
    y = reinterpret(Vec{N, T}, reinterpret(Vec{N, TU}, x) ⊻ one(TU))
    return abs(x - y)
end

@inline Base.eps(::Type{Vec{N, T}}) where {N, T<:FloatingTypes} = Vec{N, T}(eps(T))
