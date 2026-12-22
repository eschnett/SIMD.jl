using SIMD
using Test, InteractiveUtils
using BFloat16s: BFloat16s, BFloat16

# BFloat16 vectors are supported where BFloat16s.jl uses `Core.BFloat16`
const test_bfloat16 = SIMD.SUPPORTS_BFLOAT16 && BFloat16 === Core.BFloat16
test_bfloat16 || @info "Skipping BFloat16 tests"
const FLOAT_TYPES = test_bfloat16 ? (Float16, BFloat16, Float32, Float64) : (Float16, Float32, Float64)

using Base: setindex

# A primitive type that is not one of Julia's own, like `UInt256` from BitIntegers.jl
primitive type TestUInt256 256 end

# A `DenseArray` that is not an `Array`, like `PtrArray` from StrideArraysCore.jl or
# `UnsafeArray` from UnsafeArrays.jl
struct TestDenseArray{T,N} <: DenseArray{T,N}
    data::Array{T,N}
end
Base.size(a::TestDenseArray) = size(a.data)
Base.IndexStyle(::Type{<:TestDenseArray}) = IndexLinear()
Base.getindex(a::TestDenseArray, i::Int) = a.data[i]
Base.setindex!(a::TestDenseArray, v, i::Int) = (a.data[i] = v)
Base.unsafe_convert(::Type{Ptr{T}}, a::TestDenseArray{T}) where {T} = pointer(a.data)
Base.elsize(::Type{<:TestDenseArray{T}}) where {T} = sizeof(T)

"""
    llvm_ir(f, args) :: String

Get LLVM IR of `f(args...)` as a string.
"""
llvm_ir(f, args) = sprint(code_llvm, f, Base.typesof(args...))

#@testset "SIMD" begin
    # The vector we are testing.
    global const nbytes = 32

    global const L8 = nbytes÷4
    global const L4 = nbytes÷8

    global const V8I32 = Vec{L8,Int32}
    global const V8I64 = Vec{L8,Int64}
    global const V4F64 = Vec{L4,Float64}

    global const v8i32 = ntuple(i->Int32(ifelse(isodd(i), i, -i)), L8)
    global const v8i64 = ntuple(i->Int64(ifelse(isodd(i), i, -i)), L8)
    global const v4f64 = ntuple(i->Float64(ifelse(isodd(i), i, -i)), L4)

    is_checking_bounds = Core.Compiler.inbounds_option() == :on

    @testset "Type properties" begin
        @test eltype(V8I32) === Int32
        @test eltype(V4F64) === Float64
        @test length(V8I32) == L8
        @test length(V4F64) == L4
        @test ndims(V8I32) == 1
        @test ndims(V4F64) == 1
        @test size(V8I32,1) == L8
        @test size(V4F64,1) == L4
        @test size(V8I32) == (L8,)
        @test size(V4F64) == (L4,)
    end

    @testset "Errors" begin
        @test_throws ArgumentError("size of conversion type (Int64: 64) must be equal to the vector type (UInt8: 8)") SIMD.Intrinsics.bitcast(Int64,0x1)
        @test_throws ArgumentError("size of conversion type (Int64: 64) must be > than the element type (Int64: 64)") SIMD.Intrinsics.trunc(SIMD.LVec{4,Int64}, Vec{4,Int64}((1,2,3,4)).data)
    end

    @testset "Type conversion" begin
        @test string(V8I32(v8i32)) == "Vec{8, Int32}(" * string(v8i32) * ")"
        @test string(V4F64(v4f64)) == "Vec{4, Float64}(" * string(v4f64) * ")"

        @test convert(V8I32, V8I32(v8i32)) === V8I32(v8i32)
        @test convert(Vec{L8,Int64}, V8I32(v8i32)) ===
            Vec{L8, Int64}(convert(NTuple{L8,Int64}, v8i32))

        @test NTuple{L8,Int32}(V8I32(v8i32)) === Tuple(v8i32)
        @test NTuple{L4,Float64}(V4F64(v4f64)) === Tuple(v4f64)
        @test Tuple(V8I32(v8i32)) === Tuple(v8i32)
        @test Tuple(V4F64(v4f64)) === Tuple(v4f64)
    end

    @testset "Conversion and reinterpretation" begin
        v = V8I32(v8i32)
        V4I64 = reinterpret(Vec{4, Int64}, v)
        @test sum(count_ones(v)) == sum(count_ones(V4I64))
        @test sum(count_zeros(v)) == sum(count_zeros(V4I64))
        x = Int64(123456789)
        @test reinterpret(Int64, reinterpret(Vec{4, Int16}, x)) == x

        @test all(Tuple(convert(Vec{8, Float64}, v)) .== Tuple(v))

        # Reinterpret to other primitive types
        w = Vec{32, UInt8}(ntuple(i -> UInt8(i), 32))
        y = @inferred reinterpret(TestUInt256, w)
        @test y isa TestUInt256
        ry = Ref(y)
        GC.@preserve ry begin
            p = Ptr{UInt8}(Base.unsafe_convert(Ptr{TestUInt256}, ry))
            @test ntuple(i -> unsafe_load(p, i), 32) === ntuple(i -> UInt8(i), 32)
        end
        @test @inferred(reinterpret(UInt128, Vec{2, UInt64}((1, 2)))) === UInt128(2) << 64 | 1
        # The other direction uses Base's reinterpret, which supports this
        # only from Julia 1.10 on
        @static if VERSION >= v"1.10"
            @test reinterpret(Vec{32, UInt8}, y) === w
            @test reinterpret(Vec{4, UInt64}, reinterpret(TestUInt256, reinterpret(Vec{4, UInt64}, w))) ===
                reinterpret(Vec{4, UInt64}, w)
        end
    end

    @testset "convert(target_type, source)" begin
        for ST in (Bool, Int8, Int16, Int32, Int64, UInt8, UInt16, UInt32, UInt64, FLOAT_TYPES...)
            for TT in (Bool, Int8, Int16, Int32, Int64, UInt8, UInt16, UInt32, UInt64, FLOAT_TYPES...)
                lower = if ST <: Union{SIMD.UIntTypes, Bool} || TT <: Union{SIMD.UIntTypes, Bool}
                    zero(ST)
                elseif ST <: SIMD.FloatingTypes || TT <: SIMD.FloatingTypes
                    ST(typemin(Int8)) # A reasonable lower bound for any float/signed combination
                else
                    ST(max(typemin(TT),typemin(ST)))
                end
                upper = if ST <: Bool || TT <: Bool
                    ST(one(Bool))
                elseif ST <: SIMD.FloatingTypes || TT <: SIMD.FloatingTypes
                    ST(typemax(Int8)) # A reasonable upper bound for any float/integer combination
                else
                    ST(min(typemax(TT),typemax(ST)))
                end

                v8s = if ST <: SIMD.FloatingTypes
                    # BFloat16 does not support ranges
                    Tuple(ST.(rand(Int(lower):Int(upper), 8)))
                else
                    Tuple(rand(lower:upper,8))
                end
                v8t = TT.(v8s)

                @test Tuple(SIMD.convert(SIMD.Vec{8,TT}, SIMD.Vec{8,ST}(v8s))) == v8t
            end
        end
    end

    @testset "Element-wise access" begin

        for i in 1:L8
            @test V8I32(v8i32)[i] === v8i32[i]
        end

        @test_throws BoundsError setindex(V8I32(v8i32), 0, 0)
        @test_throws BoundsError setindex(V8I32(v8i32), 0, L8+1)
        @test_throws BoundsError V8I32(v8i32)[0]
        @test_throws BoundsError V8I32(v8i32)[L8+1]

        for i in 1:L4
            @test Tuple(setindex(V4F64(v4f64), 9, i)) ===
                ntuple(j->Float64(ifelse(j==i, 9.0, v4f64[j])), L4)

            @test V4F64(v4f64)[i] === v4f64[i]
        end

        let
            v0 = zero(Vec{4, Float64})
            v1 = one(Vec{4, Float64})
            @test sum(v0*v0) == 0.0
            @test sum(v1*v1) == 4.0
        end
    end

    @testset "Integer arithmetic functions" begin

        global const v8i32b = map(x->Int32(x+1), v8i32)
        global const v8i32c = map(x->Int32(x*2), v8i32)

        notbool(x) = !(x>=typeof(x)(0))
        for op in (~, +, -, abs, abs2, notbool, sign, signbit, count_ones, count_zeros,
                   leading_ones, leading_zeros, conj, real, imag, trailing_ones, trailing_zeros,
                   bswap)
            @test Tuple(op(V8I32(v8i32))) == map(op, v8i32)
        end

        for op in (
                +, -, *, ÷, %, ==, !=, <, <=, >, >=,
                copysign, div, flipsign, max, min, rem)
            @test Tuple(op(V8I32(v8i32), V8I32(v8i32b))) === map(op, v8i32, v8i32b)
        end

        @static if VERSION >= v"1.8"
            global ifelsebool(x,y,z) = ifelse(x>=zero(x),y,z)
        else
            global ifelsebool(x,y,z) = vifelse(x>=zero(x),y,z)
        end
        for op in (ifelsebool, muladd)
            @test Tuple(op(V8I32(v8i32), V8I32(v8i32b), V8I32(v8i32c))) ===
                map(op, v8i32, v8i32b, v8i32c)
        end

        for op in (<<, >>, >>>)
            for v in (V8I32(v8i32), V8I64(v8i64))
                for z in (3, UInt(3), Int32(10000), UInt8(4))
                    @test Tuple(op(v, z)) === map(x->op(x,z), Tuple(v))
                    @test Tuple(op(v, -z)) === map(x->op(x,-z), Tuple(v))
                    @test Tuple(op(v, v)) === map(op, Tuple(v), Tuple(v))
                end
            end
        end

        f(v) = v << 64
        f2(v) = v >> 64
        f3(v) = v >>> 64
        @test all(f(Vec(1,2,3,4)) == Vec(0,0,0,0))
        @test all(f2(Vec(1,2,3,4)) == Vec(0,0,0,0))
        @test all(f3(Vec(1,2,3,4)) == Vec(0,0,0,0))

        @test Tuple(V8I32(v8i32)^0) === v8i32.^0
        @test Tuple(V8I32(v8i32)^1) === v8i32.^1
        @test Tuple(V8I32(v8i32)^2) === v8i32.^2
        @test Tuple(V8I32(v8i32)^3) === v8i32.^3
        # Larger literal powers are expanded into multiplications, and wrap
        # around on overflow like Base
        @test Tuple(V8I32(v8i32)^4) === v8i32.^4
        @test Tuple(V8I32(v8i32)^7) === v8i32.^7
        @test Tuple(V8I64(v8i64)^13) === v8i64.^13
        @test Tuple(V8I64(v8i64)^300) === v8i64.^300
        @test_throws DomainError V8I32(v8i32)^-1
    end

    @testset "bswap" begin
        for sz in [1, 2, 4, 8, 16, 32]
            VszI8 = Vec{sz,Int8}
            vszi8 = ntuple(i->Int8(ifelse(isodd(i), i, -i)), sz)
            @test Tuple(bswap(VszI8(vszi8))) == map(bswap, vszi8)
        end
    end

    @testset "saturation" begin
        v = Vec{4, UInt8}(UInt8.((150, 250, 125, 0)))
        @test SIMD.add_saturate(v, UInt8(50)) === Vec{4, UInt8}(UInt8.((200, 255, 175, 50)))
        @test SIMD.sub_saturate(v, UInt8(100)) === Vec{4, UInt8}(UInt8.((50, 150, 25, 0)))
        v = Vec{4, Int8}(Int8.((100, -100, 20, -20)))
        @test SIMD.add_saturate(v, Int8(50)) === Vec{4, Int8}(Int8.((127, -50, 70, 30)))
        @test SIMD.sub_saturate(v, Int8(50)) === Vec{4, Int8}(Int8.((50, -128, -30, -70)))
    end

    using Base.Checked: add_with_overflow, sub_with_overflow, mul_with_overflow
    if Base.libllvm_version >= v"9"
        @testset "overflow arithmetic" begin
            for f in (add_with_overflow, sub_with_overflow, mul_with_overflow)
                for T in [Int8, Int16, Int32, Int64, UInt8, UInt16, UInt32, UInt64]
                    t2 = div(typemax(T), T(2)) + one(T)
                    t1 = div(typemin(T), T(2)) - (T <: Unsigned ? zero(T) : one(T))
                    v = Vec(t2, t1, T(0), t2 - one(T))
                    if f == mul_with_overflow && Sys.ARCH == :i686 && T == Int64
                        @test_throws ErrorException f(v,v)
                        continue
                    end
                    @test Tuple(zip(Tuple.(f(v,v))...)) === map(f, Tuple(v), Tuple(v))
                end
            end
        end
    end

    @testset "Floating point arithmetic functions" begin

        global const v4f64b = map(x->Float64(x+1), v4f64)
        global const v4f64c = map(x->Float64(x*2), v4f64)

        logabs(x) = log(abs(x))
        log10abs(x) = log10(abs(x))
        log2abs(x) = log2(abs(x))
        powi4(x) = x^Int32(4)
        sqrtabs(x) = sqrt(abs(x))
        for op in (
                +, -,
                abs, abs2, angle, ceil, conj, inv, imag, isfinite, isinf, isnan, issubnormal, floor, powi4,
                real, round, sign, signbit, sqrtabs, trunc)
            @test Tuple(op(V4F64(v4f64))) === map(op, v4f64)
        end
        # sign keeps the sign of zeros and returns NaNs unchanged
        for T in (Float16, Float32, Float64)
            xs = (-zero(T), zero(T), T(NaN), -T(NaN), -T(Inf), T(Inf), T(-2.5), nextfloat(zero(T)))
            @test Tuple(sign(Vec(xs))) === map(sign, xs)
        end
        for T in (Int8, Int32, Int64, UInt16, UInt64)
            xs = T <: Signed ? T.((-5, 0, 3, typemin(T))) : T.((0, 1, 7, typemax(T)))
            @test Tuple(sign(Vec(xs))) === map(sign, xs)
        end
        function Base.isapprox(t1::Tuple,t2::Tuple)
            length(t1)==length(t2) &&
                all(Bool[isapprox(t1[i], t2[i]) for i in 1:length(t1)])
        end
        for op in (cos, exp, exp2, logabs, log10abs, log2abs, sin)
            rvec = Tuple(op(V4F64(v4f64)))
            rsca = map(op, v4f64)
            @test typeof(rvec) === typeof(rsca)
            @test isapprox(rvec, rsca)
        end

        @test isfinite(V4F64(0.0))[1]
        @test isfinite(V4F64(-0.0))[1]
        @test isfinite(V4F64(nextfloat(0.0)))[1]
        @test isfinite(V4F64(-nextfloat(0.0)))[1]
        @test isfinite(V4F64(1.0))[1]
        @test isfinite(V4F64(-1.0))[1]
        @test !isfinite(V4F64(Inf))[1]
        @test !isfinite(V4F64(-Inf))[1]
        @test !isfinite(V4F64(NaN))[1]

        @test !isinf(V4F64(0.0))[1]
        @test !isinf(V4F64(-0.0))[1]
        @test !isinf(V4F64(nextfloat(0.0)))[1]
        @test !isinf(V4F64(-nextfloat(0.0)))[1]
        @test !isinf(V4F64(1.0))[1]
        @test !isinf(V4F64(-1.0))[1]
        @test isinf(V4F64(Inf))[1]
        @test isinf(V4F64(-Inf))[1]
        @test !isinf(V4F64(NaN))[1]

        @test !isnan(V4F64(0.0))[1]
        @test !isnan(V4F64(-0.0))[1]
        @test !isnan(V4F64(nextfloat(0.0)))[1]
        @test !isnan(V4F64(-nextfloat(0.0)))[1]
        @test !isnan(V4F64(1.0))[1]
        @test !isnan(V4F64(-1.0))[1]
        @test !isnan(V4F64(Inf))[1]
        @test !isnan(V4F64(-Inf))[1]
        @test isnan(V4F64(NaN))[1]

        @test !issubnormal(V4F64(0.0))[1]
        @test !issubnormal(V4F64(-0.0))[1]
        @test issubnormal(V4F64(nextfloat(0.0)))[1]
        @test issubnormal(V4F64(-nextfloat(0.0)))[1]
        @test !issubnormal(V4F64(1.0))[1]
        @test !issubnormal(V4F64(-1.0))[1]
        @test !issubnormal(V4F64(Inf))[1]
        @test !issubnormal(V4F64(-Inf))[1]
        @test !issubnormal(V4F64(NaN))[1]

        @test !signbit(V4F64(0.0))[1]
        @test signbit(V4F64(-0.0))[1]
        @test !signbit(V4F64(nextfloat(0.0)))[1]
        @test signbit(V4F64(-nextfloat(0.0)))[1]
        @test !signbit(V4F64(1.0))[1]
        @test signbit(V4F64(-1.0))[1]
        @test !signbit(V4F64(Inf))[1]
        @test signbit(V4F64(-Inf))[1]
        @test !signbit(V4F64(NaN))[1]

        for op in (
                +, -, *, /, %, ^, ==, !=, <, <=, >, >=,
                copysign, flipsign, max, min, rem)
            @test Tuple(op(V4F64(v4f64), V4F64(v4f64b))) === map(op, v4f64, v4f64b)
        end

        @test Tuple(V4F64(v4f64)^0) === v4f64.^0
        @test Tuple(V4F64(v4f64)^1) === v4f64.^1
        @test Tuple(V4F64(v4f64)^2) === v4f64.^2
        @test Tuple(V4F64(v4f64)^3) === v4f64.^3
        @test Tuple(V4F64(v4f64)^4) === v4f64.^4
        @test isapprox(Tuple(V4F64(v4f64)^-2), v4f64.^-2)
        powlit4(x) = x^4
        @test occursin("fmul", llvm_ir(powlit4, (V4F64(v4f64),)))
        @test !occursin("@llvm.pow", llvm_ir(powlit4, (V4F64(v4f64),)))

        # Integer powers are not compensated for rounding errors like Base's
        # scalar `^`, so compare approximately
        let w = V4F64((1.1, -0.9, 1.0001, -1.3)), wt = Tuple(w)
            # Literal exponents
            for p in (4, 5, 7, 13, 255, 256, 1000, 2^62, -1, -2, -3, -7)
                r = Base.literal_pow(^, w, Val(p))
                @test r isa V4F64
                @test isapprox(Tuple(r), wt .^ p)
            end
            @test Base.literal_pow(^, w, Val(2.0)) === w^2.0
            # Exponents known only at run time, including ones that do not fit
            # into the `Int32` that `llvm.powi` takes
            for p in (Int64(4), UInt64(5), Int8(-3), Int64(2)^40 + 1, -Int64(2)^40,
                      UInt32(3_000_000_001))
                @test isapprox(Tuple(w^p), wt .^ p)
            end
            # Base's scalar `x^typemin(Int)` (before Julia 1.12) and
            # `x^typemax(Int)` (before Julia 1.8) are wrong
            @test Tuple(Base.literal_pow(^, w, Val(typemin(Int)))) === (0.0, Inf, 0.0, 0.0)
            @test Tuple(w^typemin(Int64)) === (0.0, Inf, 0.0, 0.0)
            @test Tuple(w^typemax(Int64)) === (Inf, -0.0, Inf, -Inf)
        end
        let v = Vec{4,Float32}(1.5f0)
            @test v^Int64(3) === Vec{4,Float32}(1.5f0^3)
            @test v^5 === Vec{4,Float32}(1.5f0^5)
        end

        for op in (fma, ifelsebool, muladd)
            @test Tuple(op(V4F64(v4f64), V4F64(v4f64b), V4F64(v4f64c))) ===
                map(op, v4f64, v4f64b, v4f64c)
        end

        v = V4F64(v4f64)
        @test v^Int32(5) === v * v * v * v * v

        # Make sure our dispatching rule does not select floating point `pow`.
        # See: https://github.com/eschnett/SIMD.jl/pull/43
        ir = llvm_ir(^, (V4F64(v4f64), Int32(2)))
        @test occursin("@llvm.powi.v4f64", ir)

        #tests for eps implementation
        @test eps(V4F64) === V4F64(eps(Float64))
        for v in (
                V4F64((1, -1000, 100000, -1000000000)),
                V4F64((0.0, prevfloat(1.0), 1.0, nextfloat(1.0))),
                V4F64((-1.5, prevfloat(1.5), 1.5, nextfloat(1.5)))
            )
            ev = eps(v)
            for i in 1:4
                @test ev[i] === eps(v[i])
            end
        end
        #Sanity check
        let v1 = V4F64((prevfloat(1.0, 2), prevfloat(1.0), 1.0, nextfloat(1.0))),
                v2 = V4F64((prevfloat(1.5, 2), prevfloat(1.5), 1.5, nextfloat(1.5)))
            @test v1 + eps(v1) === V4F64((prevfloat(1.0), 1.0, nextfloat(1.0), nextfloat(1.0,2)))
            @test v2 + eps(v2) === V4F64((prevfloat(1.5), 1.5, nextfloat(1.5), nextfloat(1.5,2)))
        end

    end

    # Apply `f` to the values `xs` in vectors of 4 lanes, and collect the lanes
    function lanewise(f, xs)
        n = 4 * cld(length(xs), 4)
        ys = [xs; fill(xs[end], n - length(xs))]
        r = [Tuple(f(Vec(ntuple(j -> ys[i+j], 4)))) for i in 0:4:n-1]
        return collect(Iterators.flatten(r))[1:length(xs)]
    end
    # Apply the scalar function `f` to each element of `xs`, without letting LLVM vectorize
    # the loop: Julia 1.13's LLVM fails to generate SVE code for some loops over BFloat16
    # ("Cannot select: nxv4bf16 = vselect")
    @noinline call_noinline(f, x) = f(x)
    scalarmap(f, xs) = [call_noinline(f, x) for x in xs]
    same(as, bs) = length(as) == length(bs) && all(map(===, as, bs))
    # Floating-point operations need not preserve NaN payloads. (On x86, LLVM sometimes
    # passes BFloat16 values through Float32, which turns every NaN into 0x7fc0.)
    same_nan(as, bs) = length(as) == length(bs) && all(map((a, b) -> a === b || isnan(a) && isnan(b), as, bs))
    # Values to test with: special values, subnormals, values around ties, and random bit
    # patterns
    function test_values(::Type{T}) where {T}
        U = Base.uinttype(T)
        xs = T[0, 1, 2, 3, 0.5, 1.5, 2.5, 4.5, 0.1, 100, T(pi), Inf, NaN,
               nextfloat(zero(T)), prevfloat(floatmin(T)), floatmin(T), floatmax(T)]
        return [xs; scalarmap(-, xs); reinterpret.(T, rand(U, 200))]
    end

    @testset "Rounding and conversion to integers" begin
        INT_TYPES = (Int8, Int16, Int32, Int64, UInt8, UInt16, UInt32, UInt64)
        function maybe(f, args...)
            try
                f(args...)
            catch e
                e isa InexactError || rethrow()
                :inexact
            end
        end
        for T in FLOAT_TYPES
            xs = test_values(T)
            @test same_nan(lanewise(round, xs), scalarmap(round, xs))
            for r in (RoundNearest, RoundNearestTiesAway, RoundToZero, RoundDown, RoundUp)
                @test same_nan(lanewise(x -> round(x, r), xs), scalarmap(x -> round(x, r), xs))
            end
            @test same(lanewise(issubnormal, xs), scalarmap(issubnormal, xs))

            for I in INT_TYPES
                # Values around the limits of `I`
                lims = T[typemin(I), typemax(I), -1, -0.5, -0.0, 0.5]
                ys = [xs; lims; scalarmap(nextfloat, lims); scalarmap(prevfloat, lims)]
                for f in (trunc, floor, ceil, round)
                    # Some scalar conversions do not throw when they should, e.g.
                    # BFloat16s.jl's `floor(UInt16, BFloat16(65536))`, and
                    # `trunc(Int32, -Inf16)` in Julia 1.10. Float32 represents Float16 and
                    # BFloat16 exactly.
                    want = [maybe(f, I, sizeof(T) == 2 ? Float32(y) : y) for y in ys]
                    # The other lanes are in range
                    got = [maybe(f, I, Vec(T(1), y, T(2), T(3))) for y in ys]
                    @test all(map(want, got) do w, g
                        w === :inexact ? g === :inexact : g !== :inexact && Tuple(g) === (I(1), w, I(2), I(3))
                    end)
                end
                for r in (RoundNearest, RoundNearestTiesAway, RoundToZero, RoundDown, RoundUp)
                    v = Vec(T.((0.5, 1.5, 2.5, 3.7)))
                    @test Tuple(round(I, v, r)) === round.(I, Tuple(v), r)
                end
                @test_throws InexactError trunc(I, Vec(T(1), T(NaN), T(2), T(3)))
                @test_throws InexactError trunc(I, Vec(T(1), T(Inf), T(2), T(3)))
                # Out-of-range lanes do not affect the other lanes
                good = filter(y -> maybe(trunc, I, y) !== :inexact, ys)
                @test same(lanewise(v -> unsafe_trunc(I, v), good), scalarmap(y -> unsafe_trunc(I, y), good))
                @test Tuple(unsafe_trunc(I, Vec(T(1), T(NaN), T(2), T(Inf))))[[1, 3]] === (I(1), I(2))
            end
        end
        # Ties round to even
        @test Tuple(round(Vec(0.5, 1.5, 2.5, -2.5))) === (0.0, 2.0, 2.0, -2.0)
        @test Tuple(round(Int, Vec(0.5, 1.5, 2.5, -2.5))) === (0, 2, 2, -2)
        @test Tuple(round(Vec(0.5, 1.5, 2.5, -2.5), RoundNearestTiesAway)) === (1.0, 2.0, 3.0, -3.0)
    end

    @testset "ldexp, exponent, significand, frexp" begin
        # Some scalar functions are wrong for subnormal arguments or results: BFloat16s.jl's
        # `ldexp`, `exponent` and `frexp` (e.g. `ldexp(nextfloat(BFloat16(0)), 200) == Inf`),
        # and Base's `ldexp` before Julia 1.13 (e.g. `ldexp(-0.995, -1074) === -0.0`).
        # Compute the references in wider types instead. For `ldexp`, `x * 2^e` is exact in
        # BigFloat or Float64 (for the `e` we use), and converting back rounds once.
        ref_ldexp(x::Float64, e) =
            Float64(ldexp(BigFloat(x; precision=256), Int(clamp(Int128(e), -5000, 5000))))
        ref_ldexp(x::T, e) where {T} = T(ldexp(Float64(x), Int(clamp(Int128(e), -5000, 5000))))
        ref_exponent(x::T) where {T} = exponent(T === BFloat16 ? Float32(x) : x)
        ref_frexp(x::T) where {T} =
            T === BFloat16 ? (((fr, e),) -> (T(fr), e))(frexp(Float32(x))) : frexp(x)
        for T in FLOAT_TYPES
            xs = test_values(T)
            @test same_nan(lanewise(significand, xs), scalarmap(significand, xs))
            @test same_nan(lanewise(x -> frexp(x)[1], xs), scalarmap(x -> ref_frexp(x)[1], xs))
            @test same(lanewise(x -> frexp(x)[2], xs), scalarmap(x -> ref_frexp(x)[2], xs))
            good = filter(x -> !iszero(x) && isfinite(x), xs)
            @test same(lanewise(exponent, good), scalarmap(ref_exponent, good))
            for bad in (T(0), -T(0), T(Inf), -T(Inf), T(NaN))
                @test_throws DomainError exponent(Vec(T(1), bad, T(2), T(3)))
            end

            emax = exponent(floatmax(T))
            emin = exponent(nextfloat(zero(T)))
            es = [0, 1, -1, 2, -2, 10, -10, emax, -emax, emin, -emin, 2emax, 2emin,
                  2emax - emin, 2emin - emax, 3emax - 2emin, 3emin - 2emax, 10000, -10000,
                  typemax(Int), typemin(Int)]
            es = [es; es .+ 1; es .- 1]
            for e in es
                @test same_nan(lanewise(x -> ldexp(x, e), xs), scalarmap(x -> ref_ldexp(x, e), xs))
            end
            # Vectors of exponents of various types
            for E in (Int8, Int16, Int32, Int64, UInt8, UInt16, UInt32, UInt64)
                ees = E[clamp(Int128(e), Int128(typemin(E)), Int128(typemax(E))) for e in es]
                for x in xs[1:4:end]
                    @test same_nan(lanewise(e -> ldexp(Vec{4,T}(x), e), ees), scalarmap(e -> ref_ldexp(x, e), ees))
                end
            end
            @test Tuple(ldexp(Vec{4,T}(T(1)), big(10)^100)) === ntuple(_ -> T(Inf), 4)
        end
    end

    @testset "Type promotion" begin

        for op in (
                ==, !=, <, <=, >, >=,
                &, |, ⊻, +, -, *, copysign, div, flipsign, max, min, rem)
            @test op(42, V8I32(v8i32)) === op(V8I32(42), V8I32(v8i32))
            @test op(V8I32(v8i32), 42) === op(V8I32(v8i32), V8I32(42))
        end
        @test vifelse(signbit(V8I32(v8i32)), 42, V8I32(v8i32)) ===
            vifelse(signbit(V8I32(v8i32)), V8I32(42), V8I32(v8i32))
        @test vifelse(signbit(V8I32(v8i32)), V8I32(v8i32), 42) ===
            vifelse(signbit(V8I32(v8i32)), V8I32(v8i32), V8I32(42))
        for op in (muladd,)
            @test op(42, 42, V8I32(v8i32)) ===
                op(V8I32(42), V8I32(42), V8I32(v8i32))
            @test op(42, V8I32(v8i32), V8I32(v8i32)) ===
                op(V8I32(42), V8I32(v8i32), V8I32(v8i32))
            @test op(V8I32(v8i32), 42, V8I32(v8i32)) ===
                op(V8I32(v8i32), V8I32(42), V8I32(v8i32))
            @test op(V8I32(v8i32), V8I32(v8i32), 42) ===
                op(V8I32(v8i32), V8I32(v8i32), V8I32(42))
            @test op(42, V8I32(v8i32), 42) ===
                op(V8I32(42), V8I32(v8i32), V8I32(42))
            @test op(V8I32(v8i32), 42, 42) ===
                op(V8I32(v8i32), V8I32(42), V8I32(42))
        end

        for op in (
                ==, !=, <, <=, >, >=,
                +, -, *, /, copysign, flipsign, max, min, rem)
            @test op(42, V4F64(v4f64)) === op(V4F64(42), V4F64(v4f64))
            @test op(V4F64(v4f64), 42) === op(V4F64(v4f64), V4F64(42))
        end
        @test vifelse(signbit(V4F64(v4f64)), 42, V4F64(v4f64)) ===
            vifelse(signbit(V4F64(v4f64)), V4F64(42), V4F64(v4f64))
        @test vifelse(signbit(V4F64(v4f64)), V4F64(v4f64), 42) ===
            vifelse(signbit(V4F64(v4f64)), V4F64(v4f64), V4F64(42))
        # Two scalars select into a vector of their promoted type
        mask = signbit(V4F64(v4f64))
        @test Tuple(vifelse(mask, 1.0, 2.0)) === map(b -> b ? 1.0 : 2.0, Tuple(mask))
        @test @inferred(vifelse(mask, 1.0, 2.0)) === vifelse(mask, V4F64(1.0), V4F64(2.0))
        @test @inferred(vifelse(mask, Int8(1), Int8(2))) ===
            vifelse(mask, Vec{L4,Int8}(1), Vec{L4,Int8}(2))
        @test @inferred(vifelse(mask, 1, 2.0)) === vifelse(mask, V4F64(1), V4F64(2.0))
        @test @inferred(vifelse(mask, true, false)) === mask
        @test @inferred(vifelse(mask, true, 2)) === vifelse(mask, Vec{L4,Int}(1), Vec{L4,Int}(2))
        @static if VERSION >= v"1.8"
            @test ifelse(mask, 1, 2.0) === vifelse(mask, 1, 2.0)
        end
        for op in (fma, muladd)
            @test op(42, 42, V4F64(v4f64)) ===
                op(V4F64(42), V4F64(42), V4F64(v4f64))
            @test op(42, V4F64(v4f64), V4F64(v4f64)) ===
                op(V4F64(42), V4F64(v4f64), V4F64(v4f64))
            @test op(V4F64(v4f64), 42, V4F64(v4f64)) ===
                op(V4F64(v4f64), V4F64(42), V4F64(v4f64))
            @test op(V4F64(v4f64), V4F64(v4f64), 42) ===
                op(V4F64(v4f64), V4F64(v4f64), V4F64(42))
            @test op(42, V4F64(v4f64), 42) ===
                op(V4F64(42), V4F64(v4f64), V4F64(42))
            @test op(V4F64(v4f64), 42, 42) ===
                op(V4F64(v4f64), V4F64(42), V4F64(42))
        end

        # promote_type, promote and convert
        for (A, B, C) in (
                (V4F64, Float64, V4F64), (V4F64, Int, V4F64),
                (V8I32, Int32, V8I32), (V8I32, Int64, Vec{L8,Int64}),
                (V8I32, Float32, Vec{L8,Float32}), (V8I32, Bool, V8I32),
                (Vec{L4,Bool}, Bool, Vec{L4,Bool}),
                (Vec{L4,Float32}, V4F64, V4F64),
                (Vec{L4,UInt8}, Vec{L4,Int8}, Vec{L4,UInt8}))
            @test promote_type(A, B) === C
            @test promote_type(B, A) === C
        end
        # No vector type when the lengths differ or the elements can't promote
        @test !(promote_type(V4F64, V8I32) <: Vec{L4})
        @test !(promote_type(Vec{L4,Ptr{Int}}, Int) <: Vec)
        @test @inferred(promote(V4F64(v4f64), 2)) === (V4F64(v4f64), V4F64(2))
        @test @inferred(promote(2.5, V8I32(v8i32))) ===
            (Vec{L8,Float64}(2.5), convert(Vec{L8,Float64}, V8I32(v8i32)))
        @test @inferred(convert(V4F64, 3)) === V4F64(3.0)
        @test @inferred(convert(Vec{L4,Int8}, 3)) === Vec{L4,Int8}(3)
        @test_throws InexactError convert(Vec{L4,Int8}, 300)
        @test_throws InexactError convert(Vec{L4,Int}, 1.5)
        @test eltype([V4F64(v4f64), 1]) === V4F64
        @test [V4F64(v4f64), 1][2] === V4F64(1)
    end

    @testset "Comparing vectors of different types" begin
        # As for arithmetic operators, comparing two vectors of different element types or
        # lengths is an error (`==` used to return `false`)
        a = Vec{4,Int32}((1, 2, 3, 4))
        b = Vec{4,Int64}((1, 2, 3, 4))
        for op in (==, !=, <, <=, >, >=, +)
            @test_throws MethodError op(a, b)
            @test_throws MethodError op(Vec{2,Float32}(1), Vec{2,Float64}(1))
            @test_throws MethodError op(Vec{2,Int}(1), Vec{4,Int}(1))
        end
        @test_throws MethodError isequal(a, b)
        a2 = collect(1.0:2.0)
        GC.@preserve a2 begin
            p = pointer(a2)
            @test_throws MethodError Vec((p, p)) == Vec((Ptr{Int}(p), Ptr{Int}(p)))
        end
        # Vectors of the same type, and a vector and a scalar, compare as before
        @test (a == a) === Vec(true, true, true, true)
        @test (a == 2) === Vec(false, true, false, false)
        @test (b != 2) === Vec(true, false, true, true)
    end

    @testset "Comparing tuples of Vecs" begin
        # `==` for Vecs returns a Vec{N,Bool}, so comparing collections of
        # Vecs throws a TypeError, for tuples as for arrays (#115)
        v = V8I32(v8i32)
        w = v + 1
        @test_throws TypeError [v, w] == [w, v]
        for (t1, t2) in [((v,), (w,)), ((v,), (v,)), ((v, w), (w, v)),
                         ((1, v), (1, w)), ((v, 1), (w, 2)), ((1,), (v,)), ((v,), (1,)),
                         ((missing, v), (1, w)),
                         ((ntuple(identity, 31)..., v), (ntuple(identity, 31)..., w)),
                         ((v, ntuple(identity, 31)...), (w, ntuple(identity, 31)...)),
                         (ntuple(_ -> v, 40), ntuple(_ -> w, 40))]
            @test_throws TypeError t1 == t2
            @test_throws TypeError t1 != t2
        end
        @test_throws TypeError (a=v,) == (a=w,)
        # An earlier element that differs decides before the Vecs are compared
        @test ((1, v) == (2, w)) === false
        # Tuples without Vecs are not affected
        @test ((1, 2.0, "a") == (1, 2.0, "a")) === true
        @test ((1, 2) == (1, 3)) === false
        @test ((1, missing) == (1, 2)) === missing
        @test ((missing, 1) == (2, 1)) === missing
        @test ((missing, 1) == (2, 3)) === false
        @test (ntuple(identity, 40) == ntuple(identity, 40)) === true
    end

    @testset "Reduction operations" begin

        for op in (maximum, minimum, sum, prod)
            @test op(V8I32(v8i32)) == op(v8i32) # Using `==` here because Base does slightly different promotions than us.
        end
        t = Vec(true, true, true, true)
        tf = Vec(true, false, true, false)
        f = Vec(false, false, false, false)
        @test all(t) == reduce(&, t) == true
        @test all(tf) == reduce(&, tf) == false
        @test any(f) == reduce(|, f) == false
        @test any(tf) == reduce(|, tf) == true
        @test sum(t) == reduce(+, t) == 4
        @test sum(tf) == reduce(+, tf) == 2
        @test sum(f) == reduce(+, f) == 0

        b64 = rand(Bool, 64)
        tf64 = Vec(b64...)
        @test sum(tf64) == sum(b64)

        b65 = rand(Bool, 65)
        tf65 = Vec(b65...)
        @test sum(tf65) == sum(b65)

        for op in (maximum, minimum, sum, prod)
            @test op(V4F64(v4f64)) === op(v4f64)
        end

        @test sum(Vec{3,Float64}(1)) === 3.0
        @test prod(Vec{5,Float64}(2)) === 32.0

        # Floating point reduce IEEEE # https://github.com/eschnett/SIMD.jl/issues/129
        if SIMD.Intrinsics.SUPPORTS_FMAXIMUM_FMINIMUM
            t = (1.0, 2.0, NaN, 0.5)
            tv = SIMD.Vec(t)

            @test isnan(reduce(min, t))
            @test isnan(reduce(min, tv))
        end
    end

    @testset "Load and store functions" begin

        global const arri32 = valloc(Int32, L8, 2*L8) do i i end
        for i in 1:length(arri32)-(L8-1)
            @test vload(V8I32, arri32, i) === V8I32(ntuple(j->i+j-1, L8))
        end
        for i in 1:L8:length(arri32)-(L8-1)
            @test vloada(V8I32, arri32, i) === V8I32(ntuple(j->i+j-1, L8))
        end
        for i in 1:L8:length(arri32)-(L8-1)
            @test vloada(V8I32, pointer(arri32) + sizeof(eltype(V8I32)) * (i-1)) === V8I32(ntuple(j->i+j-1, L8))
        end
        vstorea(V8I32(0), arri32, 1)
        vstore(V8I32(1), arri32, 2)
        for i in 1:length(arri32)
            @test arri32[i] == if i==1 0 elseif i<=(L8+1) 1 else i end
        end

        global const arrf64 = valloc(Float64, L4, 4*L4) do i i end
        global const arrbool = valloc(Bool, L8, 2*L8) do i isodd(i) end
        for i in 1:length(arrf64)-(L4-1)
            @test vload(V4F64, arrf64, i) === V4F64(ntuple(j->i+j-1, L4))
        end
        for i in 1:4:length(arrf64)-(L4-1)
            @test vloada(V4F64, arrf64, i) === V4F64(ntuple(j->i+j-1, L4))
        end
        for i in 1:4:length(arrf64)-(L4-1)
            @test vloada(V4F64, pointer(arrf64) + sizeof(eltype(V4F64)) * (i-1)) === V4F64(ntuple(j->i+j-1, L4))
        end
        vstorea(V4F64(0), arrf64, 1)
        vstore(V4F64(1), arrf64, 2)
        for i in 1:length(arrf64)
            @test arrf64[i] == if i==1 0 elseif i<=(L4+1) 1 else i end
        end


    end

    @testset "Load and store functions with multi-dimensional arrays" begin
        # The functions take a linear index into arrays of any dimension (issue #97)
        X = Float64.(reshape(1:32, 4, 8))
        A3 = Int32.(reshape(1:24, 2, 3, 4))
        Xv = view(copy(X), :, 2:3)      # a FastContiguousSubArray
        @test Xv isa Base.FastContiguousSubArray
        Xr = reinterpret(Float32, ComplexF32.(reshape(1:6, 3, 2), 0))
        for a in (X, A3, Xv, Xr)
            T = eltype(a)
            V = Vec{4,T}
            n = length(a)
            mask = Vec(true, false, true, false)
            for i in (1, 2, n - 3)
                @test vload(V, a, i) === V(ntuple(k -> a[i + k - 1], 4))
                @test vload(V, a, i, mask) === V(ntuple(k -> isodd(k) ? a[i + k - 1] : zero(T), 4))
                @test vloadx(a, i, mask) === V((a[i], zero(T), a[i + 1], zero(T)))
                @test vload_prefix(V, a, i, 3) === V((a[i], a[i + 1], a[i + 2], zero(T)))
            end
            # Aligned accesses need an index whose address is aligned to the vector size
            aligned_index(a) = findfirst(i -> UInt(pointer(a, i)) % sizeof(V) == 0, 1:(n - 3))
            ia = aligned_index(a)
            @test ia !== nothing
            @test vloada(V, a, ia) === vload(V, a, ia)
            @test vloadnt(V, a, ia) === vload(V, a, ia)
            @test @inbounds(vload(Vec{2,T}, a, n - 1)) === Vec{2,T}((a[n - 1], a[n]))
            @test_throws BoundsError vload(V, a, n - 2)
            @test_throws BoundsError vload(V, a, 0)
            @test_throws ArgumentError vload(V, a, true)
            idx = Vec(1, 3, n - 1, n)
            @test vgather(a, idx) === V(ntuple(k -> a[idx[k]], 4))
            @test vgather(a, convert(Vec{4,Int32}, idx)) === vgather(a, idx)
            @test vgather(a, idx, mask) === V((a[1], zero(T), a[n - 1], zero(T)))
            @test_throws BoundsError vgather(a, Vec(1, 2, 3, n + 1))

            b = copy(a)
            @test vstore(V(ntuple(T, 4)), b, 2) === b
            @test b[1:5] == [a[1], 1, 2, 3, 4]
            @test b[6:end] == a[6:end]
            b = copy(a)
            ib = aligned_index(b)
            vstorea(V(ntuple(T, 4)), b, ib)
            @test b[ib:(ib + 3)] == 1:4
            b = copy(a)
            vstore(V(ntuple(T, 4)), b, n - 3, mask)
            @test b[n-3:n] == [1, a[n - 2], 3, a[n]]
            b = copy(a)
            vstorec(V(ntuple(T, 4)), b, 2, mask)
            @test b[1:4] == [a[1], 1, 3, a[4]]
            b = copy(a)
            @test vstore_prefix(V(ntuple(T, 4)), b, n - 1, 2) === b
            @test b[n-2:n] == [a[n - 2], 1, 2]
            @test_throws BoundsError vstore(V(0), copy(a), n - 2)
            b = copy(a)
            vscatter(V(ntuple(T, 4)), b, idx)
            @test b[[1, 3, n - 1, n]] == 1:4
            b = copy(a)
            vscatter(V(ntuple(T, 4)), b, idx, mask)
            @test b[[1, 3, n - 1, n]] == [1, a[3], 3, a[n]]
            @test_throws BoundsError vscatter(V(0), copy(a), Vec(1, 2, 3, n + 1))
        end
        # Non-contiguous arrays are not supported
        @test_throws MethodError vload(Vec{2,Float64}, view(X, 1:2, 2:3), 1)
    end

    @testset "Load and store with pointers" begin
        for T in [UInt16, Float64], bytes_per_vec in [32, 64]
            N = bytes_per_vec ÷ sizeof(T)
            V = Vec{N,T}
            vec1 = V(ntuple(n->n, N))
            vec2 = V(ntuple(n->n+N, N))
            arr = valloc(T, N, 2*N) do _ 0 end
            ptr = pointer(arr)
            mask = Vec{N,Bool}(ntuple(n->(n & 1), N))

            for (l,s) in zip([vload, vloada, vloadnt], [vstore, vstorea, vstorent])
                s(vec1, arr, 1)
                s(vec2, arr, 1+N)
                @test l(V, arr, 1) === vec1
                @test l(V, arr, 1+N) === vec2
                s(vec2, arr, 1)
                s(vec1, arr, 1+N)
                @test l(V, arr, 1) === vec2
                @test l(V, arr, 1+N) === vec1
                s(vec1, arr, 1, mask)
                @test l(V, arr, 1) !== vec1
                @test l(V, arr, 1) !== vec2
                @test l(V, arr, 1) === l(V, arr, 1, mask) + l(V, arr, 1, ~mask)

                s(vec1, ptr)
                s(vec2, ptr + sizeof(T) * N)
                @test l(V, ptr) === vec1
                @test l(V, ptr + sizeof(T) * N) === vec2
                s(vec2, ptr)
                s(vec1, ptr + sizeof(T) * N)
                @test l(V, ptr) === vec2
                @test l(V, ptr + sizeof(T) * N) === vec1
                s(vec1, ptr, mask)
                @test l(V, ptr) !== vec1
                @test l(V, ptr) !== vec2
                @test l(V, ptr) === l(V, ptr, mask) + l(V, ptr, ~mask)
            end
        end
    end

    @testset "Pointer arithmetic with narrow offsets" begin
        # A pointer whose high bits are set; it is never dereferenced
        p = Ptr{Float64}(UInt(0x12345678) << (Sys.WORD_SIZE - 32))
        pv = Vec((p, p))
        for I in (Int8, Int16, Int32, Int64)
            off = Vec{2,I}((8, -8))
            expected = Vec((p + 8, p - 8))
            @test p + off === expected
            @test off + p === expected
            @test p - off === Vec((p - 8, p + 8))
            @test pv + off === expected
            @test off + pv === expected
            @test pv - off === Vec((p - 8, p + 8))
        end
        for U in (UInt8, UInt16, UInt32, UInt64)
            off = Vec{2,U}((8, 16))
            @test p + off === Vec((p + 8, p + 16))
            @test pv - off === Vec((p - 8, p - 16))
        end

        # Indexing an array with narrow integer indices (#133)
        a = collect(1.0:8.0)
        for I in (Int8, Int16, Int32, UInt8, UInt16, UInt32)
            idx = Vec{4,I}((1, 3, 8, 2))
            @test a[idx] === Vec((1.0, 3.0, 8.0, 2.0))
            b = zeros(8)
            b[idx] = Vec((10.0, 30.0, 80.0, 20.0))
            @test b == [10.0, 20.0, 30.0, 0.0, 0.0, 0.0, 0.0, 80.0]
        end
        if is_checking_bounds
            @test_throws BoundsError a[Vec{4,Int32}((1, 2, 3, 9))]
        end

        # The byte offsets do not fit into the index type
        X = reshape(collect(1.0:200.0), 100, 2)
        for I in (Int8, Int16, Int32, UInt8, UInt16, UInt32)
            idx = Vec{4,I}((1, 16, 33, 100))
            @test X[idx, 2] === Vec((101.0, 116.0, 133.0, 200.0))
            @test vgather(X, idx) === Vec((1.0, 16.0, 33.0, 100.0))
            Y = zeros(100, 2)
            Y[idx, 2] = Vec((1.0, 2.0, 3.0, 4.0))
            @test Y[[1, 16, 33, 100], 2] == 1:4
            @test count(!iszero, Y) == 4
        end

        # The element size must be part of the `getelementptr`, and not multiplied separately.
        # Otherwise, LLVM does not use gather instructions with 32-bit indices.
        ir = llvm_ir(SIMD._get_vec_pointers, (p, Vec{4,Int32}((1, 2, 3, 4))))
        @test occursin(r"getelementptr (inbounds )?double", ir)
        @test !occursin(r"\b(shl|mul)\b", ir)
    end

    @testset "Vectors of pointers" begin
        a = collect(1.0:8.0)
        GC.@preserve a begin
            p = pointer(a)
            pv = Vec((p, p + 8))
            qv = Vec((p + 8, p + 8))
            m = Vec(true, false)

            # Construction, element access, select and shuffles
            @test Tuple(Vec{2,Ptr{Float64}}(p)) === (p, p)
            @test Tuple(Vec{2,Ptr{Float64}}(UInt(0))) === (Ptr{Float64}(0), Ptr{Float64}(0))
            @test (pv[1], pv[2]) === (p, p + 8)
            @test Tuple(Base.setindex(pv, p + 16, 1)) === (p + 16, p + 8)
            @test Tuple(vifelse(m, pv, qv)) === (p, p + 8)
            @test Tuple(shufflevector(pv, Val((1, 0)))) === (p + 8, p)
            @test Tuple(shufflevector(pv, qv, Val((0, 3)))) === (p, p + 8)

            # Comparisons are elementwise and compare addresses
            @test (pv == qv) === Vec(false, true)
            @test (pv != qv) === Vec(true, false)
            @test (pv < qv) === Vec(true, false)
            @test (pv <= qv) === Vec(true, true)
            @test (pv > qv) === Vec(false, false)
            @test (pv >= qv) === Vec(false, true)
            # also with a single pointer, on either side
            @test (pv == p) === Vec(true, false)
            @test (pv != p) === Vec(false, true)
            @test (pv < p + 8) === Vec(true, false)
            @test (pv <= p) === Vec(true, false)
            @test (pv > p) === Vec(false, true)
            @test (pv >= p + 8) === Vec(false, true)
            @test (p + 8 == pv) === Vec(false, true)
            @test (p < pv) === Vec(false, true)
            @test (p + 8 <= pv) === Vec(false, true)
            @test (p > pv) === Vec(false, false)

            # Reinterpretation to and from integers
            u = reinterpret(Vec{2,UInt}, pv)
            @test Tuple(u) === (UInt(p), UInt(p + 8))
            @test reinterpret(Vec{2,Ptr{Float64}}, u) === pv
            @test Tuple(reinterpret(Vec{2,Ptr{Int}}, pv)) === (Ptr{Int}(p), Ptr{Int}(p + 8))
            @test reinterpret(Vec{2*sizeof(Int)÷4,UInt32}, pv) ===
                reinterpret(Vec{2*sizeof(Int)÷4,UInt32}, u)

            # Loads and stores of pointers
            ps = [p, p + 8, p + 16, p + 24]
            @test Tuple(vload(Vec{2,Ptr{Float64}}, ps, 2)) === (p + 8, p + 16)
            @test vload(Vec{2,Ptr{Float64}}, ps, 1, m)[1] === p
            qs = fill(Ptr{Float64}(0), 4)
            vstore(pv, qs, 1)
            vstore(qv, qs, 3, m)
            @test qs == [p, p + 8, p + 8, Ptr{Float64}(0)]

            # Gather through a vector of pointers
            @test vgather(pv) === Vec(1.0, 2.0)
        end

        # GPU pointers
        lp1 = reinterpret(Core.LLVMPtr{Float64,1}, UInt(0x1000))
        lp2 = reinterpret(Core.LLVMPtr{Float64,1}, UInt(0x1008))
        lv = Vec((lp1, lp2))
        @test Tuple(Vec{2,Core.LLVMPtr{Float64,1}}(lp1)) === (lp1, lp1)
        @test lv[2] === lp2
        @test Tuple(vifelse(Vec(true, false), lv, Vec((lp2, lp1)))) === (lp1, lp1)
        @test (lv == Vec((lp1, lp1))) === Vec(true, false)
        @test (lv < Vec((lp2, lp2))) === Vec(true, false)
        @test (lv == lp1) === Vec(true, false)
        @test (lv <= lp1) === Vec(true, false)
        @test (lp1 < lv) === Vec(false, true)
        @test (lv >= lp2) === Vec(false, true)
        @test Tuple(reinterpret(Vec{2,UInt}, lv)) === (UInt(0x1000), UInt(0x1008))
        @test reinterpret(Vec{2,Core.LLVMPtr{Float64,1}}, reinterpret(Vec{2,UInt}, lv)) === lv
    end

    @testset "Prefix masks, loads and stores" begin
        for N in (1, 2, 3, 4, 7, 8, 16, 32, 64)
            for n in (typemin(Int), -1, 0, 1, N - 1, N, N + 1, typemax(Int))
                @test Tuple(prefix_mask(Val(N), n)) === ntuple(i -> i <= n, N)
            end
        end
        @test prefix_mask(Val(4), Int8(2)) === Vec(true, true, false, false)
        @test prefix_mask(Val(4), UInt8(3)) === Vec(true, true, true, false)
        @test prefix_mask(Val(4), typemax(UInt64)) === Vec(true, true, true, true)
        @test prefix_mask(Val(4), Int128(-1)) === Vec(false, false, false, false)

        # Only the first `n` elements are read or written
        T = Float32
        N = 8
        x = Vec(ntuple(T, N))
        for n in (typemin(Int), -1, 0, 1, 3, N, N + 1), P in (Ptr{T}, Core.LLVMPtr{T,0})
            k = clamp(n, 0, N)
            a = T.(1:N)
            b = fill(T(-1), N)
            GC.@preserve a b begin
                @test vload_prefix(Vec{N,T}, reinterpret(P, pointer(a)), n) ===
                    Vec(ntuple(i -> i <= k ? T(i) : zero(T), N))
                vstore_prefix(x, reinterpret(P, pointer(b)), n)
            end
            @test b == [i <= k ? T(i) : T(-1) for i in 1:N]
        end

        # With an array, only the accessed elements `a[i:i+k-1]` are bounds checked
        len = 10
        a = Float64.(1:len)
        x = Vec(-1.0, -2.0, -3.0, -4.0)
        loadib(a, i, n) = @inbounds vload_prefix(Vec{4,Float64}, a, i, n)
        storeib!(a, i, n) = @inbounds vstore_prefix(x, a, i, n)
        for i in -2:len+2, n in (typemin(Int), -1, 0, 1, 2, 3, 4, 5, typemax(Int))
            k = clamp(n, 0, 4)
            elts = i:(i + k - 1)
            want = Vec(ntuple(l -> l <= k ? Float64(i + l - 1) : 0.0, 4))
            if all(e -> 1 <= e <= len, elts)
                stored = copy(a)
                stored[elts] = [x[l] for l in 1:k]
                @test vload_prefix(Vec{4,Float64}, a, i, n) === want
                @test loadib(a, i, n) === want
                b = copy(a)
                @test vstore_prefix(x, b, i, n) === b
                @test b == stored
                b = copy(a)
                storeib!(b, i, n)
                @test b == stored
            else
                @test_throws BoundsError vload_prefix(Vec{4,Float64}, a, i, n)
                @test_throws BoundsError vstore_prefix(x, copy(a), i, n)
            end
        end
        v = view(a, 3:9)                # 7 elements
        @test vload_prefix(Vec{4,Float64}, v, 6, 2) === Vec(8.0, 9.0, 0.0, 0.0)
        @test_throws BoundsError vload_prefix(Vec{4,Float64}, v, 6, 3)
    end

    @testset "fastmath" begin
        v = Vec(1.0,2.0,3.0,4.0)
        @test all(Tuple(@fastmath v+v) .≈ Tuple(v+v))
        @test all(Tuple(@fastmath v+1.0) .≈ Tuple(v+1.0))
        @test all(Tuple(@fastmath 1.0+v) .≈ Tuple(1.0+v))
        @test all(Tuple(@fastmath -v) .≈ Tuple(-v))
        f = v -> @fastmath v + v
        # Test that v+v is rewritten as v * 2.0 (change test if optimization changes)
        @test occursin(r"fmul fast <4 x double> %[^%,]*,.*double 2\.000000e\+00", llvm_ir(f, (v,)))

        a = Vec{8, Int32}(0)
        @test all((@fastmath a + a) == a)

        # `gt_fast` and `ge_fast` exist only in Julia >= 1.10
        for (op, fast_name) in ((>, :gt_fast), (>=, :ge_fast), (!=, :ne_fast))
            isdefined(Base.FastMath, fast_name) || continue
            fast_op = getfield(Base.FastMath, fast_name)
            @test Tuple(fast_op(v, 2.0)) === map(x -> op(x, 2.0), Tuple(v))
        end
        @test occursin("fcmp fast une", llvm_ir((x, y) -> @fastmath(x != y), (v, v)))
    end

    @testset "Reshaped arrays" begin
        # Reshaped arrays with a contiguous parent (#118)
        lane = VecRange{4}(0)
        m = reshape(collect(1.0:25.0), 5, 5)
        GC.@preserve m begin
            # The example from #118: a reshaped reinterpreted matrix
            c = vec(reinterpret(UInt8, m))
            bytes(x) = Vec{4,UInt8}(Tuple(reinterpret(UInt8, [x])[1:4]))
            @test vload(Vec{4,UInt8}, c, 1) === bytes(1.0)
            @test c[9 + lane] === bytes(2.0)
            @test vload_prefix(Vec{4,UInt8}, c, 9, 2) === Vec{4,UInt8}((bytes(2.0)[1], bytes(2.0)[2], 0, 0))

            # A reshaped contiguous view
            w = vec(view(m, :, 2:3))
            @test w isa Base.ReshapedArray
            @test vload(Vec{4,Float64}, w, 1) === Vec(6.0, 7.0, 8.0, 9.0)
            @test w[2 + lane] === Vec(7.0, 8.0, 9.0, 10.0)
            @test vgather(w, Vec(1, 10)) === Vec(6.0, 15.0)
            @test w[Vec(2, 3)] === Vec(7.0, 8.0)
            vstore(Vec(0.0, 0.0, 0.0, 0.0), w, 3)
            @test m[:, 2] == [6.0, 7.0, 0.0, 0.0, 0.0]
            w[3 + lane] = Vec(8.0, 9.0, 10.0, 11.0)
            @test m[:, 2:3] == reshape(6.0:15.0, 5, 2)
            vscatter(Vec(-1.0, -2.0), w, Vec(1, 10))
            @test (m[1, 2], m[5, 3]) === (-1.0, -2.0)
            if is_checking_bounds
                @test_throws BoundsError w[8 + lane]
            end

            # Multi-dimensional reshapes
            rv = reshape(view(collect(1.0:20.0), 3:18), 4, 4)
            @test rv[1 + lane, 2] === Vec(7.0, 8.0, 9.0, 10.0)
            @test rv[1 + lane, 3, Vec(true, false, true, false)] === Vec(11.0, 0.0, 13.0, 0.0)
            @test rv[Vec(1, 4), 3] === Vec(11.0, 14.0)
            rr = reshape(reinterpret(UInt32, collect(UInt64(1):UInt64(8))), 4, 4)
            @test rr[1 + lane, 2] === Vec{4,UInt32}((3, 0, 4, 0))
        end

        # A reshaped array whose parent is not contiguous is not supported
        @test_throws MethodError vload(Vec{4,Float64}, reshape(view(m, 1:3, :), 15), 1)
    end

    @testset "Gather and scatter function" begin
        for (arr, VT) in [(arri32, V8I32), (arrf64, V4F64)]
            arr .= 1:length(arr)
            idxarr = floor.(Int, range(1, stop=length(arr), length=length(VT)))

            idx = Vec(Tuple(idxarr))
            @test vgather(arr, idx) === convert(VT, idx)
            @test vgathera(arr, idx) === convert(VT, idx)
            @test arr[idx] === convert(VT, idx)

            # Masked gather
            maskarr = zeros(Bool, length(VT))
            for i in 1:length(VT)
                maskarr[i] = true
                mask = Vec(Tuple(maskarr))
                @test vgather(arr, idx, mask) === VT(Tuple(idxarr .* maskarr))
                @test vgathera(arr, idx, mask) === VT(Tuple(idxarr .* maskarr))
                @test arr[idx, mask] === VT(Tuple(idxarr .* maskarr))
            end

            # Scatter
            varr = convert.(eltype(VT), idxarr .* 123)
            v = Vec(Tuple(varr))

            vscatter(v, fill!(arr, 0), idx)
            @test arr[idxarr] == varr
            vscattera(v, fill!(arr, 0), idx)
            @test arr[idxarr] == varr
            fill!(arr, 0)
            arr[idx] = v
            @test arr[idxarr] == varr

            # Masked scatter
            maskarr = zeros(Bool, length(VT))
            for i in 1:length(VT)
                maskarr[i] = true
                mask = Vec(Tuple(maskarr))
                vscatter(v, fill!(arr, 0), idx, mask)
                @test arr[idxarr] == varr .* maskarr
                vscattera(v, fill!(arr, 0), idx, mask)
                @test arr[idxarr] == varr .* maskarr
                fill!(arr, 0)
                arr[idx, mask] = v
                @test arr[idxarr] == varr .* maskarr
            end

            @testset "multi-dimensional array" begin
                # Create an arbitrary matrix whose the beginning part
                # is identical to `arr`:
                m = 5
                n = cld(length(arr), m)
                mat = zeros(eltype(arr), m, n)
                mat[1:length(arr)] .= arr

                # Valid index for the first column:
                idx1arr = [1, 3, 4, 5]
                idx1 = Vec(Tuple(idx1arr))
                @assert minimum(idx1arr) >= 1
                @assert minimum(idx1arr) <= m
                VT1 = Vec{4,eltype(VT)}
                v1arr = [111, 222, 333, 444]
                v1 = VT1(Tuple(v1arr))
                @assert length(v1arr) == length(idx1arr)

                @testset "no mask" begin
                    @test mat[idx] === VT(Tuple(mat[idxarr]))
                    @test mat[idx1, 1] === VT1(Tuple(mat[idx1arr, 1]))

                    @testset "scatter" begin
                        @testset "y[idx] = v" begin
                            y = zero(mat)
                            y[idx] = v
                            @test y[idxarr] == varr
                        end
                        @testset "y[idx1, 1] = v" begin
                            y = zero(mat)
                            y[idx1, 1] = v1
                            @test y[idx1arr, 1] == v1arr
                        end
                    end
                end

                @testset "mask[$i] == true (1D access)" for i in 1:length(VT)
                    maskarr = zeros(Bool, length(VT))
                    mask = Vec(Tuple(maskarr))

                    y = zero(mat)
                    y[idx, mask] = v
                    @test y[idxarr] == varr .* maskarr
                end

                @testset "mask[$i] == true (2D access)" for i in 1:length(idx1arr)
                    maskarr = zeros(Bool, length(idx1arr))
                    mask = Vec(Tuple(maskarr))
                    @test mat[idx1, 1, mask] === VT1(Tuple(idx1arr .* maskarr))

                    y = zero(mat)
                    y[idx1, 1, mask] = v1
                    @test y[idx1arr, 1] == v1arr .* maskarr
                end
            end
        end

        # Test Bool gather/scatter operations (issue #150)
        @testset "Bool gather and scatter" begin
            V8BOOL = Vec{L8,Bool}
            arrbool .= [isodd(i) for i in 1:length(arrbool)]
            idxarr = floor.(Int, range(1, stop=length(arrbool), length=L8))

            idx = Vec(Tuple(idxarr))
            expected_vals = [arrbool[i] for i in idxarr]
            expected_vec = V8BOOL(Tuple(expected_vals))

            @test vgather(arrbool, idx) === expected_vec
            @test vgathera(arrbool, idx) === expected_vec
            @test arrbool[idx] === expected_vec

            # Masked gather for Bool
            maskarr = zeros(Bool, L8)
            for i in 1:L8
                maskarr[i] = true
                mask = Vec(Tuple(maskarr))
                expected_masked = V8BOOL(Tuple(expected_vals .* maskarr))
                @test vgather(arrbool, idx, mask) === expected_masked
                @test vgathera(arrbool, idx, mask) === expected_masked
                @test arrbool[idx, mask] === expected_masked
            end

            # Scatter for Bool
            varr = [isodd(i*3) for i in 1:L8]  # Different pattern for scatter
            v = Vec(Tuple(varr))

            vscatter(v, fill!(arrbool, false), idx)
            @test [arrbool[i] for i in idxarr] == varr
            vscattera(v, fill!(arrbool, false), idx)
            @test [arrbool[i] for i in idxarr] == varr
            fill!(arrbool, false)
            arrbool[idx] = v
            @test [arrbool[i] for i in idxarr] == varr

            # Masked scatter for Bool
            maskarr = zeros(Bool, L8)
            for i in 1:L8
                maskarr[i] = true
                mask = Vec(Tuple(maskarr))
                vscatter(v, fill!(arrbool, false), idx, mask)
                @test [arrbool[i] for i in idxarr] == varr .* maskarr
                vscattera(v, fill!(arrbool, false), idx, mask)
                @test [arrbool[i] for i in idxarr] == varr .* maskarr
                fill!(arrbool, false)
                arrbool[idx, mask] = v
                @test [arrbool[i] for i in idxarr] == varr .* maskarr
            end
        end
    end

    @testset "expandload" begin
        if Base.libllvm_version >= v"9" || Sys.CPU_NAME == "skylake"
            for arr in [arri32, arrf64]
                VT = Vec{4,eltype(arr)}
                arr .= 1:length(arr)
                @test vloadx(arr, 1, Vec((true, false, false, true))) === VT((1, 0, 0, 2))
                @test vloadx(arr, 1, Vec((true, false, true, false))) === VT((1, 0, 2, 0))
                @test vloadx(arr, 1, Vec((true, true, false, false))) === VT((1, 2, 0, 0))
                @test vloadx(arr, 1, Vec((true, false, false, false))) === VT((1, 0, 0, 0))
                @test vloadx(arr, 1, Vec((false, false, false, false))) === VT((0, 0, 0, 0))
            end
        else
            @info "Skipping tests for `expandload`" Base.libllvm_version Sys.CPU_NAME
        end
    end

    @testset "compressstore" begin
        if Base.libllvm_version >= v"9" || Sys.CPU_NAME == "skylake"
            for arr in [arri32, arrf64]
                VT = Vec{4,eltype(arr)}
                arr .= 1:length(arr)
                x = VT(Tuple(arr[1:4]))
                @test vstorec(x, zero(arr), 1, Vec((true, false, false, true))) ==
                    [[arr[1], arr[4]]; zero(arr)[3:end]]
                @test vstorec(x, zero(arr), 1, Vec((true, false, true, false))) ==
                    [[arr[1], arr[3]]; zero(arr)[3:end]]
                @test vstorec(x, zero(arr), 1, Vec((true, true, false, false))) ==
                    [[arr[1], arr[2]]; zero(arr)[3:end]]
                @test vstorec(x, zero(arr), 1, Vec((true, false, false, false))) ==
                    [[arr[1]]; zero(arr)[2:end]]
                @test vstorec(x, zero(arr), 1, Vec((false, false, false, false))) ==
                    zero(arr)
            end
        else
            @info "Skipping tests for `compressstore`" Base.libllvm_version Sys.CPU_NAME
        end
    end

    @testset "Index-based load/store with other dense arrays" begin
        # Any DenseArray, not only Array (#121)
        a = TestDenseArray(collect(1.0:16.0))
        m = TestDenseArray(reshape(collect(1.0:16.0), 4, 4))
        lane = VecRange{4}(0)
        mask = Vec(true, false, true, false)
        GC.@preserve a m begin
            @test a[1 + lane] === Vec(1.0, 2.0, 3.0, 4.0)
            @test a[3 + lane] === Vec(3.0, 4.0, 5.0, 6.0)
            @test a[1 + lane, mask] === Vec(1.0, 0.0, 3.0, 0.0)
            a[5 + lane] = Vec(0.0, 0.0, 0.0, 0.0)
            @test a.data[4:9] == [4.0, 0.0, 0.0, 0.0, 0.0, 9.0]
            a[5 + lane, mask] = Vec(1.0, 1.0, 1.0, 1.0)
            @test a.data[5:8] == [1.0, 0.0, 1.0, 0.0]
            @test a[Vec(1, 3)] === Vec(1.0, 3.0)
            @test m[1 + lane, 2] === Vec(5.0, 6.0, 7.0, 8.0)
            @test m[1 + lane, 3, mask] === Vec(9.0, 0.0, 11.0, 0.0)
            m[1 + lane, 4] = Vec(0.0, 0.0, 0.0, 0.0)
            @test m.data[:, 4] == zeros(4)
            @test m[Vec(1, 2), 3] === Vec(9.0, 10.0)
            if is_checking_bounds
                @test_throws BoundsError a[14 + lane]
                @test_throws BoundsError m[1 + lane, 5]
            end
        end
    end

    @testset "Index-based load/store" begin
        for (arr, VT) in [(arri32, V8I32), (arrf64, V4F64)]
            @testset "Vector ($VT)" begin
                fill!(arr.parent, 0)
                arr .= 1:length(arr)
                idx = VecRange{length(VT)}(1)
                @test arr[idx] === VT(Tuple(1:length(VT)))

                maskarr = zeros(Bool, length(VT))
                maskarr[1] = true
                mask = Vec(Tuple(maskarr))
                varr = zeros(length(VT))
                varr[1] = 1
                @test arr[idx, mask] === VT(Tuple(varr))

                @test_throws ArgumentError arr[idx, 1]
                @test_throws ArgumentError arr[idx, 1, mask]
                @test_throws ArgumentError arr[idx, mask, 1]
                @test_throws ArgumentError arr[idx, 1, mask, 1]

                lane = VecRange{length(VT)}(0)
                @test_throws BoundsError arr[lane]
                @test_throws BoundsError arr[lane + end]

                # Out-of-bound access (OK with valloc)
                slice = LinearIndices(arr)[end-length(VT)+2:end]
                varr = zeros(length(VT))
                varr[1:length(slice)] .= arr[slice]
                i = lane + first(slice)
                @test_throws BoundsError arr[i]
                f(x, i) = @inbounds x[i]
                if !is_checking_bounds
                    @test f(arr, i) === VT(Tuple(varr))
                end
            end

            arr .= 1:length(arr)
            @testset "$name" for (name, mat) in [
                        ("Matrix ($VT)", repeat(arr, outer=(1, 3))),
                        ("Matrix ($VT) with non-strided row",
                         view(repeat(arr, outer=(1, 5)), :, [2, 1, 5])),
                    ]
                idx = VecRange{length(VT)}(1)
                @test mat[idx, 1] === VT(Tuple(1:length(VT)))
                @test mat[idx, 2] === VT(Tuple(1:length(VT)))
                if mat isa SIMD.FastContiguousArray
                    @test mat[idx] === VT(Tuple(1:length(VT)))
                else
                    err = try
                        mat[idx]
                        nothing
                    catch err
                        err
                    end
                    @test err isa ArgumentError
                    @test occursin(
                        "Exactly 2 (non-mask) indices have to be specified.",
                        sprint(showerror, err))
                end

                maskarr = zeros(Bool, length(VT))
                maskarr[1] = true
                mask = Vec(Tuple(maskarr))
                varr = zeros(length(VT))
                varr[1] = 1
                @test mat[idx, 1, mask] === VT(Tuple(varr))
                if mat isa SIMD.FastContiguousArray
                    @test mat[idx, mask] === VT(Tuple(varr))
                else
                    err = try
                        mat[idx]
                        nothing
                    catch err
                        err
                    end
                    @test err isa ArgumentError
                    @test occursin(
                        "Exactly 2 (non-mask) indices have to be specified.",
                        sprint(showerror, err))
                end

                @test_throws ArgumentError mat[idx, 1, 1]
                @test_throws ArgumentError mat[idx, 1, 1, mask]
                @test_throws ArgumentError mat[idx, mask, 1]
                @test_throws ArgumentError mat[idx, 1, mask, 1]

                lane = VecRange{length(VT)}(0)
                @test_throws BoundsError mat[lane, 1]
                @test_throws BoundsError mat[lane + end, 1]
                if mat isa SIMD.FastContiguousArray
                    @test_throws BoundsError mat[lane + end]
                else
                    err = try
                        mat[lane + end]
                        nothing
                    catch err
                        err
                    end
                    @test err isa ArgumentError
                    @test occursin(
                        "Exactly 2 (non-mask) indices have to be specified.",
                        sprint(showerror, err))
                end

                # Out-of-bound access
                varr = collect(1:length(VT))
                i = lane + size(mat, 1) + 1
                @test_throws BoundsError mat[i, 1]
                f(x, i) = @inbounds x[i, 1]
                if !is_checking_bounds
                    @test f(mat, i) === VT(Tuple(varr))
                end
            end

            @testset "3D array ($VT)" begin
                arr .= 1:length(arr)
                arr3d = repeat(arr, outer=(1, 3, 5))
                idx = VecRange{length(VT)}(1)
                @test arr3d[idx, 1, 1] === VT(Tuple(1:length(VT)))
                @test arr3d[idx, 2, 1] === VT(Tuple(1:length(VT)))
                @test arr3d[idx, 1, 2] === VT(Tuple(1:length(VT)))
                @test arr3d[idx] === VT(Tuple(1:length(VT)))

                maskarr = zeros(Bool, length(VT))
                maskarr[1] = true
                mask = Vec(Tuple(maskarr))
                varr = zeros(length(VT))
                varr[1] = 1
                @test arr3d[idx, 1, 1, mask] === VT(Tuple(varr))
                @test arr3d[idx, mask] === VT(Tuple(varr))

                @test_throws ArgumentError arr3d[idx, 1, 1, 1]
                @test_throws ArgumentError arr3d[idx, 1, 1, 1, mask]
                @test_throws ArgumentError arr3d[idx, mask, 1]
                @test_throws ArgumentError arr3d[idx, 1, mask, 1]

                lane = VecRange{length(VT)}(0)
                @test_throws BoundsError arr3d[lane, 1, 1]
                @test_throws BoundsError arr3d[lane + end, 1, 1]
                @test_throws BoundsError arr3d[lane + end]

                # Out-of-bound access
                varr = collect(1:length(VT))
                i = lane + size(arr3d, 1) + 1
                @test_throws BoundsError arr3d[i, 1, 1]
                f(x, i) = @inbounds x[i, 1, 1]
                if !is_checking_bounds
                    @test f(arr3d, i) === VT(Tuple(varr))
                end
            end
        end

        let a = zeros(Float32,8), M = zeros(Float64,8,2)

            a[Vec{4,Int}((8,4,3,1))] = 1
            @test a == Float32[1, 0, 1, 1, 0, 0, 0, 1]

            a[VecRange{4}(5)] = 2
            @test a == Float32[1, 0, 1, 1, 2, 2, 2, 2]

            M[Vec{4,Int}((8,4,3,1)), 2] = 1
            @test M == Float64[0 1
                               0 0
                               0 1
                               0 1
                               0 0
                               0 0
                               0 0
                               0 1]

            M[VecRange{4}(5), 2] = 2
            @test M == Float64[0 1
                               0 0
                               0 1
                               0 1
                               0 2
                               0 2
                               0 2
                               0 2]
        end

    end

    @testset "Real-world examples" begin

        function vadd!(xs::AbstractArray{T,1}, ys::AbstractArray{T,1},
                       ::Type{Vec{N,T}}) where {N,T}
            @assert length(ys) == length(xs)
            @assert length(xs) % N == 0
            lane = VecRange{N}(0)
            @inbounds for i in 1:N:length(xs)
                xs[lane + i] += ys[lane + i]
            end
        end

        let xs = valloc(Float64, L4, 4*L4) do i i end,
            ys = valloc(Float64, L4, 4*L4) do i 1 end
            vadd!(xs, ys, V4F64)
            @test xs == Float64[i+1 for i in 1:(4*L4)]
            # @code_native vadd!(xs, ys, V4F64)

            ir = llvm_ir(vadd!, (xs, ys, V4F64))
            @test occursin(r"( load <4 x double>.*){2}"s, ir)
            @test occursin(" store <4 x double>", ir)
            @test occursin(" fadd <4 x double>", ir)
        end

        function vsum(xs::AbstractArray{T,1}, ::Type{Vec{N,T}}) where {N,T}
            @assert length(xs) % N == 0
            sv = Vec{N,T}(0)
            lane = VecRange{N}(0)
            @inbounds for i in 1:N:length(xs)
                sv += xs[lane + i]
            end
            sum(sv)
        end

        let xs = valloc(Float64, L4, 4*L4) do i i end
            s = vsum(xs, V4F64)
            @test s === (x->(x^2+x)/2)(Float64(4*L4))
            # @code_native vsum(xs, V4F64)

            ir = llvm_ir(vsum, (xs, V4F64))
            @test occursin(" load <4 x double>", ir)
            @test occursin(" fadd <4 x double>", ir)
            # @test occursin(r"( shufflevector <4 x double>.*){2}"s, ir)
        end

        function vadd_masked!(xs::AbstractArray{T,1}, ys::AbstractArray{T,1},
                              ::Type{Vec{N,T}}) where {N, T}
            @assert length(ys) == length(xs)
            limit = length(xs) - (N-1)
            vlimit = Vec(ntuple(i -> length(xs) - i + 1, Val(N)))
            lane = VecRange{N}(0)
            @inbounds for i in 1:N:length(xs)
                if i <= limit
                    xs[lane + i] += ys[lane + i]
                else
                    mask = Vec{N,Int}(i) <= vlimit
                    xs[lane + i, mask] = xs[lane + i, mask] + ys[lane + i, mask]
                end
            end
        end

        let xs = valloc(Float64, 4, 13) do i i end,
            ys = valloc(Float64, 4, 13) do i 1 end
            vadd_masked!(xs, ys, V4F64)
            @test xs == Float64[i+1 for i in 1:13]
            # @code_native vadd!(xs, ys, V4F64)

            ir = llvm_ir(vadd_masked!, (xs, ys, V4F64))
            @test occursin(r"(masked.load.v4f64.*){2}"s, ir)
            @test occursin("masked.store.v4f64", ir)
            @test occursin(" store <4 x double>", ir)
            @test occursin(" fadd <4 x double>", ir)
        end

        function vsum_masked(xs::AbstractArray{T,1}, ::Type{Vec{N,T}}) where {N,T}
            vlimit = Vec(ntuple(i -> length(xs) - i + 1, Val(N)))
            sv = Vec{N,T}(0)
            lane = VecRange{N}(0)
            @inbounds for i in 1:N:length(xs)
                mask = Vec{N,Int}(i) <= vlimit
                sv += xs[lane + i, mask]
            end
            sum(sv)
        end

        let xs = valloc(Float64, 4, 13) do i i end
            s = vsum_masked(xs, V4F64)
            @code_llvm vsum(xs, V4F64)
            @code_native vsum(xs, V4F64)
            @test s === sum(xs)

            ir = llvm_ir(vsum_masked, (xs, V4F64))
            @test occursin("masked.load.v4f64", ir)
            @test occursin(" fadd <4 x double>", ir)
            # @test occursin(r"( shufflevector <4 x double>.*){2}"s, ir)
        end

        @inline function vcompress!(dest, pred, src, ::Val{N} = Val(4)) where {N}
            @assert axes(dest) == axes(src) == axes(pred)
            simd_bound = lastindex(src) - N + 1
            i = firstindex(src)
            j = firstindex(dest)
            lanes = VecRange{N}(0)
            @inbounds while i <= simd_bound
                mask = pred[lanes + i]
                vstorec(src[lanes + i], dest, j, mask)
                j += sum(mask)
                i += N
            end
            @inbounds while i <= lastindex(src)
                if pred[i]
                    dest[j] = src[i]
                    j += 1
                end
                i += 1
            end
            return dest
        end

        if Base.libllvm_version >= v"9" || Sys.CPU_NAME == "skylake"
            let n = 15
                src = randn(n)
                pred = Vector{Bool}(src .> 0)
                dest = zero(src)

                vcompress!(dest, pred, src)
                @test dest[1:sum(pred)] == src[src .> 0]

                @code_llvm vcompress!(dest, pred, src)
                @code_native vcompress!(dest, pred, src)

                ir = llvm_ir(vcompress!, (dest, pred, src))
                @test occursin("masked.compressstore.v4f64", ir)
            end
        end

    end

    @testset "Vector shuffles" begin

        for T in (Int8,UInt8,Int16,UInt16,Int32,UInt32,Int64,UInt64,FLOAT_TYPES...)
            a = Vec{4,T}((1,2,3,4))
            b = Vec{4,T}((5,6,7,8))
            @test shufflevector(a, b, Val((2,3,4,5))) === Vec{4,T}((3,4,5,6))
            @test shufflevector(a, b, Val((1,7,5,5))) === Vec{4,T}((2,8,6,6))
            @test shufflevector(a, b, Val(0:3)) === a
            @test shufflevector(a, b, Val(4:7)) === b
            @test shufflevector(a, Val((1,0,2,3))) === Vec{4,T}((2,1,3,4))
            @test shufflevector(a, b, Val((0,1,4,5,2,3,6,7))) === Vec{8,T}((1,2,5,6,3,4,7,8))
            @test shufflevector(shufflevector(a, b, Val((6,:undef,0,:undef))), Val((0,2))) === Vec{2,T}((7,1))
            @test isa(shufflevector(a, Val((:undef,:undef,:undef,:undef))), Vec{4,T})
            c = Vec{8,T}((1:8...,))
            d = Vec{8,T}((9:16...,))
            @test shufflevector(c, d, Val((0,1,8,15))) === Vec{4,T}((1,2,9,16))
            @test shufflevector(c, d, Val(1:2:15)) === Vec{8,T}((2:2:16...,))
        end

        let
            a = Vec{4,Bool}((true,false,true,false))
            b = Vec{4,Bool}((false,false,true,true))
            @test shufflevector(a, b, Val((2,3,4,5))) === Vec{4,Bool}((true,false,false,false))
        end

        for T in (Int8,UInt8,Int16,UInt16,Int32,UInt32,Int64,UInt64,FLOAT_TYPES...)
            a = Vec{4,T}((1,2,3,4))
            b = Vec{4,T}((5,6,7,8))
            @test shufflevector(a, b, Val((2,3,4,5))) === Vec{4,T}((3,4,5,6))
            @test shufflevector(a, b, Val((1,7,5,5))) === Vec{4,T}((2,8,6,6))
            @test shufflevector(a, b, Val(0:3)) === a
            @test shufflevector(a, b, Val(4:7)) === b
            @test shufflevector(a, Val((1,0,2,3))) === Vec{4,T}((2,1,3,4))
            @test shufflevector(a, b, Val((0,1,4,5,2,3,6,7))) === Vec{8,T}((1,2,5,6,3,4,7,8))
            @test shufflevector(shufflevector(a, b, Val((6,:undef,0,:undef))), Val((0,2))) === Vec{2,T}((7,1))
            @test isa(shufflevector(a, Val((:undef,:undef,:undef,:undef))), Vec{4,T})
            c = Vec{8,T}((1:8...,))
            d = Vec{8,T}((9:16...,))
            @test shufflevector(c, d, Val((0,1,8,15))) === Vec{4,T}((1,2,9,16))
            @test shufflevector(c, d, Val(1:2:15)) === Vec{8,T}((2:2:16...,))
        end

        let
            a = Vec{4,Bool}((true,false,true,false))
            b = Vec{4,Bool}((false,false,true,true))
            @test shufflevector(a, b, Val((2,3,4,5))) === Vec{4,Bool}((true,false,false,false))
        end
    end

    @testset "Contiguous ReinterpretArrays load/store" begin
        a = UInt8[1:32...]
        b = reinterpret(UInt32, a)::Base.ReinterpretArray
        c = vload(Vec{4,UInt32}, b, 2)
        c_expected = Vec{4, UInt32}((0x08070605, 0x0c0b0a09, 0x100f0e0d, 0x14131211))
        @test c === c_expected

        c += 1
        a_expected = copy(a)
        a_expected[[5,9,13,17]] .+= 1
        vstore(c, b, 2)
        @test a == a_expected

        # indexing methods
        @test b[VecRange{2}(1)] === Vec{2, UInt32}((0x04030201, 0x08070606))

        b[VecRange{2}(1)] = Vec{2, UInt32}((0x01020304, 0x06060708))
        @test b[1:2] == [0x01020304, 0x06060708]

        # multidimensional indexing
        d = reshape(a, (8,4))
        e = reinterpret(UInt32, d)::Base.ReinterpretArray
        @test e[VecRange{2}(1), 2] === Vec{2, UInt32}((0x0c0b0a0a, 0x100f0e0e))
        e[VecRange{2}(1), 2] = Vec{2, UInt32}((0x0a0a0b0c, 0x0e0e0f10))
        @test e[1:2, 2] == [0x0a0a0b0c, 0x0e0e0f10]
    end

    @testset "Masked accesses check only the active lanes" begin
        # Try every mask at every position around both ends of an array. An access must
        # succeed if and only if all the elements it accesses are in bounds.
        len = 10
        a = Float64.(1:len)
        x = Vec(-1.0, -2.0, -3.0, -4.0)
        inbounds(elts) = all(e -> 1 <= e <= len, elts)
        throws_bounds(f) = try f(); false catch e; e isa BoundsError || rethrow(); true end
        for bits in 0:15, i in -4:len+2
            mask = Vec(ntuple(k -> (bits >> (k - 1)) & 1 == 1, 4))
            lanes = filter(k -> mask[k], 1:4)
            # vload, vstore and VecRange indexing access a[i+k-1] for the active lanes k
            elts = i .+ lanes .- 1
            want = Vec(ntuple(k -> mask[k] ? Float64(i + k - 1) : 0.0, 4))
            stored = copy(a)
            for (k, e) in zip(lanes, elts)
                inbounds(elts) && (stored[e] = x[k])
            end
            r = VecRange{4}(i)
            for (load, store) in ((() -> vload(Vec{4,Float64}, a, i, mask), b -> vstore(x, b, i, mask)),
                                  (() -> a[r, mask], b -> (b[r, mask] = x)))
                if inbounds(elts)
                    @test load() === want
                    b = copy(a); store(b); @test b == stored
                else
                    @test throws_bounds(load)
                    @test throws_bounds(() -> store(copy(a)))
                end
            end
            # vloadx and vstorec access a[i:i+count(mask)-1]
            elts = i .+ (0:length(lanes)-1)
            if inbounds(elts)
                want = zeros(4); want[lanes] = a[elts]
                @test vloadx(a, i, mask) === Vec(Tuple(want))
                b = copy(a); vstorec(x, b, i, mask)
                want = copy(a); want[elts] = [x[k] for k in lanes]
                @test b == want
            else
                @test throws_bounds(() -> vloadx(a, i, mask))
                @test throws_bounds(() -> vstorec(x, copy(a), i, mask))
            end
            # vgather, vscatter and Vec indexing access a[idx[k]] for the active lanes k
            idx = Vec(i, i + 2, i + 1, i + 3)
            elts = [idx[k] for k in lanes]
            if inbounds(elts)
                want = Vec(ntuple(k -> mask[k] ? Float64(idx[k]) : 0.0, 4))
                @test vgather(a, idx, mask) === want
                @test a[idx, mask] === want
                b = copy(a); vscatter(x, b, idx, mask)
                want = copy(a); want[elts] = [x[k] for k in lanes]
                @test b == want
                b = copy(a); b[idx, mask] = x
                @test b == want
            else
                @test throws_bounds(() -> vgather(a, idx, mask))
                @test throws_bounds(() -> a[idx, mask])
                @test throws_bounds(() -> vscatter(x, copy(a), idx, mask))
                @test throws_bounds(() -> (copy(a)[idx, mask] = x))
            end
        end
        # The other indices of a multi-dimensional array are still checked
        M = reshape(Float64.(1:20), 10, 2)
        mask = Vec(true, true, false, false)
        @test M[VecRange{4}(9), 2, mask] === Vec(19.0, 20.0, 0.0, 0.0)
        @test throws_bounds(() -> M[VecRange{4}(9), 3, mask])
        @test throws_bounds(() -> M[VecRange{4}(9), 3, zero(mask)])
        @test throws_bounds(() -> M[Vec(9, 10, 11, 12), 3, mask])
    end

    @testset "Bool indices are rejected" begin
        # As in Base, a scalar `Bool` index is an error, with or without `@inbounds`
        err = ArgumentError("invalid index: true of type Bool")
        a = collect(1.0:16.0)
        x = Vec{4,Float64}(0.0)
        mask = Vec(true, false, true, false)
        cases = Pair{String,Expr}[
            "vload"    => :(vload(Vec{4,Float64}, $a, true)),
            "vloada"   => :(vloada(Vec{4,Float64}, $a, true)),
            "vloadnt"  => :(vloadnt(Vec{4,Float64}, $a, true)),
            "vstore"   => :(vstore($x, $a, true)),
            "vstorea"  => :(vstorea($x, $a, true)),
            "vstorent" => :(vstorent($x, $a, true)),
            "vloadx"   => :(vloadx($a, true, $mask)),
            "vstorec"  => :(vstorec($x, $a, true, $mask)),
        ]
        M = reshape(collect(1.0:32.0), 8, 4)
        r = VecRange{4}(1)
        idx = Vec(1, 2, 3, 4)
        for (name, A) in ("Array" => M,
                          "contiguous view" => view(M, :, 2:3),
                          "other view" => view(M, 1:8, [1, 3]),
                          "ReinterpretArray" => reinterpret(Int64, M))
            y = Vec{4,eltype(A)}(0)
            append!(cases, [
                "$name[r, true]"         => :($A[$r, true]),
                "$name[r, true, mask]"   => :($A[$r, true, $mask]),
                "$name[r, true] = vec"   => :($A[$r, true] = $y),
                "$name[r, true] = 0"     => :($A[$r, true] = 0),
                "$name[idx, true]"       => :($A[$idx, true]),
                "$name[idx, true] = vec" => :($A[$idx, true] = $y),
            ])
        end
        @testset "$name" for (name, ex) in cases
            @test_throws err (@eval () -> $ex)()
            @test_throws err (@eval () -> @inbounds $ex)()
        end
    end

    @testset "funnel shift" begin
        @test SIMD.Intrinsics.fshl(0x00011000, 0xaa000000, UInt32(8)) == 0x011000aa
        @test SIMD.Intrinsics.fshr(0x00000011, 0x000000aa, UInt32(4)) == 0x1000000a

        if isdefined(Base, :bitrotate)
            SAME = (
                ( 0x00000004, (0x5000000a, 0x050000a0), (0x000000a5, 0x50000a00) ),
                ( 0xfffffffc, (0x5000000a, 0x050000a0), (0xa5000000, 0x0050000a) )
            )
            for (amount, data, result) in SAME
                @test bitrotate(Vec(data), amount) === Vec(result)
            end

            DIFF = (
                ( ( 0x00000004, 0xfffffffc), (0x5000000a, 0x050000a0), (0x000000a5, 0x0050000a) ),
                ( ( 0x00000004, 0x0000000c), (0x5000000a, 0x050000a0), (0x000000a5, 0x000a0050) )
            )
            for (amount, data, result) in DIFF
                @test bitrotate(Vec(data), Vec(amount)) === Vec(result)
            end
        end
    end

    @testset "fastmath min" begin
        x = Vec(1.0, 2.0, 3.0, 4.0)
        y = Vec(4.0, 3.0, 2.0, 1.0)
        r = @fastmath min(x, y)
        @test all(r == Vec(1.0, 2.0, 2.0, 1.0))
        r = @fastmath max(x, y)
        @test all(r == Vec(4.0, 3.0, 3.0, 4.0))
    end

    @testset "bitmask" begin
        for N in [1, 8, 24, 31, 64]
            tmask = Tuple(rand(Bool,N))
            vmask = Vec{N,Bool}(tmask)
            imask = bitmask(vmask)
            @test count_ones(imask) == sum(tmask)

            M = N - something(findlast(==(true), tmask), 0) # Num original leading zeros
            K = sizeof(imask)*8 - N # Num extended leading zeros
            @test leading_zeros(imask) == M + K
        end
    end

    @testset "parsable repr" begin
        v = Vec(1.0, 2.0, 3.0, 4.0)
        v2 = eval(Meta.parse(repr(v)))
        @test v === v2
    end

    @testset "no methods on generic comparison fallbacks" begin
        # Base defines these in terms of `<`, `<=` and `==`. Adding `Vec` methods
        # would invalidate all code calling them with abstract argument types.
        for f in (>, >=, !=)
            @test !any(m -> m.module === SIMD, methods(f))
        end
    end

    @testset "BFloat16" begin
        if !test_bfloat16
            @test_skip false
        else
            T = BFloat16
            V8 = Vec{8, T}
            xs = map(T, (1.5, -2.25, 3.0, 0.375, -0.0, 7.5, 100.0, 0.0078125))
            ys = map(T, (0.5, 4.0, -1.25, 3.0, 2.0, -0.75, 0.125, 16.0))
            zs = map(T, (1.0, -1.0, 0.25, 8.0, -3.0, 0.5, 2.0, -0.5))
            x, y, z = V8(xs), V8(ys), V8(zs)
            # Reference results: compute in Float32, round once to BFloat16
            ref(f, args...) = T(f(map(Float32, args)...))

            @testset "construction and access" begin
                @test x isa Vec{8, Core.BFloat16}
                @test Tuple(x) === xs
                @test NTuple{8, T}(x) === xs
                @test x[3] === xs[3]
                @test setindex(x, 9, 2)[2] === T(9)
                @test V8(2) === V8(ntuple(_ -> T(2), 8))
                @test zero(x) === V8(T(0))
                @test one(x) === V8(T(1))
                @test sprint(show, MIME("text/plain"), Vec{2, T}((T(1), T(-0.5)))) ==
                    "<2 x BFloat16>[1.0, -0.5]"
                @test eval(Meta.parse(repr(x))) === x
                @test reinterpret(Vec{8, UInt16}, x) === Vec(map(v -> reinterpret(UInt16, v), xs))
                @test reinterpret(Vec{8, T}, reinterpret(Vec{8, UInt16}, x)) === x
            end

            @testset "arithmetic" begin
                for op in (+, -, *, /, rem, min, max, copysign, flipsign)
                    @test Tuple(op(x, y)) === map((a, b) -> ref(op, a, b), xs, ys)
                    @test Tuple(op(x, T(2))) === map(a -> ref(op, a, T(2)), xs)
                    @test Tuple(op(2, y)) === map(b -> ref(op, T(2), b), ys)
                end
                for op in (-, abs, abs2, floor, ceil, round, trunc, inv, sign)
                    @test Tuple(op(x)) === map(a -> ref(op, a), xs)
                end
                sqrtabs(a) = sqrt(abs(a))
                @test Tuple(sqrtabs(x)) === map(a -> ref(sqrtabs, a), xs)
                @test Tuple(x^Int32(3)) === map(a -> ref(b -> b^3, a), xs)
                @test Tuple(x^2) === map(a -> ref(b -> b^2, a), xs)
                @test Tuple(fma(x, y, z)) === map((a, b, c) -> ref(fma, a, b, c), xs, ys, zs)
                @test Tuple(muladd(x, y, z)) === map((a, b, c) -> ref(muladd, a, b, c), xs, ys, zs)
                @test Tuple(@fastmath x + y) === map((a, b) -> ref(+, a, b), xs, ys)
                for op in (signbit, isnan, isinf, isfinite, issubnormal)
                    @test Tuple(op(x)) === map(op, xs)
                end
                special = Vec{4, T}((T(NaN), T(Inf), -T(Inf), reinterpret(T, 0x0001)))
                @test Tuple(isnan(special)) === (true, false, false, false)
                @test Tuple(isinf(special)) === (false, true, true, false)
                @test Tuple(issubnormal(special)) === (false, false, false, true)
                @test Tuple(eps(x)) === map(eps, xs)
                @test eps(V8) === V8(eps(T))
            end

            @testset "elementary functions" begin
                pos = abs(x) + T(0.5)
                for op in (sin, cos, exp, exp2, log, log2, log10)
                    rvec = Tuple(op(pos))
                    rsca = map(a -> ref(op, a), Tuple(pos))
                    @test typeof(rvec) === typeof(rsca)
                    @test all(isapprox.(rvec, rsca; rtol=eps(T)))
                end
            end

            @testset "comparisons and selection" begin
                for op in (==, !=, <, <=, >, >=)
                    @test Tuple(op(x, y)) === map(op, xs, ys)
                end
                @test Tuple(vifelse(x < y, x, y)) === map(min, xs, ys)
            end

            @testset "reductions" begin
                v = V8(map(T, (1, 2, 3, 4, 5, 6, 7, 8)))
                @test sum(v) === T(36)
                @test prod(Vec{4, T}(map(T, (1, 2, 3, 4)))) === T(24)
                @test maximum(x) === maximum(xs)
                @test minimum(x) === minimum(xs)
            end

            @testset "conversions" begin
                for S in (Float16, Float32, Float64)
                    @test Tuple(convert(Vec{8, S}, x)) === map(S, xs)
                    @test convert(V8, convert(Vec{8, S}, x)) === x
                end
                for S in (Int8, Int16, Int32, Int64)
                    v = Vec{8, S}(ntuple(i -> S(i - 5), 8))
                    @test Tuple(convert(V8, v)) === map(T, Tuple(v))
                    @test convert(Vec{8, S}, convert(V8, v)) === v
                end
                for S in (UInt8, UInt16, UInt32, UInt64)
                    v = Vec{8, S}(ntuple(i -> S(3i), 8))
                    @test Tuple(convert(V8, v)) === map(T, Tuple(v))
                    @test convert(Vec{8, S}, convert(V8, v)) === v
                end
                # Rounding Float32 to BFloat16
                f = Vec{4, Float32}((1.3f0, -2.7f0, 1f-3, 3f5))
                @test Tuple(convert(Vec{4, T}, f)) === map(T, Tuple(f))
            end

            @testset "memory access" begin
                arr = T.(1:32)
                @test vload(V8, arr, 3) === V8(ntuple(i -> T(i + 2), 8))
                @test vloada(V8, arr, 1) === V8(ntuple(i -> T(i), 8))
                out = zeros(T, 32)
                vstore(x, out, 5)
                @test out[5:12] == collect(xs)
                mask = Vec{8, Bool}((true, false, true, false, true, true, false, false))
                @test Tuple(vload(V8, arr, 1, mask)) === ntuple(i -> mask[i] ? T(i) : T(0), 8)
                fill!(out, T(0))
                vstore(x, out, 1, mask)
                @test out[1:8] == [mask[i] ? xs[i] : T(0) for i in 1:8]
                idx = Vec{4, Int}((1, 7, 3, 32))
                @test vgather(arr, idx) === Vec{4, T}(map(T, (1, 7, 3, 32)))
                fill!(out, T(0))
                vscatter(Vec{4, T}(map(T, (5, 6, 7, 8))), out, idx)
                @test out[[1, 7, 3, 32]] == T[5, 6, 7, 8]
                @test shufflevector(x, y, Val((0, 8, 7, 15))) === Vec{4, T}((xs[1], ys[1], xs[8], ys[8]))
                for n in (0, 3, 8)
                    @test vload_prefix(V8, arr, 2, n) === V8(ntuple(i -> i <= n ? T(i + 1) : T(0), 8))
                    fill!(out, T(0))
                    vstore_prefix(x, out, 2, n)
                    @test out[2:9] == [i <= n ? xs[i] : T(0) for i in 1:8]
                end
            end

            @testset "LLVM IR" begin
                ir = llvm_ir(+, (x, y))
                @test occursin("bfloat", ir)
                @test occursin("fadd", ir)
            end
        end
    end

if parse(Bool, get(ENV, "TEST_OPENCL", "true"))
    include("opencl.jl")
else
    @info "Skipping OpenCL tests"
end

# end
