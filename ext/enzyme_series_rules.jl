# Reverse-mode rules for the arithmetic of truncated power series (`PolySeries.CTPS`).
#
# Without them Enzyme differentiates the coefficient loops inside every operation. For the
# kernels of TrackPad that fails (0.13.243: "Illegal calling convention fixup", and on Julia
# 1.13 `EnzymeNoTypeError` in `number / series`) or takes many minutes to compile. With them a
# kernel is a short sequence of known operations. Forward mode works without rules.
#
# The derivative of `y = f(a, b)` is `dy = w_a ⊛ da + w_b ⊛ db`, where the weights are the
# partial derivatives of `f`, themselves series, and `⊛` is the truncated product. The reverse
# sweep applies the transpose. A weight that is a number stands for a constant series.
#
# The rules know nothing about accelerators and belong into PolySeries, whose types these are.
# When its extension has them, delete this file: two definitions of a rule are an error.

import Enzyme.EnzymeRules
using TrackPad.PolySeries: CTPS, PSDesc

const SeriesFloat = Union{Float32,Float64}
const SeriesArg{T} = EnzymeRules.Annotation{CTPS{T}}
const NumberArg = EnzymeRules.Annotation{<:Real}

# A series that owns all its coefficients, also those the operand left out as zero.
_series(c::Vector{T}, desc::PSDesc) where T =
    CTPS{T}(c, desc, Ref(typemax(UInt64) >> (63 - desc.order)))::CTPS{T}
_zero_series(y::CTPS{T}) where T = _series(zeros(T, y.desc.N), y.desc)

function _dense(a::CTPS{T}) where T
    desc, mask = a.desc, a.degree_mask[]
    c = zeros(T, desc.N)
    for degree in 0:desc.order
        (mask >> degree) & 1 == 0 && continue
        for i in range(desc.off[degree + 1]; length=desc.Nd[degree + 1])
            c[i] = a.c[i]
        end
    end
    return _series(c, desc)
end

_dense(a::Number) = a

# ── Value and weights of every operation; the operands are dense or numbers ──

_partials(::typeof(+), a::CTPS{T}, b::CTPS{T}) where T = a + b, (one(T), one(T))
_partials(::typeof(+), a::CTPS{T}, b::Real) where T = a + b, (one(T), one(T))
_partials(::typeof(+), a::Real, b::CTPS{T}) where T = a + b, (one(T), one(T))
_partials(::typeof(-), a::CTPS{T}, b::CTPS{T}) where T = a - b, (one(T), -one(T))
_partials(::typeof(-), a::CTPS{T}, b::Real) where T = a - b, (one(T), -one(T))
_partials(::typeof(-), a::Real, b::CTPS{T}) where T = a - b, (one(T), -one(T))
_partials(::typeof(-), a::CTPS{T}) where T = -a, (-one(T),)
_partials(::typeof(*), a::CTPS{T}, b::CTPS{T}) where T = a * b, (b, a)
_partials(::typeof(*), a::CTPS{T}, b::Real) where T = a * b, (T(b), a)
_partials(::typeof(*), a::Real, b::CTPS{T}) where T = a * b, (b, T(a))
function _partials(::typeof(/), a::Union{Real,CTPS{T}}, b::CTPS{T}) where T
    y = a / b
    return y, (inv(b), -(y / b))
end
function _partials(::typeof(/), a::CTPS{T}, b::Real) where T
    y = a / b
    return y, (one(T) / T(b), -(y / b))
end
function _partials(::typeof(^), a::CTPS{T}, n::Int) where T
    return a^n, (n == 0 ? zero(T) * a : n * a^(n - 1), zero(T))
end
# 1/sqrt(1 - a^2), without cancellation near |a| = 1
_asin_slope(a::CTPS{T}) where T = inv(sqrt((one(T) - a) * (one(T) + a)))
_partials(::typeof(inv), a::CTPS)  = (y = inv(a);  (y, (-(y * y),)))
_partials(::typeof(sqrt), a::CTPS{T}) where T = (y = sqrt(a); (y, (one(T) / (2 * y),)))
_partials(::typeof(exp), a::CTPS)  = (y = exp(a);  (y, (y,)))
_partials(::typeof(log), a::CTPS)  = log(a), (inv(a),)
_partials(::typeof(sin), a::CTPS)  = sin(a), (cos(a),)
_partials(::typeof(cos), a::CTPS)  = cos(a), (-sin(a),)
_partials(::typeof(tan), a::CTPS{T}) where T = (y = tan(a); (y, (one(T) + y * y,)))
_partials(::typeof(asin), a::CTPS) = asin(a), (_asin_slope(a),)
_partials(::typeof(acos), a::CTPS) = acos(a), (-_asin_slope(a),)
_partials(::typeof(atan), a::CTPS{T}) where T = atan(a), (inv(one(T) + a * a),)
_partials(::typeof(sinh), a::CTPS) = sinh(a), (cosh(a),)
_partials(::typeof(cosh), a::CTPS) = cosh(a), (sinh(a),)

# ── Transpose of `dy = w ⊛ da` ──

function _pull!(da::Vector{T}, dy::Vector{T}, w::CTPS{T}) where T
    @inbounds for s in w.desc.mul
        i0, j0 = Int(s.i_start) - 1, Int(s.j_start) - 1
        for i in 1:Int(s.Ni), j in 1:Int(s.Nj)
            d = dy[s.k_local[j, i]]
            da[i0 + i] += d * w.c[j0 + j]
            s.di != s.dj && (da[j0 + j] += d * w.c[i0 + i])
        end
    end
    return nothing
end
_pull!(da::Vector{T}, dy::Vector{T}, w::T) where T = (da .+= w .* dy; nothing)

# The derivative with respect to a number, which acts on the constant term only.
_pull(dy::Vector{T}, w::CTPS{T}) where T = sum(dy[i] * w.c[i] for i in eachindex(dy))
_pull(dy::Vector{T}, w::T) where T = w * dy[1]

# ── The rules ──

_lane(x, ::Val{1}, lane) = x
_lane(x, ::Val, lane) = x[lane]

_operand(a::EnzymeRules.Annotation{<:CTPS}) = _dense(a.val)
_operand(a::EnzymeRules.Annotation) = a.val

# Adjoint of one operand; what is returned is the derivative of a number.
_adjoint!(::Val, ::Enzyme.Const, dys, w) = nothing
_adjoint!(::Val{1}, a::Enzyme.Active{S}, dy, w) where S = S(_pull(dy.c, w))
_adjoint!(::Val{N}, a::Enzyme.Active{S}, dys, w) where {N,S} = ntuple(i -> S(_pull(dys[i].c, w)), Val(N))
function _adjoint!(width::Val{N}, a::EnzymeRules.Annotation{<:CTPS}, dys, w) where N
    for lane in 1:N
        da = _lane(a.dval, width, lane)
        # with runtime activity an inactive series is its own shadow
        da.c === a.val.c || _pull!(da.c, _lane(dys, width, lane).c, w)
    end
    return nothing
end

# The result of an operation may leave out blocks of zeros, whose memory is then not initialized
# (`a^0` has only its constant term), while the transposed products read all coefficients.
@inline function _linearized(f::F, operands::Vararg{Any,K}) where {F,K}
    value, weights = _partials(f, operands...)
    return _dense(value), map(_dense, weights)
end

# `F` and `K` make Julia compile a method for every operation, with a known type of the result.
@inline function _augmented(config::EnzymeRules.RevConfigWidth{N}, f::F, args::Vararg{Any,K}) where {N,F,K}
    y, weights = _linearized(f, map(_operand, args)...)
    dy = N == 1 ? _zero_series(y) : ntuple(_ -> _zero_series(y), Val(N))
    return EnzymeRules.AugmentedReturn(EnzymeRules.needs_primal(config) ? y : nothing,
                                       EnzymeRules.needs_shadow(config) ? dy : nothing, (dy, weights))
end

@inline _reverse(::EnzymeRules.RevConfigWidth{N}, (dy, weights), args::Vararg{Any,K}) where {N,K} =
    map((a, w) -> _adjoint!(Val(N), a, dy, w), args, weights)

const _BINARY = ((:+, :-, :*, :/), ((:(SeriesArg{T}), :(SeriesArg{T})), (:(SeriesArg{T}), :NumberArg),
                                   (:NumberArg, :(SeriesArg{T}))))
const _SIGNATURES = Any[(op, types) for op in _BINARY[1] for types in _BINARY[2]]
push!(_SIGNATURES, (:^, (:(SeriesArg{T}), :(Enzyme.Const{Int}))))
for op in (:-, :inv, :sqrt, :exp, :log, :sin, :cos, :tan, :asin, :acos, :atan, :sinh, :cosh)
    push!(_SIGNATURES, (op, (:(SeriesArg{T}),)))
end

for (op, types) in _SIGNATURES
    names = (:a, :b)[1:length(types)]
    args = [:($n::$t) for (n, t) in zip(names, types)]
    @eval EnzymeRules.augmented_primal(config::EnzymeRules.RevConfig, ::Enzyme.Const{typeof(Base.$op)},
        ::Type{<:EnzymeRules.Annotation}, $(args...)) where {T<:SeriesFloat} =
        _augmented(config, Base.$op, $(names...))
    @eval EnzymeRules.reverse(config::EnzymeRules.RevConfig, ::Enzyme.Const{typeof(Base.$op)},
        ::Type{<:EnzymeRules.Annotation}, tape, $(args...)) where {T<:SeriesFloat} =
        _reverse(config, tape, $(names...))
end
