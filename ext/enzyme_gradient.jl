# The gradient of a loss with respect to the parameters of a packed lattice.
#
# Enzyme's reverse mode cannot differentiate the tracking kernels on a GPU, where it would have to
# allocate memory for its record of the forward pass. The reverse pass is therefore written out
# here. A particle keeps its coordinates in front of every element and goes backwards through the
# line. With `a` the derivative of the loss with respect to the coordinates behind an element,
#
#     a' * ∂(behind)/∂(in front)       is the same in front of the element, and
#     a' * ∂(behind)/∂(parameter)      the share of this particle and turn in the gradient.
#
# Both are derivatives of the one number `_weighted_element`, which forward mode takes without
# any record. The cost does not depend on the number of parameters but for one such derivative
# for each of them.

using KernelAbstractions
using StaticArrays: SVector

# The entries of the table of the lattice for one element, read like the table itself
struct _OneElement{V}
    values::V
end
@inline Base.getindex(one::_OneElement, ::Integer) = one.values
@inline Base.getindex(one::_OneElement, slot::Integer, ::Integer) = @inbounds one.values[slot]

@inline function _weighted_element(r::SVector{6,T}, floats::SVector, a::SVector{6,T},
                                   etype::Int32, ints::SVector, beti::T) where T
    s = TrackPad._gpu_apply_elem(r[1], r[2], r[3], r[4], r[5], r[6], _OneElement(etype),
                                 _OneElement(floats), _OneElement(ints), Int32(1), beti)
    return a[1]*s[1] + a[2]*s[2] + a[3]*s[3] + a[4]*s[4] + a[5]*s[5] + a[6]*s[6]
end

@inline _unit(::Type{SVector{M,T}}, k) where {M,T} = SVector{M,T}(ntuple(i -> T(i == k), Val(M)))

# The type of the result is spelled out, because a GPU kernel must not have to look it up.
@inline _weighted_by_parameter(r, floats::F, a, etype, ints, beti::T, slot) where {F,T} =
    Enzyme.autodiff_deferred(Enzyme.Forward, Enzyme.Const(_weighted_element), Enzyme.Duplicated{T},
                             Enzyme.Const(r), Enzyme.Duplicated(floats, _unit(F, slot)),
                             Enzyme.Const(a), Enzyme.Const(etype), Enzyme.Const(ints),
                             Enzyme.Const(beti))[1]

@inline function _weighted_by_coordinates(r::SVector{6,T}, floats, a, etype, ints, beti) where T
    units = ntuple(k -> _unit(SVector{6,T}, k), Val(6))
    d = Enzyme.autodiff_deferred(Enzyme.Forward, Enzyme.Const(_weighted_element),
                                 Enzyme.BatchDuplicated{T,6}, Enzyme.BatchDuplicated(r, units),
                                 Enzyme.Const(floats), Enzyme.Const(a), Enzyme.Const(etype),
                                 Enzyme.Const(ints), Enzyme.Const(beti))[1]
    return SVector{6,T}(d[1], d[2], d[3], d[4], d[5], d[6])
end

@inline _row(m, j, ::Val{M}) where M = SVector(ntuple(k -> (@inbounds m[j, k]), Val(M)))
@inline _column(m, i, ::Val{M}) where M = SVector(ntuple(k -> (@inbounds m[k, i]), Val(M)))

# One turn backwards. `adjoint` is the derivative of the loss with respect to the coordinates at
# the end of the turn, and at its start on return. `shares[j, q]` collects parameter `q`; those of
# element `i` are `first_parameter[i]:first_parameter[i+1]-1`. A lost particle has no share.
@kernel function _turn_back_kernel!(adjoint, shares, inside, @Const(start), @Const(kept),
                                    @Const(etypes), @Const(fparams), @Const(iparams),
                                    @Const(slots), @Const(first_parameter), n_elems::Int32, beti)
    j = @index(Global, Linear)
    if @inbounds kept[j]
        r = _row(start, j, Val(6))
        for i in Int32(1):n_elems
            for k in 1:6
                @inbounds inside[j, k, i] = r[k]
            end
            r = SVector(TrackPad._gpu_apply_elem(r[1], r[2], r[3], r[4], r[5], r[6],
                                                 etypes, fparams, iparams, i, beti))
        end
        a = _row(adjoint, j, Val(6))
        for i in n_elems:Int32(-1):Int32(1)
            r = SVector(ntuple(k -> (@inbounds inside[j, k, i]), Val(6)))
            floats = _column(fparams, i, Val(Int(TrackPad.N_GPU_FPARAMS)))
            ints = _column(iparams, i, Val(Int(TrackPad.N_GPU_IPARAMS)))
            etype = @inbounds etypes[i]
            for q in (@inbounds first_parameter[i]):(@inbounds first_parameter[i+1] - Int32(1))
                @inbounds shares[j, q] += _weighted_by_parameter(r, floats, a, etype, ints, beti, slots[q])
            end
            a = _weighted_by_coordinates(r, floats, a, etype, ints, beti)
        end
        for k in 1:6
            @inbounds adjoint[j, k] = a[k]
        end
    end
end

# The parameters in the order of the elements: their permutation, their slots, and the first one
# of every element
function _parameters_by_element(gl, parameters)
    n_elements = Int(gl.n_elems)
    etypes = Array(gl.elem_types)
    for entry in parameters
        length(entry) == 2 && all(x -> x isa Integer, entry) ||
            throw(ArgumentError("each parameter must be (element, slot), two integers"))
        element, slot = entry
        1 <= element <= n_elements || throw(BoundsError(gl.elem_types, element))
        1 <= slot <= TrackPad.N_GPU_FPARAMS || throw(BoundsError(gl.fparams, (slot, element)))
        etypes[element] == TrackPad.GPU_SBEND && slot == 8 && throw(ArgumentError(
            "slot 8 (irho) of bend element $element is derived from the angle and length; " *
            "use slot 2 (angle) or slot 1 (L) instead"))
    end
    order = sortperm(collect(parameters); by=first)
    slots = Int32[parameters[q][2] for q in order]
    first_parameter = ones(Int32, n_elements + 1)
    for entry in parameters
        first_parameter[entry[1]+1] += Int32(1)
    end
    for i in 1:n_elements
        first_parameter[i+1] += first_parameter[i] - Int32(1)
    end
    return order, slots, first_parameter
end

function _on_backend(backend, host::Array)
    device = KernelAbstractions.allocate(backend, eltype(host), size(host))
    copyto!(device, host)
    return device
end

const _GRADIENT_MEMORY = 2^30       # bytes for the default `batch_size`

function _default_batch_size(::Type{T}, n_elements, stride, n_parameters) where T
    per_particle = sizeof(T) * (6 * (n_elements + stride + 2) + n_parameters)
    return max(1, _GRADIENT_MEMORY ÷ per_particle)
end

"""
    batch_gradient!(dloss, gradient, coordinates, gl, parameters; nturns=1, batch_size=nothing)

The method of [`TrackPad.batch_gradient!`](@ref) for CPU arrays and CUDA.
"""
function TrackPad.batch_gradient!(
    dloss,
    gradient::AbstractVector{T},
    coordinates::AbstractMatrix{T},
    gl::TrackPad.GPULattice{T},
    parameters;
    nturns::Integer=1,
    batch_size::Union{Nothing,Integer}=nothing,
) where {T<:AbstractFloat}
    nturns >= 0 || throw(ArgumentError("nturns must be nonnegative"))
    batch_size === nothing || batch_size > 0 ||
        throw(ArgumentError("batch_size must be positive"))
    n = _validate_coordinates(coordinates)
    n_parameters = length(parameters)
    length(gradient) == n_parameters || throw(DimensionMismatch(
        "gradient must have one entry for each of the $n_parameters parameters"))
    order, slots_cpu, first_cpu = _parameters_by_element(gl, parameters)
    if n_parameters == 0 || n == 0 || nturns == 0
        fill!(gradient, zero(T))
        return gradient
    end

    # Forward, with the coordinates of every `stride`-th turn kept. The turns between them are
    # tracked again on the way back: memory for 2√nturns turns, and one more pass of tracking.
    turns = Int(nturns)
    stride = ceil(Int, sqrt(turns))
    segments = cld(turns, stride)
    in_segment(s) = min(stride, turns - (s - 1) * stride)
    final = copy(coordinates)
    kept_turns = similar(final, T, (n, 6, segments))
    for s in 1:segments
        copyto!(view(kept_turns, :, :, s), final)
        TrackPad.track!(final, gl; nturns=in_segment(s))
    end
    kept = .!isnan.(final[:, 1])
    returned = dloss(final)
    size(returned) == (n, 6) || throw(DimensionMismatch(
        "the derivative of the loss must be an N×6 matrix, got $(size(returned))"))
    weights = copyto!(similar(coordinates), T.(returned))     # from the host or in another precision, too

    backend = get_backend(coordinates)
    slots, first_parameter = _on_backend(backend, slots_cpu), _on_backend(backend, first_cpu)
    n_elements = Int(gl.n_elems)
    m = min(n, batch_size === nothing ? _default_batch_size(T, n_elements, stride, n_parameters) :
               Int(batch_size))
    r, adjoint = similar(final, T, (m, 6)), similar(final, T, (m, 6))
    starts = similar(final, T, (m, 6, stride))
    inside = similar(final, T, (m, 6, n_elements))
    shares = similar(final, T, (m, n_parameters))
    kernel = _turn_back_kernel!(backend, TrackPad._batch_workgroup(backend))
    turn_back!(start, kept, count) =
        kernel(adjoint, shares, inside, start, kept, gl.elem_types, gl.fparams, gl.iparams, slots,
               first_parameter, gl.n_elems, gl.beti; ndrange=count)
    if backend isa KernelAbstractions.CPU
        # Enzyme compiles a derivative when it is first used. Several threads that do this at the
        # same time wait for each other forever, so one particle goes first, on one thread. What it
        # writes is overwritten below.
        fill!(starts, zero(T))
        fill!(adjoint, zero(T))
        turn_back!(view(starts, :, :, 1), fill!(similar(kept, 1), true), 1)
    end
    total = zeros(T, n_parameters)
    for particles in Iterators.partition(1:n, m)
        here = 1:length(particles)
        view(adjoint, here, :) .= view(weights, particles, :)
        fill!(shares, zero(T))
        kept_here = kept[particles]
        for s in segments:-1:1
            view(r, here, :) .= view(kept_turns, particles, :, s)
            for t in 1:in_segment(s)
                copyto!(view(starts, :, :, t), r)
                t < in_segment(s) && TrackPad.track!(r, gl)
            end
            for t in in_segment(s):-1:1
                turn_back!(view(starts, :, :, t), kept_here, length(particles))
                KernelAbstractions.synchronize(backend)
            end
        end
        total .+= vec(Array(sum(view(shares, here, :); dims=1)))
    end
    copyto!(gradient, invpermute!(total, order))
    return gradient
end
