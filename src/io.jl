"""
    io.jl

Lattice I/O utilities for TrackPad.jl:

- [`read_pals`](@ref)  — read a PALS-standard YAML lattice file
- [`read_madx`](@ref)  — read a MAD-X sequence / input file
- [`write_pals`](@ref) — write a TrackPad `Lattice` to a PALS YAML file
"""

import YAML

export read_pals, read_madx, write_pals

const _C_IO = 2.99792458e8  # m/s

# ============================================================
# ==================  PALS YAML Reader  ======================
# ============================================================

"""One ordered element definition in a selected PALS path."""
struct PALSResolvedElement
    name::String
    definition::Dict{String,Any}
end

"""
A single PALS branch resolved into an ordered element list.

Topology remains outside TrackPad; one selected tracking path is compiled into
a flat executable lattice.
"""
struct PALSResolvedBranch
    lattice_name::String
    name::String
    periodic::Bool
    elements::Vector{PALSResolvedElement}
    reference::Dict{String,Any}
end

mutable struct _PALSDocument
    elements::Dict{String,Dict{String,Any}}
    beamlines::Dict{String,Dict{String,Any}}
    lattices::Dict{String,Dict{String,Any}}
    uses::Vector{String}
end

_PALSDocument() = _PALSDocument(
    Dict{String,Dict{String,Any}}(),
    Dict{String,Dict{String,Any}}(),
    Dict{String,Dict{String,Any}}(),
    String[],
)

_pals_dict(x::AbstractDict) = Dict{String,Any}(string(k) => _pals_value(v) for (k, v) in x)
_pals_value(x::AbstractDict) = _pals_dict(x)
_pals_value(x::AbstractVector) = Any[_pals_value(v) for v in x]
_pals_value(x) = x

function _pals_facility(data::AbstractDict)
    root = _pals_dict(data)
    pals = get(root, "PALS", root)
    pals isa AbstractDict || throw(ArgumentError("PALS root must be a mapping"))
    return get(pals, "facility", pals)
end

function _pals_entries(facility)
    if facility isa AbstractVector
        return facility
    elseif facility isa AbstractDict
        return Any[Dict(string(k) => v) for (k, v) in facility]
    end
    throw(ArgumentError("PALS facility must be a list or mapping"))
end

function _pals_document(data::AbstractDict)
    doc = _PALSDocument()
    for item in _pals_entries(_pals_facility(data))
        item isa AbstractDict || throw(ArgumentError("Each PALS facility item must be a mapping"))
        length(item) == 1 || throw(ArgumentError("Each PALS facility item must contain one name"))
        name, raw = first(item)
        sname = string(name)
        if lowercase(sname) == "use"
            push!(doc.uses, string(raw))
            continue
        end
        raw isa AbstractDict ||
            throw(ArgumentError("PALS definition '$sname' must be a mapping"))
        definition = _pals_dict(raw)
        kind = uppercase(string(get(definition, "kind", "")))
        if kind == "BEAMLINE"
            doc.beamlines[sname] = definition
        elseif kind == "LATTICE"
            doc.lattices[sname] = definition
        else
            doc.elements[sname] = definition
        end
    end
    return doc
end

function _pals_deepmerge(base::Dict{String,Any}, override::Dict{String,Any})
    merged = deepcopy(base)
    for (key, value) in override
        if value isa AbstractDict && get(merged, key, nothing) isa AbstractDict
            merged[key] = _pals_deepmerge(
                _pals_dict(merged[key]),
                _pals_dict(value),
            )
        else
            merged[key] = deepcopy(value)
        end
    end
    return merged
end

function _pals_resolve_element_definition(name, doc::_PALSDocument;
                                           override=Dict{String,Any}(),
                                           stack=String[])
    name in stack && throw(ArgumentError("Circular PALS inheritance: $(join([stack; name], " -> "))"))
    local_definition = if haskey(doc.elements, name)
        deepcopy(doc.elements[name])
    else
        Dict{String,Any}()
    end
    merged_override = _pals_dict(override)
    inherit = get(merged_override, "inherit", get(local_definition, "inherit", nothing))
    if inherit !== nothing
        parent = string(inherit)
        haskey(doc.elements, parent) ||
            throw(ArgumentError("PALS element '$name' inherits unknown element '$parent'"))
        base = _pals_resolve_element_definition(parent, doc; stack=[stack; name])
        delete!(local_definition, "inherit")
        delete!(merged_override, "inherit")
        return _pals_deepmerge(_pals_deepmerge(base, local_definition), merged_override)
    end
    isempty(local_definition) && !haskey(merged_override, "kind") &&
        throw(ArgumentError("Unknown PALS element '$name'"))
    return _pals_deepmerge(local_definition, merged_override)
end

function _pals_branch_specs(lattice_name::String, lattice_def::Dict{String,Any})
    raw = get(lattice_def, "branches", Any[])
    raw isa AbstractVector ||
        throw(ArgumentError("PALS lattice '$lattice_name' branches must be a list"))
    specs = Tuple{String,Dict{String,Any}}[]
    for item in raw
        if item isa AbstractString
            push!(specs, (string(item), Dict{String,Any}()))
        elseif item isa AbstractDict && length(item) == 1
            name, definition = first(item)
            branch_def = definition === nothing ? Dict{String,Any}() :
                         definition isa AbstractDict ? _pals_dict(definition) :
                         throw(ArgumentError("PALS branch '$name' must be a mapping"))
            push!(specs, (string(name), branch_def))
        else
            throw(ArgumentError("Invalid branch entry in PALS lattice '$lattice_name'"))
        end
    end
    isempty(specs) && throw(ArgumentError("PALS lattice '$lattice_name' has no branches"))
    return specs
end

function _pals_choose_root(doc::_PALSDocument, lattice, branch, sequence)
    requested_lattice = lattice === nothing ? nothing : string(lattice)
    requested_branch = branch === nothing ? nothing : string(branch)
    if sequence !== nothing
        selected = string(sequence)
        if haskey(doc.lattices, selected)
            requested_lattice = selected
        elseif haskey(doc.beamlines, selected)
            requested_branch = selected
        else
            throw(ArgumentError("PALS lattice or BeamLine '$selected' was not found"))
        end
    end

    lattice_name = if requested_lattice !== nothing
        requested_lattice
    elseif !isempty(doc.uses)
        doc.uses[end]
    elseif !isempty(doc.lattices)
        last(collect(keys(doc.lattices)))
    else
        ""
    end

    if isempty(lattice_name)
        isempty(doc.beamlines) && throw(ArgumentError("No PALS Lattice or BeamLine found"))
        branch_name = requested_branch === nothing ? first(keys(doc.beamlines)) : requested_branch
        haskey(doc.beamlines, branch_name) ||
            throw(ArgumentError("PALS BeamLine '$branch_name' was not found"))
        return "", branch_name, deepcopy(doc.beamlines[branch_name])
    end

    haskey(doc.lattices, lattice_name) ||
        throw(ArgumentError("PALS lattice '$lattice_name' was not found"))
    specs = _pals_branch_specs(lattice_name, doc.lattices[lattice_name])
    index = requested_branch === nothing ? 1 : findfirst(spec -> spec[1] == requested_branch, specs)
    index === nothing &&
        throw(ArgumentError("PALS branch '$requested_branch' was not found in lattice '$lattice_name'"))
    branch_name, branch_override = specs[index]
    root_name = string(get(branch_override, "inherit", branch_name))
    branch_def = if haskey(branch_override, "kind") || haskey(branch_override, "line")
        _pals_deepmerge(get(doc.beamlines, root_name, Dict{String,Any}()), branch_override)
    else
        haskey(doc.beamlines, root_name) ||
            throw(ArgumentError("PALS branch '$branch_name' references unknown BeamLine '$root_name'"))
        _pals_deepmerge(doc.beamlines[root_name], branch_override)
    end
    delete!(branch_def, "inherit")
    return lattice_name, branch_name, branch_def
end

function _pals_expand_item!(result, item, doc, strict, stack)
    name, override = if item isa AbstractString
        string(item), Dict{String,Any}()
    elseif item isa AbstractDict && length(item) == 1
        raw_name, raw_override = first(item)
        raw_override === nothing && (raw_override = Dict{String,Any}())
        raw_override isa AbstractDict ||
            throw(ArgumentError("PALS line item '$raw_name' must be a mapping"))
        string(raw_name), _pals_dict(raw_override)
    else
        throw(ArgumentError("Invalid PALS BeamLine item '$item'"))
    end

    repeat_count = Int(get(override, "repeat", 1))
    delete!(override, "repeat")
    iszero(repeat_count) && return result
    direction = Int(get(override, "direction", 1))
    delete!(override, "direction")
    direction in (-1, 1) || throw(ArgumentError("PALS direction must be -1 or 1"))
    direction == -1 && strict &&
        throw(ArgumentError("PALS true direction reversal is not supported by TrackPad"))

    is_line = haskey(doc.beamlines, name) ||
              uppercase(string(get(override, "kind", ""))) == "BEAMLINE"
    expanded = PALSResolvedElement[]
    if is_line
        name in stack && throw(ArgumentError("Circular PALS BeamLine reference: $(join([stack; name], " -> "))"))
        definition = _pals_deepmerge(get(doc.beamlines, name, Dict{String,Any}()), override)
        line = get(definition, "line", Any[])
        line isa AbstractVector ||
            throw(ArgumentError("PALS BeamLine '$name' line must be a list"))
        for child in line
            _pals_expand_item!(expanded, child, doc, strict, [stack; name])
        end
        direction == -1 && reverse!(expanded)
    else
        definition = _pals_resolve_element_definition(name, doc; override=override)
        push!(expanded, PALSResolvedElement(name, definition))
    end

    copies = abs(repeat_count)
    repeat_count < 0 && reverse!(expanded)
    for _ in 1:copies
        for element in expanded
            push!(result, PALSResolvedElement(
                element.name, deepcopy(element.definition),
            ))
        end
    end
    return result
end

function _pals_reference(elements)
    for element in elements
        reference = get(element.definition, "ReferenceP", nothing)
        reference isa AbstractDict && return _pals_dict(reference)
    end
    return Dict{String,Any}()
end

"""
    resolve_pals(filename; lattice=nothing, branch=nothing, sequence=nothing,
                 strict=true) -> PALSResolvedBranch

Resolve one PALS lattice branch into an ordered list of element definitions.
This built-in resolver supports nested BeamLines, `repeat`, inline
definitions, inheritance, `use`, and branch selection.
"""
function resolve_pals(data::AbstractDict;
                      lattice::Union{String,Symbol,Nothing}=nothing,
                      branch::Union{String,Symbol,Nothing}=nothing,
                      sequence::Union{String,Symbol,Nothing}=nothing,
                      strict::Bool=true)
    doc = _pals_document(data)
    lattice_name, branch_name, branch_def =
        _pals_choose_root(doc, lattice, branch, sequence)
    line = get(branch_def, "line", Any[])
    line isa AbstractVector ||
        throw(ArgumentError("PALS branch '$branch_name' line must be a list"))
    elements = PALSResolvedElement[]
    for item in line
        _pals_expand_item!(elements, item, doc, strict, String[])
    end
    periodic = Bool(get(branch_def, "periodic", false))
    return PALSResolvedBranch(
        lattice_name, branch_name, periodic, elements, _pals_reference(elements),
    )
end

function resolve_pals(filename::AbstractString; kwargs...)
    data = YAML.load_file(filename; dicttype=Dict{String,Any})
    data isa AbstractDict || throw(ArgumentError("PALS document root must be a mapping"))
    return resolve_pals(data; kwargs...)
end

function _pals_species_defaults(species)
    key = lowercase(replace(string(species), "_" => "", "-" => ""))
    key in ("electron", "e") && return Float64(M_ELECTRON), -1.0
    key in ("positron", "e+") && return Float64(M_ELECTRON), 1.0
    key in ("proton", "p") && return Float64(M_PROTON), 1.0
    key in ("antiproton", "pbar") && return Float64(M_PROTON), -1.0
    return Float64(M_ELECTRON), -1.0
end

function _pals_beam(reference;
                    beam_energy::Union{Real,Nothing}=nothing,
                    mass::Union{Real,Nothing}=nothing,
                    charge::Union{Real,Nothing}=nothing)
    inferred_mass, inferred_charge =
        _pals_species_defaults(get(reference, "species_ref", "electron"))
    inferred_mass = Float64(get(reference, "mass_ref", inferred_mass))
    inferred_charge = Float64(get(reference, "charge_ref", inferred_charge))
    beam_mass = mass === nothing ? inferred_mass : Float64(mass)
    beam_charge = charge === nothing ? inferred_charge : Float64(charge)
    # `beam_energy` and PALS `E_tot_ref` are total energies; `pc_ref` is P0*c.
    if beam_energy !== nothing
        return Beam(Float64(beam_energy); mass=beam_mass, charge=beam_charge)
    elseif haskey(reference, "pc_ref")
        return Beam(; pc=Float64(reference["pc_ref"]), mass=beam_mass, charge=beam_charge)
    elseif haskey(reference, "E_tot_ref")
        return Beam(Float64(reference["E_tot_ref"]); mass=beam_mass, charge=beam_charge)
    else
        return Beam(1.0e9; mass=beam_mass, charge=beam_charge)
    end
end

"""
    read_pals(filename; lattice=nothing, branch=nothing, sequence=nothing,
              beam_energy=nothing, mass=nothing, charge=nothing,
              num_int_steps=nothing, strict=true)

Resolve and compile one PALS branch into a TrackPad `(Lattice, Beam)` pair.
Explicit beam keywords override `BeginningEle.ReferenceP`; otherwise the
reference species and momentum/total energy are used.

`num_int_steps` sets the symplectic integrator step count of the thick magnets
this reader builds -- the knob `read_madx` has always had, which the PALS
reader did not, so a PALS lattice was stuck at whatever each element's
constructor defaulted to. It is the more forgiving of the two: `read_madx`
takes an `Int` and nothing else, while here

* `nothing` (default) leaves every element at its own constructor default, so
  existing callers are unaffected;
* an `Integer` applies one count to every thick magnet;
* an `AbstractDict` applies a count per PALS kind (`"Quadrupole"`, `"Bend"`,
  ...), matched case-insensitively and through the same aliases the reader
  itself uses, so `"Bend"` and `"SBend"` name one element. Kinds the
  dictionary does not mention keep their default, as do the kinds whose
  elements carry no integrator at all -- `Corrector`, `Solenoid`, `RFCavity`
  and `ThinMultipole` take no step count, so naming one has no effect.

The knob matters because cost is linear in it: one step of the 4th-order
integrator is four body maps and three kicks, so a magnet at the default 10
steps costs 40 body maps and 30 kicks. Code that compares against a thin-lens
tracker slice by slice wants roughly `slices / 3` steps here for the same
number of kicks -- and gets better accuracy at that count, the integrator
being 4th order against the thin lens's 2nd.
"""
function read_pals(filename::AbstractString;
                   lattice::Union{String,Symbol,Nothing}=nothing,
                   branch::Union{String,Symbol,Nothing}=nothing,
                   sequence::Union{String,Symbol,Nothing}=nothing,
                   beam_energy::Union{Real,Nothing}=nothing,
                   mass::Union{Real,Nothing}=nothing,
                   charge::Union{Real,Nothing}=nothing,
                   num_int_steps::Union{Integer,AbstractDict,Nothing}=nothing,
                   strict::Bool=true)
    resolved = resolve_pals(
        filename;
        lattice=lattice, branch=branch, sequence=sequence, strict=strict,
    )
    return _compile_pals(
        resolved;
        beam_energy=beam_energy, mass=mass, charge=charge,
        num_int_steps=num_int_steps, strict=strict,
    )
end

"""Positive step count from a number that may have crossed a language."""
function _pals_as_steps(value, what::AbstractString)
    count = value isa Integer ? Int(value) : round(Int, value)
    count > 0 || throw(ArgumentError("$what must be positive, got $value"))
    return count
end

"""One kind's canonical spelling, so aliases share a step count.

`_pals_build_element` builds "Bend" and "SBend" as the same element, so a step
table that names one has to reach the other -- writers disagree about which
spelling they emit, and a lookup that missed would silently leave the magnet
at its default with nothing to show for it.
"""
function _pals_canonical_kind(kind::AbstractString)
    upper = uppercase(String(kind))
    return upper == "BEND" ? "SBEND" : upper
end

"""Integrator steps for one PALS kind, or `nothing` to keep the default."""
function _pals_int_steps(spec, kind::AbstractString)
    spec === nothing && return nothing
    spec isa Integer && return _pals_as_steps(spec, "num_int_steps")
    wanted = _pals_canonical_kind(kind)
    for (key, value) in pairs(spec)
        if _pals_canonical_kind(string(key)) == wanted
            return _pals_as_steps(value, "num_int_steps[$key]")
        end
    end
    return nothing
end

"""Splat into a constructor call: empty when the step count is unset."""
_pals_steps_kw(steps) = steps === nothing ? NamedTuple() : (num_int_steps = steps,)

function _compile_pals(resolved::PALSResolvedBranch;
                       beam_energy::Union{Real,Nothing}=nothing,
                       mass::Union{Real,Nothing}=nothing,
                       charge::Union{Real,Nothing}=nothing,
                       num_int_steps::Union{Integer,AbstractDict,Nothing}=nothing,
                       strict::Bool=true)
    beam = _pals_beam(
        resolved.reference; beam_energy=beam_energy, mass=mass, charge=charge,
    )
    elements = AbstractElement[]
    for occurrence in resolved.elements
        kind = uppercase(string(get(occurrence.definition, "kind", "DRIFT")))
        kind in ("BEGINNINGELE", "FORK", "PLACEHOLDER") && continue
        push!(elements, _pals_build_element(
            occurrence.name, occurrence.definition;
            strict=strict, beam_energy=beam.energy, beam_charge=beam.charge,
            beam_mass=beam.mass, num_int_steps=num_int_steps,
        ))
    end
    name = isempty(resolved.lattice_name) ? resolved.name : resolved.lattice_name
    lattice = Lattice(
        elements; name=Symbol(name), periodic=resolved.periodic,
    )
    return lattice, beam
end

_pals_get(d, names...; default=0.0) =
    something((get(d, name, nothing) for name in names)..., default)

function _pals_strength(group, order::Int, len::Float64; skew::Bool=false)
    prefix = skew ? "Ks" : "Kn"
    normalized = get(group, "$prefix$order", nothing)
    normalized !== nothing && return Float64(normalized)
    integrated = get(group, "$(prefix)$(order)L", nothing)
    integrated === nothing && return 0.0
    iszero(len) &&
        throw(ArgumentError("Integrated $prefix$order strength requires a nonzero length"))
    return Float64(integrated) / len
end

"""
An `SBend` with the strengths `K1, K2, K3` and their skew counterparts, turned by `tilt`
about the beam: it bends in the turned plane, and the reference frame is upright again
behind it.
"""
function _imported_bend(name, L, angle, e1, e2, normal, skew, tilt; kwargs...)
    coefficients(k) = [0.0, k[1], k[2] / 2, k[3] / 6]
    pb, pa = coefficients(normal), coefficients(skew)
    order = something(findlast(i -> !iszero(pa[i]) || !iszero(pb[i]), 1:4), 1) - 1
    rotation = iszero(tilt) ? NamedTuple() : (r1=_frame_rotation(tilt), r2=_frame_rotation(-tilt))
    return SBend(L, angle, e1, e2; name=Symbol(name), polynom_a=pa, polynom_b=pb,
                 max_order=order, rotation..., kwargs...)
end

# Coordinates in a frame turned by `angle` about the beam, from x towards y.
function _frame_rotation(angle)
    c, s = cos(angle), sin(angle)
    return [c 0 s 0 0 0; 0 c 0 s 0 0; -s 0 c 0 0 0; 0 -s 0 c 0 0; 0 0 0 0 1 0; 0 0 0 0 0 1.0]
end

"""
A `ThinMultipole` from integrated strengths in the MAD-X and PALS normalization, where
order `n` stands for `K x^n/n!`.
"""
function _integrated_multipole(name, len, normal, skew; strict::Bool)
    if any(!iszero, Iterators.drop(normal, 4)) || any(!iszero, Iterators.drop(skew, 4))
        message = "multipole '$name' has components above the octupole"
        strict && throw(ArgumentError("$message, which TrackPad does not support"))
        @warn "$message; they are ignored"
    end
    coefficients(k) = [n <= length(k) ? Float64(k[n]) / factorial(n - 1) : 0.0 for n in 1:4]
    return ThinMultipole(Float64(len), coefficients(skew), coefficients(normal);
                         name=Symbol(name), max_order=3)
end

function _pals_bend_length(d, bp)
    haskey(d, "length") && return Float64(d["length"])
    angle = Float64(get(bp, "angle_ref", 0.0))
    haskey(bp, "g_ref") && !iszero(bp["g_ref"]) &&
        return abs(angle / Float64(bp["g_ref"]))
    haskey(bp, "radius_ref") &&
        return abs(angle * Float64(bp["radius_ref"]))
    if haskey(bp, "L_chord")
        chord = Float64(bp["L_chord"])
        return iszero(angle) ? chord : chord * abs(angle) / (2sin(abs(angle) / 2))
    end
    if haskey(bp, "L_rectangle")
        chord = Float64(bp["L_rectangle"])
        return iszero(angle) ? chord : chord * abs(angle) / (2sin(abs(angle) / 2))
    end
    !iszero(angle) && throw(ArgumentError(
        "PALS Bend needs length, g_ref, radius_ref, L_chord, or L_rectangle",
    ))
    return 0.0
end

function _pals_build_element(name::String, d::Dict;
                             strict::Bool=true, beam_energy::Real=1.0e9,
                             beam_charge::Real=1.0, beam_mass::Real=M_ELECTRON,
                             num_int_steps::Union{Integer,AbstractDict,Nothing}=nothing)
    kind = string(get(d, "kind", "Drift"))
    steps = _pals_int_steps(num_int_steps, kind)
    steps_kw = _pals_steps_kw(steps)
    bp   = get(d, "BendP", Dict{String,Any}())
    len  = uppercase(kind) in ("BEND", "SBEND", "RBEND") ?
           _pals_bend_length(d, bp) : Float64(get(d, "length", 0.0))
    mmp  = get(d, "MagneticMultipoleP", Dict{String,Any}())
    rfp  = get(d, "RFP",               Dict{String,Any}())
    solp = get(d, "SolenoidP",         Dict{String,Any}())
    kp   = get(d, "KickerP",           Dict{String,Any}())
    bbp  = get(d, "BeamBeamP",         Dict{String,Any}())
    pp   = get(d, "PatchP",            Dict{String,Any}())
    k = uppercase(kind)

    function unsupported(message)
        strict && throw(ArgumentError("PALS $kind '$name': $message"))
        @warn "PALS $kind '$name': $message; ignored"
    end
    for group in (mmp, bp), (key, value) in group
        startswith(key, "tilt") && value isa Real && !iszero(value) &&
            unsupported("$key is not supported")
    end

    if k == "DRIFT"
        return Drift(len; name=Symbol(name))
    elseif k in ("MARKER", "INSTRUMENT", "MONITOR")
        return Marker(; name=Symbol(name))
    elseif k == "PATCH"
        return Patch(
            name=Symbol(name),
            x_offset=Float64(get(pp, "x_offset", 0.0)),
            y_offset=Float64(get(pp, "y_offset", 0.0)),
            z_offset=Float64(get(pp, "z_offset", 0.0)),
            x_pitch=Float64(get(pp, "x_pitch", 0.0)),
            y_pitch=Float64(get(pp, "y_pitch", 0.0)),
            tilt=Float64(get(pp, "tilt", 0.0)),
            t_offset=Float64(get(pp, "t_offset", 0.0)),
        )
    elseif k == "QUADRUPOLE"
        k1  = _pals_strength(mmp, 1, len)
        k1s = _pals_strength(mmp, 1, len; skew=true)
        pa  = k1s != 0 ? [0.0, k1s, 0.0, 0.0] : nothing
        return Quadrupole(len, k1; name=Symbol(name), polynom_a=pa, steps_kw...)
    elseif k == "SEXTUPOLE"
        k2  = _pals_strength(mmp, 2, len)
        k2s = _pals_strength(mmp, 2, len; skew=true)
        pa  = k2s != 0 ? [0.0, 0.0, k2s / 2, 0.0] : nothing    # polynom_a holds K/n!
        return Sextupole(len, k2; name=Symbol(name), polynom_a=pa, steps_kw...)
    elseif k == "OCTUPOLE"
        k3 = _pals_strength(mmp, 3, len)
        k3s = _pals_strength(mmp, 3, len; skew=true)
        pa = k3s != 0 ? [0.0, 0.0, 0.0, k3s / 6] : nothing
        return Octupole(len, k3; name=Symbol(name), polynom_a=pa, steps_kw...)
    elseif k in ("BEND", "SBEND", "RBEND")
        angle = Float64(get(bp, "angle_ref", 0.0))
        e1    = Float64(get(bp, "e1",        0.0))
        e2    = Float64(get(bp, "e2",        0.0))
        fint1 = Float64(get(bp, "edge1_int", 0.0))
        fint2 = Float64(get(bp, "edge2_int", fint1))
        hgap  = Float64(get(bp, "hgap",      0.0))
        if k == "RBEND"
            iszero(e1) && iszero(e2) || unsupported(
                "e1 and e2 of an RBend are ambiguous; write a Bend with its full face angles")
            e1 = e2 = angle / 2
        end
        strengths(skew) = Tuple(_pals_strength(mmp, n, len; skew=skew) for n in 1:3)
        return _imported_bend(name, len, angle, e1, e2, strengths(false), strengths(true), 0.0;
                              fint1=fint1, fint2=fint2, gap=2*hgap, steps_kw...)
    elseif k == "RFCAVITY"
        volt  = Float64(get(rfp, "voltage",   0.0))
        freq  = Float64(get(rfp, "frequency", 0.0))
        h     = Float64(get(rfp, "harmon",    1.0))
        phase = Float64(get(rfp, "phase",     0.0))
        lag   = freq > 0 ? phase * _C_IO / freq : 0.0
        return RFCavity(
            len, volt, freq, lag;
            name=Symbol(name), h=h, energy=Float64(beam_energy),
            charge=Float64(beam_charge),
        )
    elseif k == "CRABCAVITY"
        volt  = Float64(get(rfp, "voltage",   0.0))
        freq  = Float64(get(rfp, "frequency", 0.0))
        phase = Float64(get(rfp, "phase",     0.0))
        return CrabCavity(
            len; name=Symbol(name), volt=volt, freq=freq,
            phi=phase*2π, energy=Float64(beam_energy),
            charge=Float64(beam_charge),
        )
    elseif k == "SOLENOID"
        ks = Float64(get(solp, "Ksol", 0.0))
        return Solenoid(len, ks; name=Symbol(name))
    elseif k == "KICKER"
        hkick = Float64(_pals_get(kp, "Kn0", "hkick"; default=0.0))
        vkick = Float64(_pals_get(kp, "Ks0", "vkick"; default=0.0))
        return Corrector(len, hkick, vkick; name=Symbol(name))
    elseif k == "HKICKER"
        xkick = Float64(_pals_get(kp, "Kn0", "hkick"; default=0.0))
        return HKicker(; name=Symbol(name), L=len, xkick=xkick)
    elseif k == "VKICKER"
        ykick = Float64(_pals_get(kp, "Ks0", "vkick"; default=0.0))
        return VKicker(; name=Symbol(name), L=len, ykick=ykick)
    elseif k in ("MULTIPOLE", "THINMULTIPOLE")
        # KnNL is integrated. KnN is per length, or integrated if there is no length.
        orders = [parse(Int, m.captures[1]) for m in
                  (match(r"^K[ns](\d+)L?$", key) for key in keys(mmp)) if m !== nothing]
        integrated(prefix, n) = haskey(mmp, "$prefix$(n)L") ? Float64(mmp["$prefix$(n)L"]) :
            Float64(get(mmp, "$prefix$n", 0.0)) * (iszero(len) ? 1.0 : len)
        top = maximum(orders; init=0)
        return _integrated_multipole(name, len, [integrated("Kn", n) for n in 0:top],
                                     [integrated("Ks", n) for n in 0:top]; strict=strict)
    elseif k == "BEAMBEAM"
        # Thin strong-beam kick. The amplitude (see `beambeam_amplitude`) is built from
        # the strong-beam particle count and charge in the file and the weak
        # (reference) beam of the lattice; the strong charge defaults to the
        # weak-beam charge (same-species collider).
        sx = Float64(get(bbp, "sigma_x",    1e-3))
        sy = Float64(get(bbp, "sigma_y",    1e-3))
        npart = Float64(get(bbp, "N_particle", 0.0))
        qs = Float64(get(bbp, "charge", beam_charge))
        gamma_w = Float64(beam_energy) / Float64(beam_mass)   # beam_energy is total
        amplitude = _beambeam_amplitude(Float64(beam_mass), Float64(beam_charge), gamma_w, npart, qs)
        return StrongThinGaussianBeam(amplitude, sx, sy; name=Symbol(name),
                                      xoffset=Float64(get(bbp, "x_offset", 0.0)),
                                      yoffset=Float64(get(bbp, "y_offset", 0.0)))
    elseif k == "WIGGLER"
        # PALS carries no wiggler parameter group that TrackPad maps (period
        # length, peak field, harmonics), and a Wiggler cannot be built without
        # them; fall through to the unsupported-element policy.
        strict && throw(ArgumentError(
            "PALS element '$name' is a wiggler; TrackPad's PALS subset does not map " *
            "wiggler parameters (period length, peak field, harmonics). Construct " *
            "`Wiggler(L; lw, Bmax, By, energy=beam.energy, ...)` directly and " *
            "replace the element.",
        ))
        @warn "PALS: wiggler '$name' has no mapped parameters; using Drift"
        return Drift(len; name=Symbol(name))
    else
        strict && throw(ArgumentError(
            "PALS element '$name' has unsupported kind '$kind'",
        ))
        @warn "PALS: unsupported element kind '$kind' for '$name'; using Drift"
        return Drift(len; name=Symbol(name))
    end
end


# ============================================================
# ==================  MAD-X Reader  ==========================
# ============================================================

"""
    read_madx(filename; sequence=nothing, beam_energy=nothing,
              mass=nothing, charge=nothing, num_int_steps=nothing,
              strict=true, periodic=nothing) -> (Lattice, Beam)

Read a MAD-X lattice file (`.seq`, `.mad`, `.madx`) and return a `(Lattice, Beam)` pair.

Supports both `SEQUENCE ... ENDSEQUENCE` blocks and the
`NAME: LINE = (elem1, n*elem2, ...)` syntax with nested expansion. The space between
the elements of a sequence is filled with drifts, so the lattice has the length `L` of
the sequence; `AT`, `FROM`, `REFER` (`entry`, `centre`, `exit`), `REFPOS` and nested
sequences are understood, and overlapping elements are an error.

Supported constructs: variable assignments (`:=` deferred, `=` immediate),
element definitions, `LINE`/`SEQUENCE` definitions, `BEAM` commands, `USE,PERIOD=`,
`//` and `! ...` comments, `/* ... */` block comments, and arithmetic expressions.

# Unit conversions (MAD-X → TrackPad)
| MAD-X | Unit       | TrackPad | Unit          |
|-------|-----------|----------|---------------|
| VOLT  | MV        | volt     | V, over the charge number |
| FREQ  | MHz       | freq     | Hz            |
| LAG   | cycles    | lag      | m, `(1/2 - LAG) c/freq`, or `-LAG c/freq` for negative charge |
| HGAP  | m (half)  | gap      | m (full, ×2)  |

# Beam
The [`Beam`](@ref) is that of the `BEAM` command for the sequence, by the rules of MAD-X:
`PARTICLE` (a positron if it is missing), `MASS` and `CHARGE` for an ion or a particle MAD-X
does not know, and the first of `ENERGY`, `PC`, `GAMMA`, `BETA`, `BRHO`. A later `BEAM` changes
what it names and keeps the rest. `beam_energy` (total, eV), `mass` (eV) and `charge` replace
the values of the file. Without a `BEAM` the beam is a 1 GeV electron, with a warning.
"""
function read_madx(filename::AbstractString;
                   sequence::Union{String,Symbol,Nothing} = nothing,
                   beam_energy::Union{Real,Nothing} = nothing,
                   mass::Union{Real,Nothing} = nothing,
                   charge::Union{Real,Nothing} = nothing,
                   num_int_steps::Union{Integer,Nothing} = nothing,
                   strict::Bool = true,
                   periodic::Union{Bool,Nothing} = nothing)
    num_int_steps === nothing || num_int_steps > 0 ||
        throw(ArgumentError("num_int_steps must be positive"))
    text = read(filename, String)
    tokens = _madx_tokenize(text)

    # Variables table (pre-populated with constants)
    vars = Dict{String,Float64}(
        "pi"    => π,
        "twopi" => 2π,
        "e"     => exp(1.0),
        "degrad" => 180 / π,
        "raddeg" => π / 180,
        "clight" => _C_IO,
        # masses in GeV, those of `Beam` so that ENERGY = 10*PMASS has γ = 10
        "emass"  => M_ELECTRON / 1e9,
        "pmass"  => M_PROTON / 1e9,
        "nmass"  => _NEUTRON_MASS / 1e9,
        "mumass" => _MUON_MASS / 1e9,
        "umass"  => 0.93149410242,
        "qelect" => 1.602176634e-19,
        "hbar"   => 6.582119569e-25,
        "erad"   => classical_radius(M_ELECTRON, 1.0),
        "prad"   => classical_radius(M_PROTON, 1.0),
    )

    # Two-pass variable pre-scan: handles variables defined after their use
    _madx_prescan_vars!(tokens, vars)
    _madx_prescan_vars!(tokens, vars)   # second pass resolves forward refs

    type_defs  = Dict{String,Dict{String,Any}}()    # element name → params
    line_defs  = Dict{String,Vector{_MADXLineItem}}()
    sequences  = Dict{String,_MADXSequence}()
    use_period = Ref{String}("")
    use_is_periodic = Ref(false)
    beams = _MADXBeams(Dict{String,_MADXBeam}(), strict)

    _madx_parse!(
        tokens, vars, type_defs, line_defs, sequences, use_period,
        use_is_periodic, beams,
    )

    # Choose root sequence / line
    seq_name = if sequence !== nothing
        lowercase(string(sequence))
    elseif !isempty(use_period[])
        use_period[]
    else
        _madx_only_line(sequences, line_defs)
    end

    haskey(sequences, seq_name) || haskey(line_defs, seq_name) ||
        error("Sequence/LINE '$seq_name' not found in MAD-X file")

    beam = _madx_beam(
        beams, seq_name; beam_energy=beam_energy, mass=mass, charge=charge,
    )
    by_harmonic = Set{Symbol}()                 # cavities with HARMON and no FREQ

    # Build TrackPad elements (skip unknowns with a warning)
    unknown_types = Set{String}()
    function build(n)
        if !haskey(type_defs, n)
            n in unknown_types || @warn "MAD-X: element '$n' has no definition — skipped"
            push!(unknown_types, n)
            return nothing
        end
        return _madx_build_element(
            n, type_defs[n], type_defs;
            strict=strict, beam_energy=beam.energy, beam_charge=beam.charge,
            num_int_steps=num_int_steps, by_harmonic=by_harmonic,
        )
    end
    elements = _madx_expand(seq_name, sequences, line_defs, build)
    if !isempty(by_harmonic)
        # They were built for one turn per second.
        turns = beam.beta * _C_IO / sum(get_length, elements)
        elements = AbstractElement[
            e isa RFCavity && e.name in by_harmonic ?
            _replace_element_fields(e, (freq=e.freq * turns, lag=e.lag / turns)) : e
            for e in elements]
    end

    ring_boundary = periodic === nothing ? use_is_periodic[] : periodic
    lat = Lattice(
        elements; name=Symbol(seq_name), periodic=ring_boundary,
    )
    return lat, beam
end

const _MUON_MASS = 105.6583755e6                # eV
const _NEUTRON_MASS = 939.56542052e6            # eV, what MAD-X gives an ion without MASS

# The particles whose mass and charge MAD-X knows; it ignores MASS and CHARGE for them.
const _MADX_PARTICLES = Dict(
    "positron" => (M_ELECTRON, 1.0), "electron" => (M_ELECTRON, -1.0),
    "proton" => (M_PROTON, 1.0), "antiproton" => (M_PROTON, -1.0),
    "posmuon" => (_MUON_MASS, 1.0), "negmuon" => (_MUON_MASS, -1.0),
)

# What a BEAM command can fix the energy with. The first one given counts.
const _MADX_ENERGIES = ("energy", "pc", "gamma", "beta", "brho")

# A beam as MAD-X keeps it from one BEAM command to the next, with mass, ENERGY and PC in eV.
mutable struct _MADXBeam
    particle::String
    mass::Float64
    charge::Float64
    fixed::String                               # one of _MADX_ENERGIES, and its value
    value::Float64
    bv::Float64
    stale::String                               # attribute set by `beam->x = ...` since
end
_MADXBeam() = _MADXBeam("positron", M_ELECTRON, 1.0, "energy", 1.0e9, 1.0, "")

# The default beam is under "", the others under the name of their sequence.
struct _MADXBeams
    beams::Dict{String,_MADXBeam}
    strict::Bool
end

function _madx_unsupported_beam(beams::_MADXBeams, message)
    beams.strict && throw(ArgumentError("MAD-X BEAM: $message"))
    @warn "MAD-X BEAM: $message"
end

function _madx_beam_of(fixed, value, mass, charge)
    kw = (mass=mass, charge=charge)
    fixed == "energy" && return Beam(value; kw...)
    fixed == "pc" && return Beam(; pc=value, kw...)
    fixed == "gamma" && return Beam(value * mass; kw...)
    fixed == "beta" && return 0 < value < 1 ? Beam(mass / sqrt(1 - value^2); kw...) :
        throw(ArgumentError("MAD-X BEAM: BETA = $value is not between 0 and 1"))
    return Beam(; pc=value * _C_IO * abs(charge), kw...)                       # Bρ = P0/|q|
end

# A BEAM command with the attributes `given`: what it does not name stays, as in MAD-X.
function _madx_update_beam!(beams::_MADXBeams, beam::_MADXBeam, given)
    before = (beam.mass, beam.charge)
    energy = _madx_beam_of(beam.fixed, beam.value, before...).energy
    mass, charge = get(given, "mass", nothing), get(given, "charge", nothing)
    mass === nothing || (mass *= 1e9)
    if haskey(given, "particle")
        name = beam.particle = given["particle"]
        if haskey(_MADX_PARTICLES, name)
            beam.mass, beam.charge = _MADX_PARTICLES[name]
            same(x, y) = x === nothing || isapprox(x, y; rtol=1e-6)
            same(mass, beam.mass) && same(charge, beam.charge) || @warn(
                "MAD-X BEAM: MASS and CHARGE are ignored for PARTICLE=$name, as in MAD-X. " *
                "Use PARTICLE=ION for another particle.")
        elseif name == "ion"
            beam.mass, beam.charge = something(mass, _NEUTRON_MASS), something(charge, 1.0)
            mass === nothing && @warn(
                "MAD-X BEAM: PARTICLE=ION without MASS; MAD-X takes that of the neutron")
            charge === nothing && @warn("MAD-X BEAM: PARTICLE=ION without CHARGE; MAD-X takes +1")
        else
            mass === nothing && _madx_unsupported_beam(beams,
                "PARTICLE=$name is not known and has no MASS; MAD-X takes that of the electron")
            charge === nothing && _madx_unsupported_beam(beams,
                "PARTICLE=$name is not known and has no CHARGE; MAD-X takes +1")
            beam.mass, beam.charge = something(mass, M_ELECTRON), something(charge, 1.0)
        end
    elseif mass !== nothing
        beam.particle, beam.mass, beam.charge = "default", mass, something(charge, 1.0)
        charge === nothing && @warn("MAD-X BEAM: MASS without CHARGE; MAD-X takes +1")
    elseif charge !== nothing
        beam.particle == "ion" ? (beam.charge = charge) : charge == beam.charge || @warn(
            "MAD-X BEAM: CHARGE without MASS or PARTICLE is ignored for '$(beam.particle)', as in MAD-X")
    end
    named = [key for key in _MADX_ENERGIES if haskey(given, key)]
    if isempty(named)
        (beam.mass, beam.charge) == before || ((beam.fixed, beam.value) = ("energy", energy))
    else
        length(named) > 1 && @warn(
            "MAD-X BEAM: $(uppercase(named[1])) counts, $(uppercase(join(named[2:end], ", "))) ignored, as in MAD-X")
        beam.fixed = named[1]
        beam.value = given[named[1]] * (named[1] in ("energy", "pc") ? 1e9 : 1.0)
    end
    beam.bv = get(given, "bv", beam.bv)
    beam.stale = ""
    return beam
end

function _madx_beam(beams::_MADXBeams, sequence;
                    beam_energy::Union{Real,Nothing}=nothing,
                    mass::Union{Real,Nothing}=nothing,
                    charge::Union{Real,Nothing}=nothing)
    beam = get(beams.beams, sequence, get(beams.beams, "", nothing))
    if beam === nothing
        beam_energy === nothing && @warn(
            "the MAD-X file has no BEAM for '$sequence'; using a 1 GeV electron. Cavities get their " *
            "energy and charge from the beam: pass `beam_energy`, `mass` and `charge`.")
        beam = _MADXBeam("electron", M_ELECTRON, -1.0, "energy", 1.0e9, 1.0, "")
    end
    isempty(beam.stale) || _madx_unsupported_beam(beams,
        "`beam->$(beam.stale) = ...` changes one number and leaves the others as they were; " *
        "write BEAM, $(uppercase(beam.stale))=...")
    beam.bv == 1 || _madx_unsupported_beam(beams,
        "BV = $(beam.bv) reverses the fields of the sequence, which TrackPad does not do")
    m = mass === nothing ? beam.mass : Float64(mass)
    q = charge === nothing ? beam.charge : Float64(charge)
    beam_energy === nothing || return Beam(Float64(beam_energy); mass=m, charge=q)
    return _madx_beam_of(beam.fixed, beam.value, m, q)
end

# An item of a LINE: a name or a parenthesized list, repeated `count` times.
struct _MADXLineItem
    count::Int
    reversed::Bool
    target::Union{String,Vector{_MADXLineItem}}
end

# The line to read when the file has no USE: the only one that is not part of another.
function _madx_only_line(sequences, line_defs)
    used = Set{String}()
    collect_names(item::_MADXLineItem) =
        item.target isa String ? push!(used, item.target) : foreach(collect_names, item.target)
    foreach(items -> foreach(collect_names, items), values(line_defs))
    foreach(seq -> foreach(p -> push!(used, p.name), seq.placements), values(sequences))
    names = sort!([n for n in union(keys(sequences), keys(line_defs)) if !(n in used)])
    isempty(names) && error("No sequence or LINE definition found in MAD-X file")
    length(names) == 1 || throw(ArgumentError(
        "the MAD-X file has no USE and several lines: pass sequence= one of $(join(names, ", "))"))
    return only(names)
end

# ---- MAD-X sequence records ----
struct _MADXPlacement
    name::String
    at::Float64
    from::String        # element `at` is measured from; "" for the start of the sequence
end

struct _MADXSequence
    L::Float64
    refer::Float64      # part of an element ahead of its `at`: entry 0, centre 1/2, exit 1
    refpos::String      # element that marks the position of this sequence inside another
    placements::Vector{_MADXPlacement}
end

# ---- Tokenizer ----
function _madx_tokenize(text::AbstractString)
    # Remove comments: // ... EOL,  ! ... EOL,  /* ... */
    text = replace(text, r"//.*"    => " ")
    text = replace(text, r"!.*"     => " ")
    text = replace(text, r"/\*.*?\*/"s => " ")
    text = lowercase(text)

    tokens = String[]
    i = firstindex(text)
    while i <= lastindex(text)
        c = text[i]
        if isspace(c)
            i = nextind(text, i); continue
        elseif c == '"' || c == '\''
            j = nextind(text, i)
            while j <= lastindex(text) && text[j] != c
                j = nextind(text, j)
            end
            push!(tokens, text[i:j])
            i = j <= lastindex(text) ? nextind(text, j) : lastindex(text)+1
        elseif isdigit(c) || (c == '.' && i < lastindex(text) &&
                               isdigit(text[nextind(text,i)]))
            j = i
            while j <= lastindex(text)
                ch = text[j]
                nj = j < lastindex(text) ? nextind(text, j) : j
                if ch in "eE" && j > i
                    j = nj; continue
                end
                if ch in "+-" && j > i
                    prev = text[prevind(text, j)]
                    prev in "eE" || break
                    j = nj; continue
                end
                isdigit(ch) || ch in ".eE" || break
                j = nj
            end
            push!(tokens, text[i:prevind(text,j)])
            i = j
        elseif isletter(c) || c == '_'
            j = i
            while j <= lastindex(text)
                ch = text[j]
                (isletter(ch) || isdigit(ch) || ch in ('_', '.')) || break
                j = nextind(text, j)
            end
            push!(tokens, text[i:prevind(text,j)])
            i = j
        elseif c == ':' && i < lastindex(text) &&
               text[nextind(text,i)] == '='
            push!(tokens, ":=")
            i = nextind(text, nextind(text, i))
        else
            push!(tokens, string(c))
            i = nextind(text, i)
        end
    end
    return tokens
end

# ---- Variable pre-scanner ----
# Walk the token stream and evaluate all  name = expr  and  name := expr  assignments.
# This handles the common MAD-X pattern of variables defined *after* they are
# referenced in element defs via  :=  (deferred evaluation).
function _madx_prescan_vars!(tokens, vars)
    n = length(tokens)
    i = 1
    while i <= n
        statement_start = i == 1 || tokens[i-1] == ";"
        if statement_start && i+1 <= n && tokens[i+1] in ("=", ":=")
            name = tokens[i]
            if !isempty(name) && (isletter(name[1]) || name[1] == '_')
                s = _MADXState(tokens, i+2)
                try
                    val = _eval_expr!(s, vars)
                    isa(val, Number) && (vars[name] = Float64(val))
                catch
                end
                i = i + 2
                continue
            end
        end
        i += 1
    end
end

# ---- Parser state ----
mutable struct _MADXState
    tokens::Vector{String}
    pos::Int
end

_peek(s::_MADXState)  = s.pos <= length(s.tokens) ? s.tokens[s.pos] : ""
_next!(s::_MADXState) = (t = _peek(s); s.pos += 1; t)
_done(s::_MADXState)  = s.pos > length(s.tokens)

function _madx_consume_until_semi!(s)
    while !_done(s) && _peek(s) != ";"; _next!(s); end
    !_done(s) && _next!(s)
end

function _madx_parse!(tokens, vars, type_defs, line_defs, sequences, use_period,
                      use_is_periodic, beams)
    s = _MADXState(tokens, 1)
    while !_done(s)
        tok = _peek(s)
        (tok == ";" || tok == "") && (_next!(s); continue)

        # NAME := expr
        if s.pos+1 <= length(s.tokens) && s.tokens[s.pos+1] == ":="
            name = _next!(s); _next!(s)
            vars[name] = _eval_expr!(s, vars)
            _madx_consume_until_semi!(s); continue
        end
        # NAME = expr
        if s.pos+1 <= length(s.tokens) && s.tokens[s.pos+1] == "="
            name = _next!(s); _next!(s)
            vars[name] = _eval_expr!(s, vars)
            _madx_consume_until_semi!(s); continue
        end
        # NAME : definition
        if s.pos+1 <= length(s.tokens) && s.tokens[s.pos+1] == ":"
            name = _next!(s); _next!(s)
            _madx_parse_def!(
                s, name, vars, type_defs, line_defs, sequences, beams,
            )
            continue
        end
        # BEAM command
        if tok == "beam"
            _next!(s); _madx_parse_beam!(s, vars, beams); continue
        end
        if tok == "resbeam"
            _next!(s); _madx_parse_beam!(s, vars, beams; reset=true); continue
        end
        # USE command — extract period/sequence name
        if tok == "use"
            _next!(s)
            _madx_parse_use!(s, use_period, use_is_periodic)
            continue
        end
        # Unknown statement — skip until semicolon
        _next!(s); _madx_consume_until_semi!(s)
    end
end

function _madx_parse_def!(s, name, vars, type_defs, line_defs, sequences,
                          beams)
    kw = uppercase(_next!(s))

    if kw == "BEAM"
        _madx_parse_beam!(s, vars, beams)
        return
    end

    if kw == "LINE"
        # NAME: LINE = (elem1, n*elem2, ...)
        _peek(s) == "=" && _next!(s)
        items = _madx_parse_line_list!(s)
        line_defs[name] = items
        _madx_consume_until_semi!(s)
        return
    end

    if kw == "SEQUENCE"
        header = _madx_parse_params!(s, vars)
        haskey(header, "l") || throw(ArgumentError("MAD-X sequence '$name' has no length L"))
        reference = get(header, "refer", "centre")
        refer = get(Dict("entry" => 0.0, "centre" => 0.5, "center" => 0.5, "exit" => 1.0), reference, NaN)
        isnan(refer) && throw(ArgumentError("MAD-X sequence '$name': unknown REFER=$reference"))
        _madx_consume_until_semi!(s)
        placements = _MADXPlacement[]
        while !_done(s) && _peek(s) != "endsequence"
            _madx_parse_seq_elem!(s, placements, type_defs, vars)
        end
        !_done(s) && _next!(s)
        _madx_consume_until_semi!(s)
        sequences[name] = _MADXSequence(
            Float64(header["l"]), refer, get(header, "refpos", ""), placements)
        return
    end

    # Regular element definition
    params = _madx_parse_params!(s, vars)
    params["_type"] = kw
    if haskey(type_defs, name)
        merge!(type_defs[name], params)
    else
        type_defs[name] = params
    end
    _madx_consume_until_semi!(s)
end

# Parse a LINE item list: (elem1, 3*elem2, -line3, -2*(elem4, elem5), ...)
function _madx_parse_line_list!(s)
    items = _MADXLineItem[]
    _peek(s) == "(" && _next!(s)
    while !_done(s) && _peek(s) != ")" && _peek(s) != ";"
        _peek(s) == "," && (_next!(s); continue)
        reversed = _peek(s) == "-"
        reversed && _next!(s)
        count = 1
        if s.pos < length(s.tokens) && s.tokens[s.pos+1] == "*"
            count = something(tryparse(Int, _next!(s)), -1)
            _next!(s)   # consume *
            count >= 0 && _peek(s) != "-" || throw(ArgumentError(
                "MAD-X LINE: repetition is written n*name or -n*name"))
        end
        push!(items, _MADXLineItem(
            count, reversed, _peek(s) == "(" ? _madx_parse_line_list!(s) : _next!(s)))
    end
    _peek(s) == ")" && _next!(s)
    return items
end

# An array value `{a, b, ...}`, as in `KNL := {0, 0.1}`.
function _madx_parse_array!(s, vars)
    values = Float64[]
    _next!(s)
    while !_done(s) && !(_peek(s) in ("}", ";"))
        _peek(s) == "," ? _next!(s) : push!(values, _eval_expr!(s, vars))
    end
    _peek(s) == "}" && _next!(s)
    return values
end

# Parameters whose value is a name, not an expression.
const _MADX_NAME_KEYS = ("refer", "refpos", "from")

function _madx_parse_params!(s, vars)
    params = Dict{String,Any}()
    _peek(s) == "," && _next!(s)
    while !_done(s) && _peek(s) != ";" && _peek(s) != "endsequence"
        key = _peek(s)
        (key == "," || key == "") && (_next!(s); continue)
        key == ";" && break
        _next!(s)
        if _peek(s) in ("=", ":=")
            _next!(s)
            params[key] = key in _MADX_NAME_KEYS ? strip(_next!(s), ['"', '\'']) |> String :
                _peek(s) == "{" ? _madx_parse_array!(s, vars) : _eval_expr!(s, vars)
        else
            params[key] = true
        end
        _peek(s) == "," && _next!(s)
    end
    return params
end

function _madx_parse_seq_elem!(s, placements, type_defs, vars)
    tok = _peek(s)
    (tok == ";" || tok == "") && (_next!(s); return)
    name = _next!(s)
    if _peek(s) in ("=", ":=")                  # an assignment among the elements
        _next!(s)
        vars[name] = _eval_expr!(s, vars)
        _madx_consume_until_semi!(s)
        return
    elseif _peek(s) == ":"
        _next!(s)
        kw = uppercase(_next!(s))
        params = _madx_parse_params!(s, vars)
        params["_type"] = kw
        type_defs[name] = params
        place = params
    else
        _peek(s) == "," && _next!(s)
        extra = _madx_parse_params!(s, vars)
        place = extra
        if haskey(type_defs, name)
            merge!(type_defs[name], extra)
        else
            type_defs[name] = extra
        end
    end
    haskey(place, "at") || throw(ArgumentError("MAD-X element '$name' in a sequence has no AT"))
    push!(placements, _MADXPlacement(name, Float64(place["at"]), get(place, "from", "")))
    _madx_consume_until_semi!(s)
end

# `beam, x=...`, `beam->x = ...` and `beam%sequence->x = ...`, after the word BEAM.
function _madx_parse_beam!(s, vars, beams::_MADXBeams; reset::Bool=false)
    sequence = ""
    if _peek(s) == "%"
        _next!(s); sequence = _next!(s)
    end
    assigned = _peek(s) == "-" && s.pos < length(s.tokens) && s.tokens[s.pos+1] == ">"
    assigned && (_next!(s); _next!(s))
    given = Dict{String,Any}()
    while !_done(s) && _peek(s) != ";"
        key = _next!(s)
        _peek(s) in ("=", ":=") || continue                   # a comma or a flag
        _next!(s)
        if key == "sequence"
            sequence = strip(_next!(s), ['"', '\''])
        elseif key == "particle"
            given[key] = strip(_next!(s), ['"', '\''])
        elseif key in ("mass", "charge", "bv") || key in _MADX_ENERGIES
            given[key] = _eval_expr!(s, vars)
        else
            while !_done(s) && !(_peek(s) in (",", ";")); _next!(s); end
        end
    end
    _madx_consume_until_semi!(s)

    reset && (beams.beams[sequence] = _MADXBeam(); return)
    if !assigned
        beam = get!(_MADXBeam, beams.beams, sequence)
        return _madx_update_beam!(beams, beam, given)
    end
    # MAD-X stores the number and computes nothing from it until the next BEAM, which takes the
    # energy, mass and charge as they are then.
    beam = get(beams.beams, sequence, nothing)
    beam === nothing && return
    for (key, value) in given
        if key == "bv"
            beam.bv = value
            continue
        end
        energy = _madx_beam_of(beam.fixed, beam.value, beam.mass, beam.charge).energy
        key == "mass" && (beam.mass = value * 1e9)
        key == "charge" && (beam.charge = value)
        beam.fixed, beam.value = "energy", key == "energy" ? value * 1e9 : energy
        beam.stale = key
    end
end

function _madx_parse_use!(s, use_period, use_is_periodic)
    _peek(s) == "," && _next!(s)
    while !_done(s) && _peek(s) != ";"
        key = _peek(s)
        key == "," && (_next!(s); continue)
        _next!(s)
        if _peek(s) in ("=", ":=")
            _next!(s)
            val = _peek(s)
            if key in ("period", "sequence") && !isempty(val) &&
               (isletter(val[1]) || val[1] == '_')
                use_period[] = val                  # the last USE counts, as in MAD-X
                use_is_periodic[] = key == "period"
                _next!(s)
            else
                _next!(s)  # skip value
            end
        end
    end
    _madx_consume_until_semi!(s)
end

# ---- LINE recursive expansion ----
# Names of the elements of a line in order. Reversing a line reverses the lines inside it
# too (twice reversed is forward again); a single element is not changed by it.
function _madx_expand_line(items::Vector{_MADXLineItem}, line_defs, reversed::Bool=false, depth::Int=0)
    depth > 200 && error("LINE expansion depth exceeded (circular reference?)")
    result = String[]
    for item in (reversed ? Iterators.reverse(items) : items)
        inner = item.target isa String ? get(line_defs, item.target, nothing) : item.target
        names = inner === nothing ? [item.target] :
            _madx_expand_line(inner, line_defs, xor(reversed, item.reversed), depth + 1)
        for _ in 1:item.count; append!(result, names); end
    end
    return result
end

# ---- Expression evaluator ----
function _eval_expr!(s::_MADXState, vars::Dict)
    left = _eval_term!(s, vars)
    while !_done(s) && _peek(s) in ("+", "-")
        op = _next!(s)
        right = _eval_term!(s, vars)
        left = op == "+" ? left + right : left - right
    end
    return left
end

function _eval_term!(s, vars)
    left = _eval_factor!(s, vars)
    while !_done(s) && _peek(s) in ("*", "/")
        op = _next!(s)
        right = _eval_factor!(s, vars)
        left = op == "*" ? left * right : left / right
    end
    return left
end

function _eval_factor!(s, vars)
    b = _eval_base!(s, vars)
    if !_done(s) && _peek(s) == "^"
        _next!(s)
        return b ^ _eval_factor!(s, vars)
    end
    return b
end

function _eval_base!(s, vars)
    tok = _peek(s)
    if tok == "-"; _next!(s); return -_eval_base!(s, vars); end
    if tok == "+"; _next!(s); return  _eval_base!(s, vars); end
    if tok == "("
        _next!(s)
        v = _eval_expr!(s, vars)
        _peek(s) == ")" && _next!(s)
        return v
    end
    if !isempty(tok) && (isdigit(tok[1]) || tok[1] == '.')
        _next!(s); return parse(Float64, tok)
    end
    name = _next!(s)
    _peek(s) == "-" && s.pos < length(s.tokens) && s.tokens[s.pos+1] == ">" && throw(ArgumentError(
        "MAD-X attribute access '$name->...' is not supported"))
    if _peek(s) == "("
        _next!(s)
        arg1 = _eval_expr!(s, vars)
        arg2 = nothing
        if _peek(s) == ","
            _next!(s); arg2 = _eval_expr!(s, vars)
        end
        _peek(s) == ")" && _next!(s)
        return _call_builtin(name, arg1, arg2)
    end
    return Float64(get(vars, name, 0.0))
end

function _call_builtin(f, a, b)
    f == "sqrt"  && return sqrt(max(a, 0.0))
    f == "sin"   && return sin(a)
    f == "cos"   && return cos(a)
    f == "tan"   && return tan(a)
    f == "asin"  && return asin(clamp(a, -1.0, 1.0))
    f == "acos"  && return acos(clamp(a, -1.0, 1.0))
    f == "atan"  && return b === nothing ? atan(a) : atan(a, b)
    f == "exp"   && return exp(a)
    f == "log"   && return log(abs(a))
    f == "log10" && return log10(abs(a))
    f == "abs"   && return abs(a)
    f == "sign"  && return sign(a)
    f == "floor" && return floor(a)
    f == "ceil"  && return ceil(a)
    f == "round" && return round(a)
    f == "table" && return 0.0
    @warn "Unknown MAD-X function '$f' — returning 0"
    return 0.0
end

# ---- Sequence expansion ----

"""
    _madx_expand(name, sequences, line_defs, build) -> Vector{AbstractElement}

The elements of a `LINE`, or of a `SEQUENCE` with the drifts between its elements. A
sequence may contain other sequences and lines. `build(name)` makes one element.
"""
function _madx_expand(name, sequences, line_defs, build; inside=String[])
    name in inside && throw(ArgumentError("MAD-X sequence '$name' contains itself"))
    inside = [inside; name]
    block(n) = haskey(sequences, n) || haskey(line_defs, n) ?
        _madx_expand(n, sequences, line_defs, build; inside=inside) :
        AbstractElement[e for e in (build(n),) if e !== nothing]
    haskey(sequences, name) ||
        return reduce(vcat, map(block, _madx_expand_line(line_defs[name], line_defs)); init=AbstractElement[])

    seq = sequences[name]
    positions = _madx_positions(name, seq)
    placed = map(seq.placements, positions) do p, at
        elements = block(p.name)
        L = sum(get_length, elements; init=0.0)
        # A nested sequence can be placed by one of its elements.
        ahead = haskey(sequences, p.name) && !isempty(sequences[p.name].refpos) ?
            _madx_refpos(p.name, sequences[p.name]) : seq.refer * L
        (name=p.name, entry=at - ahead, L=L, elements=elements)
    end
    # By centre: a marker on the face of a magnet stays on its side whatever REFER is.
    placed = sort(placed; by = p -> p.entry + p.L / 2)

    line = AbstractElement[]
    s, last = 0.0, "the start of the sequence"
    function drift_to!(position, next)
        gap = position - s
        gap < -_MADX_OVERLAP && throw(ArgumentError(
            "MAD-X sequence '$name': '$next' at s = $position m overlaps $last by $(-gap) m"))
        gap > _MADX_ROUNDOFF && push!(line, Drift(gap; name=Symbol("drift_", length(line) + 1)))
    end
    for p in placed
        drift_to!(p.entry, p.name)
        append!(line, p.elements)
        s, last = p.entry + p.L, "'$(p.name)'"
    end
    drift_to!(seq.L, "the end of the sequence")
    return line
end

# Positions in sequence files are rounded: smaller overlaps are ignored, and so are gaps
# that are roundoff of the sums.
const _MADX_OVERLAP = 1e-6
const _MADX_ROUNDOFF = 1e-9

# `at` of every placement from the start of the sequence, with FROM resolved.
function _madx_positions(name, seq::_MADXSequence)
    index = Dict(p.name => i for (i, p) in Iterators.reverse(enumerate(seq.placements)))
    function position(i, depth=0)
        p = seq.placements[i]
        isempty(p.from) && return p.at
        haskey(index, p.from) || throw(ArgumentError(
            "MAD-X sequence '$name': '$(p.name)' is placed FROM '$(p.from)', which is not in it"))
        depth > length(seq.placements) && throw(ArgumentError(
            "MAD-X sequence '$name': circular FROM at '$(p.name)'"))
        return p.at + position(index[p.from], depth + 1)
    end
    return [position(i) for i in eachindex(seq.placements)]
end

function _madx_refpos(name, seq::_MADXSequence)
    i = findfirst(p -> p.name == seq.refpos, seq.placements)
    i === nothing && throw(ArgumentError("MAD-X sequence '$name' has no element REFPOS='$(seq.refpos)'"))
    return _madx_positions(name, seq)[i]
end

# ---- Standard MAD-X base types ----
const _MADX_BASE_TYPES = Set(("DRIFT","MARKER","QUADRUPOLE","SEXTUPOLE","OCTUPOLE",
    "SBEND","RBEND","RFCAVITY","CRABCAVITY","SOLENOID","KICKER","HKICKER","VKICKER",
    "MULTIPOLE","DIPEDGE","MONITOR","INSTRUMENT","HMONITOR","VMONITOR","IP",
    "SEQUENCE","LINE","BEAM"))

function _madx_resolve_base(type_name, type_defs, depth=0)
    uppercase(type_name) in _MADX_BASE_TYPES && return Dict{String,Any}()
    lname = lowercase(type_name)
    (haskey(type_defs, lname) && depth < 100) || return Dict{String,Any}()
    parent = type_defs[lname]
    ancestor = _madx_resolve_base(get(parent, "_type", ""), type_defs, depth + 1)
    return isempty(ancestor) ? parent : merge(ancestor, parent, Dict("_type" => ancestor["_type"]))
end

# ---- MAD-X element builder ----
function _madx_build_element(name::String, d::Dict, type_defs::Dict;
                             strict::Bool=true, beam_energy::Real=1.0e9,
                             beam_charge::Real=1.0,
                             num_int_steps::Union{Integer,Nothing}=nothing,
                             by_harmonic::Set{Symbol}=Set{Symbol}())
    # `nothing` keeps each element constructor's own default, which differs by
    # type (see the elements guide); an explicit value overrides all of them.
    steps = _pals_steps_kw(num_int_steps)
    type_kw = uppercase(get(d, "_type", "DRIFT"))
    base    = _madx_resolve_base(type_kw, type_defs)
    p       = merge(base, d)
    mtype   = uppercase(get(base, "_type", type_kw))
    mtype in _MADX_BASE_TYPES || (mtype = type_kw)

    L      = Float64(get(p, "l",      0.0))
    k1     = Float64(get(p, "k1",     0.0))
    k1s    = Float64(get(p, "k1s",    0.0))
    k2     = Float64(get(p, "k2",     0.0))
    k2s    = Float64(get(p, "k2s",    0.0))
    k3     = Float64(get(p, "k3",     0.0))
    k3s    = Float64(get(p, "k3s",    0.0))
    angle  = Float64(get(p, "angle",  0.0))
    e1     = Float64(get(p, "e1",     0.0))
    e2     = Float64(get(p, "e2",     0.0))
    fint   = Float64(get(p, "fint",   0.0))
    fintx  = Float64(get(p, "fintx", -1.0))
    fint2  = fintx < 0 ? fint : fintx
    hgap   = Float64(get(p, "hgap",   0.0))
    gap    = 2.0 * hgap
    # The kick of a MAD-X cavity does not depend on the charge: VOLT is the energy gain in MV.
    volt   = Float64(get(p, "volt",   0.0)) * 1e6 / abs(beam_charge)
    freq   = Float64(get(p, "freq",   0.0)) * 1e6
    lag_c  = Float64(get(p, "lag",    0.0))
    h_     = Float64(get(p, "harmon", 1.0))
    ks     = Float64(get(p, "ks",     0.0))
    hkick  = Float64(get(p, "hkick",  0.0))
    vkick  = Float64(get(p, "vkick",  0.0))
    kick   = Float64(get(p, "kick",   0.0))
    tilt   = Float64(get(p, "tilt",   0.0))
    sname  = Symbol(name)

    # What the element cannot represent is an error, or a warning with strict=false.
    function unsupported(message)
        strict && throw(ArgumentError("MAD-X $(lowercase(mtype)) '$name': $message"))
        @warn "MAD-X $(lowercase(mtype)) '$name': $message; ignored"
    end
    reject(keys...) = for key in keys
        any(!iszero, get(p, key, 0.0)) && unsupported("$(uppercase(key)) is not supported")
    end
    # Strengths (K + iKs) of order n in a magnet turned by TILT about the beam.
    turned(n, normal, skew) = reim((normal + im * skew) * cis(-(n + 1) * tilt))

    if mtype in ("DRIFT", "INSTRUMENT", "MONITOR", "HMONITOR", "VMONITOR")
        return iszero(L) ? Marker(; name=sname) : Drift(L; name=sname)
    elseif mtype in ("MARKER", "IP")
        return Marker(; name=sname)
    elseif mtype == "QUADRUPOLE"
        kn, ks1 = turned(1, k1, k1s)
        pa = ks1 != 0 ? [0.0, ks1, 0.0, 0.0] : nothing
        return Quadrupole(
            L, kn;
            name=sname, polynom_a=pa, steps...,
        )
    elseif mtype == "SEXTUPOLE"
        kn, ks2 = turned(2, k2, k2s)
        pa = ks2 != 0 ? [0.0, 0.0, ks2 / 2, 0.0] : nothing     # polynom_a holds K/n!
        return Sextupole(
            L, kn;
            name=sname, polynom_a=pa, steps...,
        )
    elseif mtype == "OCTUPOLE"
        kn, ks3 = turned(3, k3, k3s)
        pa = ks3 != 0 ? [0.0, 0.0, 0.0, ks3 / 6] : nothing
        return Octupole(
            L, kn;
            name=sname, polynom_a=pa, steps...,
        )
    elseif mtype in ("SBEND", "RBEND")
        reject("k0s", "h1", "h2")
        arc = mtype == "SBEND" || iszero(angle) ? L : L * angle / (2sin(angle / 2))
        k0 = Float64(get(p, "k0", 0.0))
        iszero(k0) || any(length -> isapprox(k0, angle / length; rtol=1e-6), (arc, L)) ||
            unsupported("K0 differs from ANGLE/L")
        # The pole faces of an RBEND are parallel; E1 and E2 are added to that.
        face = mtype == "RBEND" ? angle / 2 : 0.0
        return _imported_bend(sname, arc, angle, e1 + face, e2 + face,
                              (k1, k2, k3), (k1s, k2s, k3s), tilt;
                              fint1=fint, fint2=fint2, gap=gap, steps...)
    elseif mtype == "RFCAVITY"
        if iszero(freq) && haskey(p, "harmon")
            freq = h_
            push!(by_harmonic, sname)
        end
        # MAD-X: ΔE = VOLT sin(2π LAG - ωt); here ΔE = q volt sin(ω(z + lag)/c) with z = -ct.
        turns = mod(beam_charge > 0 ? 0.5 - lag_c : -lag_c, 1.0)
        lag_m = freq > 0 ? turns * _C_IO / freq : 0.0
        return RFCavity(
            L, volt, freq, lag_m;
            name=sname, h=h_, energy=Float64(beam_energy),
            charge=Float64(beam_charge),
        )
    elseif mtype == "CRABCAVITY"
        reject("tilt")
        phi = lag_c * 2π + (beam_charge > 0 ? 0.0 : π)
        return CrabCavity(
            L; name=sname, volt=volt, freq=freq,
            phi=phi, energy=Float64(beam_energy),
            charge=Float64(beam_charge),
        )
    elseif mtype == "SOLENOID"
        iszero(L) && reject("ksi")
        return Solenoid(L, ks; name=sname)
    elseif mtype in ("KICKER", "HKICKER", "VKICKER")
        reject("sinkick")
        xk = mtype == "VKICKER" ? 0.0 : mtype == "HKICKER" && kick != 0 ? kick : hkick
        yk = mtype == "HKICKER" ? 0.0 : mtype == "VKICKER" && kick != 0 ? kick : vkick
        xk, yk = reim((xk + im * yk) * cis(tilt))
        return Corrector(L, xk, yk; name=sname)
    elseif mtype == "MULTIPOLE"
        array(key) = (value = get(p, key, Float64[]); value isa AbstractVector ? value : Float64[value])
        knl, ksl = array("knl"), array("ksl")
        reject("angle")
        if any(!iszero, first(knl, 1)) || any(!iszero, first(ksl, 1))
            # MAD-X can bend the reference orbit with it, which a kick does not.
            message = "MAD-X multipole '$name' has a dipole component (KNL[0] or KSL[0])"
            strict && throw(ArgumentError(
                "$message; TrackPad has no thin bend. Pass strict=false to use a plain kick"))
            @warn "$message; applied as a kick that does not bend the reference orbit"
        end
        padded(k) = [k; zeros(max(length(knl), length(ksl)) - length(k))]
        strengths = [turned(n - 1, kn, ks) for (n, (kn, ks)) in enumerate(zip(padded(knl), padded(ksl)))]
        return _integrated_multipole(name, L, first.(strengths), last.(strengths); strict=strict)
    elseif mtype == "DIPEDGE"
        reject("h")
        return Marker(; name=sname)
    else
        strict && throw(ArgumentError(
            "MAD-X element '$name' has unsupported type '$mtype'",
        ))
        @warn "MAD-X: unknown type '$mtype' for '$name'; using Drift/Marker"
        return L > 0 ? Drift(L; name=sname) : Marker(; name=sname)
    end
end


# ============================================================
# ==================  PALS YAML Writer  ======================
# ============================================================

"""
    write_pals(filename, lat; beam=nothing, lattice_name=string(lat.name),
               branch_name="main", periodic=nothing)

Write a canonical PALS document containing a `BeginningEle`, one `BeamLine`,
one `Lattice`, and a final `use` statement. Repeated TrackPad element names are
given occurrence-specific PALS names so no parameters are lost.

The file describes one beam, `beam`, or a 1 GeV electron without it. A cavity gets the energy and
charge of that beam when the file is read; there is a warning if it has others now.
"""
function write_pals(filename::AbstractString, lat::Lattice;
                    beam::Union{Beam,Nothing} = nothing,
                    lattice_name::String = string(lat.name),
                    branch_name::String = "main",
                    sequence_name::Union{String,Nothing} = nothing,
                    periodic::Union{Bool,Nothing} = nothing)
    sequence_name !== nothing && (branch_name = sequence_name)
    branch_periodic = periodic === nothing ? lat.periodic : periodic
    used_names = Dict{String,Int}()
    element_names = String[]
    facility = Any[]

    reference_beam = beam === nothing ? Beam(1.0e9) : beam
    push!(facility, Dict(
        "beginning" => Dict(
            "kind" => "BeginningEle",
            "ReferenceP" => _pals_reference_definition(reference_beam),
        ),
    ))
    push!(element_names, "beginning")
    other_beam = Tuple{String,Union{RFCavity,CrabCavity}}[]

    for elem in lat.elements
        base_name = string(_elem_name(elem))
        occurrence = get(used_names, base_name, 0) + 1
        used_names[base_name] = occurrence
        pals_name = occurrence == 1 ? base_name : "$(base_name)__$(occurrence)"
        push!(facility, Dict(pals_name => _pals_element_definition(elem)))
        push!(element_names, pals_name)
        elem isa Union{RFCavity,CrabCavity} && !_cavity_fits(elem, reference_beam) &&
            push!(other_beam, (pals_name, elem))
    end
    isempty(other_beam) || _warn_other_beam(other_beam, reference_beam, beam === nothing)

    push!(facility, Dict(
        branch_name => Dict(
            "kind" => "BeamLine",
            "periodic" => branch_periodic,
            "line" => element_names,
        ),
    ))
    push!(facility, Dict(
        lattice_name => Dict(
            "kind" => "Lattice",
            "branches" => Any[branch_name],
        ),
    ))
    push!(facility, Dict("use" => lattice_name))
    YAML.write_file(filename, Dict("PALS" => Dict("facility" => facility)),
                    "# PALS lattice file written by TrackPad.jl\n")
    return filename
end

_elem_name(elem) = hasproperty(elem, :name) ? getproperty(elem, :name) : :UNKNOWN

function _pals_reference_definition(beam::Beam)
    total_energy = Float64(beam.energy)
    pc_ref = sqrt(max(total_energy^2 - Float64(beam.mass)^2, 0.0))
    species = if isapprox(abs(beam.mass), M_ELECTRON; rtol=0, atol=1e-6)
        beam.charge < 0 ? "electron" : "positron"
    elseif isapprox(abs(beam.mass), M_PROTON; rtol=0, atol=1e-3)
        beam.charge < 0 ? "anti-proton" : "proton"
    else
        "custom"
    end
    reference = Dict{String,Any}(
        "species_ref" => species,
        "pc_ref" => pc_ref,
        "E_tot_ref" => total_energy,
    )
    if species == "custom"
        reference["mass_ref"] = Float64(beam.mass)
        reference["charge_ref"] = Float64(beam.charge)
    end
    return reference
end

function _pals_element_definition(elem::Drift)
    return Dict{String,Any}("kind" => "Drift", "length" => Float64(elem.L))
end

_pals_element_definition(::Marker) = Dict{String,Any}("kind" => "Marker")

function _pals_element_definition(patch::Patch)
    parameters = Dict{String,Any}()
    for field in (
        :x_offset,
        :y_offset,
        :z_offset,
        :x_pitch,
        :y_pitch,
        :tilt,
        :t_offset,
    )
        value = Float64(getproperty(patch, field))
        !iszero(value) && (parameters[string(field)] = value)
    end
    return Dict{String,Any}(
        "kind" => "Patch",
        "length" => 0.0,
        "PatchP" => parameters,
    )
end

function _pals_multipole_group(normal, skew, order)
    group = Dict{String,Any}("Kn$order" => Float64(normal))
    !iszero(skew) && (group["Ks$order"] = Float64(skew))
    return group
end

function _pals_element_definition(elem::Quadrupole)
    return Dict{String,Any}(
        "kind" => "Quadrupole",
        "length" => Float64(elem.L),
        "MagneticMultipoleP" =>
            _pals_multipole_group(elem.k1, elem.polynom_a[2], 1),
    )
end

function _pals_element_definition(elem::Sextupole)
    return Dict{String,Any}(
        "kind" => "Sextupole",
        "length" => Float64(elem.L),
        "MagneticMultipoleP" =>
            _pals_multipole_group(elem.k2, 2 * elem.polynom_a[3], 2),
    )
end

function _pals_element_definition(elem::Octupole)
    return Dict{String,Any}(
        "kind" => "Octupole",
        "length" => Float64(elem.L),
        "MagneticMultipoleP" =>
            _pals_multipole_group(elem.k3, 6 * elem.polynom_a[4], 3),
    )
end

function _pals_element_definition(elem::SBend)
    bend = Dict{String,Any}("angle_ref" => Float64(elem.angle))
    !iszero(elem.e1) && (bend["e1"] = Float64(elem.e1))
    !iszero(elem.e2) && (bend["e2"] = Float64(elem.e2))
    !iszero(elem.fint1) && (bend["edge1_int"] = Float64(elem.fint1))
    # The reader takes a missing `edge2_int` as equal to `edge1_int`, so a zero has to be written.
    iszero(elem.fint1) && iszero(elem.fint2) || (bend["edge2_int"] = Float64(elem.fint2))
    !iszero(elem.gap) && (bend["hgap"] = Float64(elem.gap / 2))
    definition = Dict{String,Any}(
        "kind" => "Bend",
        "length" => Float64(elem.L),
        "BendP" => bend,
    )
    strengths = Dict{String,Any}()
    for n in 1:min(elem.max_order, 3)
        normal, skew = factorial(n) * elem.polynom_b[n+1], factorial(n) * elem.polynom_a[n+1]
        iszero(normal) && iszero(skew) || merge!(strengths, _pals_multipole_group(normal, skew, n))
    end
    isempty(strengths) || (definition["MagneticMultipoleP"] = strengths)
    return definition
end

# The file has no energy or charge of a cavity: the reader takes those of the beam.
_cavity_fits(elem, beam) = iszero(elem.volt) ||
    isapprox(elem.energy, beam.energy; rtol=1e-6) && isapprox(elem.charge, beam.charge; rtol=1e-6)

function _warn_other_beam(cavities, beam, default::Bool)
    name, elem = first(cavities)
    names = join(first.(cavities[1:min(end, 3)]), ", ") * (length(cavities) > 3 ? ", …" : "")
    energy = iszero(elem.energy) ? "energy 0, which switches it off," : "energy $(elem.energy) eV"
    @warn "write_pals: $(length(cavities)) $(length(cavities) == 1 ? "cavity" : "cavities") ($names) " *
          "will not come back as set. '$name' has $energy and charge $(elem.charge); read from the " *
          "file it has those of the beam, $(beam.energy) eV and $(beam.charge)." *
          (default ? " No `beam` was given, so the file is for a 1 GeV electron." : "")
end

function _pals_element_definition(elem::RFCavity)
    # PALS has one phase, in turns. The reader turns it into `lag`.
    elem.freq > 0 || iszero(elem.philag) || throw(ArgumentError(
        "write_pals: the phase `philag` of cavity '$(elem.name)' cannot be written without a frequency"))
    phase = elem.freq > 0 ? elem.lag * elem.freq / _C_IO + elem.philag / 2π : 0.0
    iszero(elem.fringe_entrance) && iszero(elem.fringe_exit) || @warn(
        "write_pals: the edge focusing of cavity '$(elem.name)' is not written")
    return Dict{String,Any}(
        "kind" => "RFCavity",
        "length" => Float64(elem.L),
        "RFP" => Dict{String,Any}(
            "voltage" => Float64(elem.volt),
            "frequency" => Float64(elem.freq),
            "phase" => Float64(phase),
            "harmon" => Float64(elem.h),
        ),
    )
end

function _pals_element_definition(elem::Solenoid)
    return Dict{String,Any}(
        "kind" => "Solenoid",
        "length" => Float64(elem.L),
        "SolenoidP" => Dict{String,Any}("Ksol" => Float64(elem.ks)),
    )
end

function _pals_element_definition(elem::Corrector)
    return Dict{String,Any}(
        "kind" => "Kicker",
        "length" => Float64(elem.L),
        "KickerP" => Dict{String,Any}(
            "Kn0" => Float64(elem.xkick),
            "Ks0" => Float64(elem.ykick),
        ),
    )
end

function _pals_element_definition(elem::CrabCavity)
    return Dict{String,Any}(
        "kind" => "CrabCavity",
        "length" => Float64(elem.L),
        "RFP" => Dict{String,Any}(
            "voltage" => Float64(elem.volt),
            "frequency" => Float64(elem.freq),
            "phase" => Float64(elem.phi / (2π)),
        ),
    )
end

function _pals_element_definition(elem)
    throw(ArgumentError(
        "PALS writing is not implemented for TrackPad element $(typeof(elem))",
    ))
end
