using Test
using TrackPad
using Enzyme

# The examples of the docstrings that take a derivative: each is run as printed, in a module of
# its own, and compared with a fourth-order finite difference. All of them end with
# `gradient(mode, f, p)[1]`, from which the test reads the function and the point.
#
# These examples compile for up to a minute each, and other tests take the same derivatives. They
# run with the environment variable TRACKPAD_TEST_ALL_EXAMPLES=true, like after an update of Enzyme.
const SLOW_EXAMPLES = ("batch_linepass!", "find_closed_orbit_6d", "getchrom",
                       "invariant_spin_field", "matched_covariance", "param_sweep_linepass!",
                       "periodic_twiss", "radiative_polarization", "transition_gamma",
                       "transport_twiss", "twiss", "twissline", "twissring")

function enzyme_examples()
    examples = Pair{String,String}[]
    for (binding, entry) in Base.Docs.meta(TrackPad), doc in values(entry.docs)
        for block in eachmatch(r"```julia\n(using Enzyme.*?)```"s, join(doc.text))
            occursin("gradient(", block[1]) && push!(examples, string(binding.var) => block[1])
        end
    end
    return sort!(examples)
end

# `radiative_polarization` contains a finite difference, whose noise calls for a larger step.
example_step(name) = name == "radiative_polarization" ? 1e-2 : 1e-4

function example_difference(f, p, step)
    return map(eachindex(p)) do i
        h = step * (iszero(p[i]) ? 0.1 : abs(p[i]))
        value(s) = (q = copy(p); q[i] += s * h; Base.invokelatest(f, q))
        (8 * (value(1) - value(-1)) - (value(2) - value(-2))) / 12h
    end
end

function check_example(name, code)
    sandbox = Module(:Example)
    Core.eval(sandbox, :(using TrackPad))
    derivative = include_string(sandbox, code, name)
    call = Meta.parseall(code).args[end].args[1]       # gradient(mode, f, p)
    f, p = Core.eval(sandbox, call.args[3]), Core.eval(sandbox, call.args[4])
    return vec(collect(derivative)), vec(collect(example_difference(f, p, example_step(name))))
end

@testset "Enzyme examples of the docstrings" begin
    examples = enzyme_examples()
    @test length(examples) >= 59
    @test issubset(SLOW_EXAMPLES, first.(examples))
    all_of_them = get(ENV, "TRACKPAD_TEST_ALL_EXAMPLES", "false") == "true"
    @testset "$name" for (name, code) in examples
        (name in SLOW_EXAMPLES && !all_of_them) && continue
        derivative, difference = check_example(name, code)
        @test derivative ≈ difference rtol=1e-5
    end
end
