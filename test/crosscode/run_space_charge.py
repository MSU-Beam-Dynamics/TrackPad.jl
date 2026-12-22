"""Xsuite reference for the kick of `FrozenSpaceCharge25D`, pinned in
`test/verify_space_charge.jl` ("Xsuite SpaceChargeBiGaussian").

    python run_space_charge.py        # pip install xsuite

A frozen bi-Gaussian lens with a Gaussian longitudinal profile: 400 MeV protons,
N = 2e11, ds = 2 m. Xsuite's zeta is beta0 * z in TrackPad's z = s/beta0 - c t.
"""
import numpy as np
import xfields as xf
import xtrack as xt

mass, kinetic = 938.27208816e6, 400e6
energy = kinetic + mass
beta0 = xt.Particles(mass0=mass, q0=1, energy0=energy).beta0[0]

profile = xf.LongitudinalProfileQGaussian(
    number_of_particles=2e11, sigma_z=0.2 * beta0, z0=0.0, q_parameter=1.0)
lens = xf.SpaceChargeBiGaussian(
    length=2.0, apply_z_kick=False, longitudinal_profile=profile,
    mean_x=1e-4, mean_y=-2e-4, sigma_x=1.5e-3, sigma_y=0.6e-3, min_sigma_diff=1e-10)

x = np.array([1e-3, -2.3e-3, 5e-3, 1.1e-4])
y = np.array([4e-4, 7e-4, -2e-3, -1.9e-4])
z = np.array([0.0, 0.1, -0.2, 0.05])
p = xt.Particles(mass0=mass, q0=1, energy0=energy, x=x, y=y, zeta=beta0 * z)
lens.track(p)
for row in zip(x, y, z, p.px, p.py):
    print("x=%g y=%g z=%g  px=%.17g  py=%.17g" % row)
