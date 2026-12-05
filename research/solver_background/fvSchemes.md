# `system/fvSchemes`

A reference for the OpenFOAM dictionary that controls **how the equations are
discretized**: how each derivative in the governing equations is turned into
algebraic coefficients on the mesh.

Details and default values in this document are taken from the OpenFOAM
**v2406** source tree.

---

## 1. Introduction

### 1.1 What this file does

An OpenFOAM case is split across three directories:

| Directory | Contents |
|---|---|
| `0/` | initial and boundary conditions for each field |
| `constant/` | the mesh, physical properties, turbulence model |
| `system/` | run control, discretization, and solution settings |

Inside `system/`, two dictionaries control the numerics, and the division
between them is the thing to get straight first:

- **`fvSchemes` decides what the matrix is.** It sets how each derivative is
  approximated, which determines the coefficients `A` and the source `b` in the
  linear system `A x = b`. Changing it changes the equations being solved, and
  therefore in general **changes the answer**.
- **`fvSolution` decides how that system is solved.** Given `A` and `b`, it picks
  the algorithm and the accuracy target. To within the convergence tolerance, the
  converged result should be the same.

This asymmetry is why the two files are not interchangeable sets of knobs.
`fvSolution` is largely a cost and robustness lever. `fvSchemes` is an
**accuracy–stability–cost** lever: a more diffusive scheme will usually converge
faster and more reliably, partly because it is solving an easier — and different
— problem.

The file is read by `fvMesh` itself, so every field has access to the schemes
through the mesh reference it holds.

### 1.2 The finite-volume idea, in brief

Understanding the entries requires one idea. The finite-volume method integrates
each equation over a cell and applies the divergence theorem, which converts
volume integrals of derivatives into **sums of fluxes over the cell's faces**:

$$ \int_V \nabla\cdot(\phi\,\mathbf{U})\,\mathrm{d}V = \sum_\text{faces} \phi_f\,(\mathbf{U}\cdot\mathbf{S})_f $$

The solution is stored at **cell centres**, but this sum needs values at **face
centres**. Almost every entry in `fvSchemes` is therefore answering one question:

> Given values at cell centres, how do we obtain the value — or the gradient — at
> a face?

Different answers give different accuracy, different stability, and different
matrix coefficients. That is the whole subject of this file.

### 1.3 The components

`fvSchemes` has a fixed set of top-level sub-dictionaries, one per class of term:

| Entry | Discretizes | Physical role | Detail |
|---|---|---|---|
| `ddtSchemes` | time derivatives, `∂/∂t` | accumulation | §5.1 |
| `gradSchemes` | gradients, `∇φ` | pressure force, and gradients other schemes need | §5.2 |
| `divSchemes` | divergence and convection, `∇·(φU)` | transport by the flow | §5.3 |
| `laplacianSchemes` | diffusion, `∇·(Γ∇φ)` | viscosity, conduction, turbulent mixing | §5.4 |
| `interpolationSchemes` | general cell-to-face interpolation | anything not covered above | §5.5 |
| `snGradSchemes` | surface-normal gradients at faces | used *inside* the Laplacian | §5.6 |
| `wallDist` | distance to the nearest wall | needed by some turbulence models | §5.7 |
| `fluxRequired`, `d2dt2Schemes` | legacy and special-purpose entries | — | §5.8 |

A complete, working example for a steady turbulent case:

```c
ddtSchemes
{
    default         steadyState;
}

gradSchemes
{
    default         Gauss linear;
}

divSchemes
{
    default         none;
    div(phi,U)      bounded Gauss linearUpwind grad(U);
    div(phi,k)      bounded Gauss limitedLinear 1;
    div(phi,epsilon) bounded Gauss limitedLinear 1;
    div((nuEff*dev2(T(grad(U))))) Gauss linear;
}

laplacianSchemes
{
    default         Gauss linear corrected;
}

interpolationSchemes
{
    default         linear;
}

snGradSchemes
{
    default         corrected;
}
```

Reading that: no time derivative, so the run is steady; gradients by the standard
Green-Gauss method; convection of velocity by a second-order upwind-biased
scheme and of turbulence by a limited scheme; diffusion with full non-orthogonal
correction.

### 1.4 How to read the rest

§2 covers the file's syntax. §3 maps the sub-dictionaries onto the terms of the
Navier-Stokes equations, explains how to read a key such as `div(phi,U)`, and
lists what each application requires. §4 explains the scheme families — the
concepts the individual entries draw on — and §5 then documents each
sub-dictionary in turn. §6 gives practical guidance on choosing and debugging.

---

## 2. File structure

### 2.1 Layout

```c
FoamFile
{
    version     2.0;
    format      ascii;
    class       dictionary;
    object      fvSchemes;
}

ddtSchemes            { ... }
gradSchemes           { ... }
divSchemes            { ... }
laplacianSchemes      { ... }
interpolationSchemes  { ... }
snGradSchemes         { ... }
wallDist              { ... }
```

Every sub-dictionary follows the same pattern — an optional `default`, then
per-term overrides:

```c
divSchemes
{
    default         none;
    div(phi,U)      Gauss limitedLinearV 1;
    div(phi,k)      Gauss limitedLinear 1;
}
```

### 2.2 Term keys are not free-form

The key is the term exactly as OpenFOAM names it internally, constructed from the
field names when the solver calls `fvm::div(phi, U)`. It cannot be invented. This
is the most common source of errors in this file, and the reason scheme keys are
usually copied from a tutorial of the same application rather than written from
scratch.

If a key is wrong or missing, the run stops with a fatal error naming the exact
lookup that failed:

```
FOAM FATAL IO ERROR
Entry 'div(phi,U)' not found in dictionary "system/fvSchemes/divSchemes"
```

That message is the reliable way to discover what a case needs: run it and read
the name it asks for.

### 2.3 `default` and the `none` convention

`default <scheme>;` applies to every term without an explicit entry.

`default none;` instead **requires** every term to be listed explicitly, turning
an omission into the fatal error above rather than a silent fallback. This is
strongly conventional for `divSchemes`, where the choice of scheme materially
affects the result and silently defaulting would be a correctness problem. The
other sub-dictionaries normally do use a real default, because one sensible
choice covers nearly every term.

### 2.4 Missing entries are a deliberate hard error

There is no universally safe discretization, so OpenFOAM refuses to guess. A
consequence worth stating: `divSchemes` cannot be written generically, because
the set of required keys depends on which equations the application actually
assembles. This is what §3 is for.

### 2.5 Macro expansion

As in any OpenFOAM dictionary, `$name` expands to a previously defined entry.
Tutorials use this to apply one choice to several related terms:

```c
divSchemes
{
    default         none;
    div(phi,U)      bounded Gauss linearUpwind grad(U);

    turbulence      bounded Gauss limitedLinear 1;
    div(phi,k)      $turbulence;
    div(phi,epsilon) $turbulence;
    div(phi,omega)  $turbulence;
}
```

`turbulence` here is not a recognised keyword — it is an arbitrary name used
purely as a variable. Note that unlike `fvSolution`, regular expressions are
**not** used for term keys.

---

## 3. Terms, equations, and the keys they generate

This section connects the sub-dictionaries to the equations being solved: which
scheme discretizes which part of Navier-Stokes, what a key like `div(phi,U)`
actually means, and which keys each application needs.

### 3.1 Where each scheme is used

Take the incompressible momentum equation, the core of Navier-Stokes:

$$ \underbrace{\frac{\partial \mathbf{U}}{\partial t}}_{\texttt{ddtSchemes}} + \underbrace{\nabla\cdot(\mathbf{U}\otimes\mathbf{U})}_{\texttt{divSchemes}} = -\underbrace{\nabla p}_{\texttt{gradSchemes}} + \underbrace{\nabla\cdot(\nu_\text{eff}\nabla\mathbf{U})}_{\texttt{laplacianSchemes}} $$

Each sub-dictionary owns one class of term:

| Sub-dictionary | Term | Physical meaning |
|---|---|---|
| `ddtSchemes` | `∂φ/∂t` | **Accumulation.** How the quantity in a cell changes over time |
| `divSchemes` | `∇·(φU)` | **Convection.** Transport of the quantity by the flow |
| `laplacianSchemes` | `∇·(Γ∇φ)` | **Diffusion.** Spreading by viscosity, conduction, or turbulent mixing |
| `gradSchemes` | `∇φ` | **Gradients.** The pressure force, and the gradients other schemes need |
| `snGradSchemes` | `(∇φ)·n` at a face | The face-normal part of a gradient. Used *inside* the Laplacian |
| `interpolationSchemes` | cell → face | Any remaining interpolation not covered above |

Two are used indirectly and are easy to overlook:

- **`snGradSchemes` is consumed by `laplacianSchemes`.** A Laplacian entry ends
  with a surface-normal gradient scheme, `Gauss linear corrected`, where
  `corrected` is an `snGradSchemes` option. The `snGradSchemes` block sets the
  default for that trailing argument and for any standalone `snGrad()` term.
- **`gradSchemes` is consumed by `divSchemes`.** A scheme written
  `Gauss linearUpwind grad(U)` needs a gradient to build its upwind correction,
  and that gradient comes from `gradSchemes`. So a limited gradient propagates
  into the convection term.

The pressure equation is worth noting separately. Its implicit part is a pure
Laplacian, `fvm::laplacian(rAU, p)`, so it is governed by `laplacianSchemes` and
`snGradSchemes` and **not** by `divSchemes` at all. Its convective contribution
is explicit, already known, and goes to the source vector. This is why pressure
almost never appears in `divSchemes`.

### 3.2 Why `divSchemes` matters more than the others

The other sub-dictionaries are close to settled in practice. `gradSchemes` is
`Gauss linear` unless the mesh is poor; `laplacianSchemes` is
`Gauss linear corrected`; `interpolationSchemes` is `linear`. They are usually
written once as a `default` and never revisited.

`divSchemes` is different for four reasons:

1. **It is the term that can go unstable.** Diffusion is unconditionally stable
   and smooths the solution. Convection is directional and, discretized with a
   central scheme on an under-resolved mesh, produces oscillations that grow.
   Essentially every divergence traceable to discretization traces to this term.
2. **It is where accuracy is actually lost.** First-order upwinding introduces
   numerical diffusion that behaves like an artificial viscosity — often larger
   than the physical viscosity, and larger still than the turbulent viscosity an
   LES subgrid model is trying to compute. A converged, stable, and badly wrong
   answer is the normal outcome of over-upwinding.
3. **It admits no single good default.** The others have a choice that is right
   nearly always. Convection genuinely depends on the case: LES needs `linear`,
   RANS needs upwind-biased, bounded scalars need a limiter, and a phase fraction
   needs a compressive scheme. This is why `default none;` is conventional here
   and nowhere else — it forces a deliberate choice per term.
4. **It has the most entries.** Every transported quantity contributes one, so
   `divSchemes` is where the application-specific content lives.

The others are largely mesh-driven: `gradSchemes` and `snGradSchemes` respond to
mesh quality, not to physics. `divSchemes` responds to the physics.

### 3.3 Reading a scheme key

A key names the term exactly as the solver constructs it. Two examples cover most
of the syntax.

#### What `phi` is

Because `phi` appears in nearly every key, it is worth defining properly.

**`phi` is the flux through each mesh face** — the volume (or mass) of fluid
crossing that face per second. It is a `surfaceScalarField`: one scalar stored
per face, not per cell, and not a vector.

For incompressible flow it is the **volumetric flux**, constructed as

$$ \phi_f = \mathbf{U}_f \cdot \mathbf{S}_f $$

where $\mathbf{U}_f$ is the velocity interpolated to the face centre and
$\mathbf{S}_f$ is the face area vector — a vector normal to the face whose
magnitude is the face area. The dot product takes only the component of velocity
that actually passes *through* the face, since flow parallel to a face carries
nothing across it. Its dimensions are m³/s, written `[0 3 -1 0 0 0 0]`.

For compressible flow it is the **mass flux**, with density included:

$$ \phi_f = (\rho\mathbf{U})_f \cdot \mathbf{S}_f $$

in kg/s. The solver constructs whichever is appropriate: `fvc::flux(U)` for
incompressible cases, `linearInterpolate(rho*U) & mesh.Sf()` for compressible
ones.

**Why it exists as a separate field.** §1.2 noted that the finite-volume method
converts volume integrals into sums of face fluxes. Every convection term is
therefore a sum over faces of *(flux) × (face value of the transported
quantity)*. That flux is the same for every equation in the case — the same fluid
motion carries momentum, enthalpy, turbulence and species alike — so it is
computed once, stored, and reused. Writing `div(phi,k)` and `div(phi,h)` with
the same `phi` reflects exactly that.

Keeping it as a face field rather than recomputing from cell velocities also
matters for **mass conservation**. The pressure equation's job is to make `phi`
divergence-free, so that the sum of fluxes over each cell's faces is zero. Once
that holds, `phi` conserves mass exactly, whereas a flux re-derived from
interpolated cell velocities would not. This is why the pressure corrector
updates `phi` directly (`phi = phiHbyA - pEqn.flux()`) and why the solver reports
"continuity errors" — they measure how well this holds.

**Why the name.** The symbol φ is the conventional placeholder for a generic
transported scalar in the finite-volume literature; the standard textbook
transport equation is written for a general φ:

$$ \frac{\partial(\rho\varphi)}{\partial t} + \nabla\cdot(\rho\mathbf{U}\varphi) = \nabla\cdot(\Gamma\nabla\varphi) + S_\varphi $$

OpenFOAM follows that convention in its own class and function names, where
`vf`, `phi` and similar refer to generic fields. The flux field inherited the
name `phi` and it stuck — so in OpenFOAM, `phi` specifically means *the face
flux*, even though φ in the literature usually means the transported quantity
itself. It is a naming quirk worth knowing, because it is the reverse of what the
textbook notation suggests.

Related flux names follow the same convention with a qualifier:

| Name | Meaning |
|---|---|
| `phi` | volumetric flux (incompressible) or mass flux (compressible) |
| `rhoPhi` | mass flux, in solvers where `phi` is volumetric — VoF in particular |
| `alphaRhoPhi` | phase-weighted mass flux, in multiphase and compressible turbulence |
| `phiHbyA` | provisional flux before the pressure correction is applied |
| `phid` | compressibility-weighted flux, `psi/rho * phiHbyA`, used in the transonic pressure equation |
| `phir`, `phirb` | relative and interface-compression fluxes in VoF |
| `phiv` | velocity flux used in the internal-energy form of the energy equation |

#### `div(phi,U)`

Generated by `fvm::div(phi, U)` in the momentum equation. Reading the parts:

- **`div`** — a divergence term, `∇·(...)`.
- **`phi`** — the face flux defined above: the volume of fluid crossing the face
  per second.
- **`U`** — the field being transported.

So `div(phi,U)` discretizes $\nabla\cdot(\mathbf{U}\otimes\mathbf{U})$, the
convection of momentum by the flow — velocity carrying itself. The nonlinearity
of Navier-Stokes lives here: `phi` is itself built from `U`, which is why the
momentum equation must be linearised and iterated.

The general pattern is `div(<flux>, <field>)` — *this flux transporting that
field*. Hence `div(phi,k)` for turbulent kinetic energy, `div(phi,h)` for
enthalpy, `div(phi,T)` for temperature.

#### `laplacian(nuEff,U)`

Generated by `fvm::laplacian(nuEff, U)`:

- **`laplacian`** — a diffusion term, $\nabla\cdot(\Gamma\nabla\phi)$.
- **`nuEff`** — the **effective kinematic viscosity**: molecular plus turbulent,
  $\nu + \nu_t$. It is the diffusion coefficient $\Gamma$.
- **`U`** — the field being diffused.

So this discretizes $\nabla\cdot(\nu_\text{eff}\nabla\mathbf{U})$, the viscous
stress. The pattern is `laplacian(<diffusivity>, <field>)`.

In practice a `laplacianSchemes` entry is rarely needed per term, because
`default Gauss linear corrected;` covers them all.

#### Why `div((nuEff*dev2(T(grad(U)))))` exists

This key looks strange and appears in every turbulent case. It comes from how the
viscous stress is assembled. For a variable viscosity the full stress divergence
is

$$ \nabla\cdot\left(\nu_\text{eff}\left(\nabla\mathbf{U} + (\nabla\mathbf{U})^T\right)\right) $$

which OpenFOAM splits into an implicit and an explicit part:

```cpp
- fvc::div((rho*nuEff)*dev2(T(fvc::grad(U))))   // explicit: the transpose part
- fvm::laplacian(rho*nuEff, U)                  // implicit: the main part
```

The first term is the transpose contribution, which cannot be represented in the
matrix and is therefore evaluated explicitly and added to the source. Because it
is a `div` of an already-computed tensor rather than a convection term, it is
always `Gauss linear` — it is not a tuning decision. It appears in `divSchemes`
only because `default none;` requires every `div` term to be listed.

The compressible form is `div(((rho*nuEff)*dev2(T(grad(U)))))`, with the density
weighting. Copying an incompressible `fvSchemes` into a compressible case fails
on exactly this key.

### 3.4 Every `div` key and the equation it comes from

| Key | Equation | Discretizes | Typical scheme |
|---|---|---|---|
| `div(phi,U)` | Momentum | Convection of momentum | `Gauss linearUpwind grad(U)`, `Gauss limitedLinearV 1`, `Gauss linear` (LES) |
| `div(rhoPhi,U)` | Momentum (VoF) | Momentum convection by mass flux | `Gauss linearUpwind grad(U)` |
| `div(phid,p)` | Pressure (transonic) | Convection of pressure — the term that makes the transonic matrix asymmetric | `Gauss upwind`, `Gauss limitedLinear 1` |
| `div(phiv,p)` | Energy (internal-energy form) | Pressure work | `Gauss linear` |
| `div((nuEff*dev2(T(grad(U)))))` | Momentum | Explicit transpose part of the viscous stress | `Gauss linear` (always) |
| `div(((rho*nuEff)*dev2(T(grad(U)))))` | Momentum (compressible) | As above, density-weighted | `Gauss linear` (always) |
| `div(phi,k)` | Turbulent kinetic energy | Convection of `k` | `Gauss limitedLinear 1` |
| `div(phi,epsilon)` | Dissipation rate | Convection of `ε` | `Gauss limitedLinear 1` |
| `div(phi,omega)` | Specific dissipation | Convection of `ω` | `Gauss limitedLinear 1` |
| `div(phi,nuTilda)` | Spalart-Allmaras | Convection of the SA variable | `Gauss limitedLinear 1` |
| `div(phi,R)` | Reynolds stress models | Convection of the stress tensor | `Gauss limitedLinear 1` |
| `div(R)` | Momentum (RSM) | Divergence of the Reynolds stress | `Gauss linear` |
| `div(phi,h)` | Energy | Convection of enthalpy | `Gauss limitedLinear 1`, `Gauss upwind` |
| `div(phi,e)` | Energy | Convection of internal energy | `Gauss limitedLinear 1` |
| `div(phi,K)` | Energy | Convection of kinetic energy, `K = ½\|U\|²` | `Gauss linear` |
| `div(phi,Ekp)` | Energy (buoyant) | Convection of kinetic plus pressure energy | `Gauss linear` |
| `div(phi,T)` | Scalar transport | Convection of temperature | `Gauss limitedLinear 1` |
| `div(phi,alpha)` | Phase fraction (VoF) | Convection of the phase fraction | `Gauss vanLeer` |
| `div(phirb,alpha)` | Phase fraction (VoF) | Artificial interface-compression flux | `Gauss linear` |
| `div(phi,Yi_h)` | Species | Convection of species mass fractions and enthalpy | `Gauss limitedLinear 1` |
| `div(phi,Phi)` | `potentialFoam` | Potential-flow flux | `Gauss linear` |

Three points the table makes concrete:

- **The flux name signals the formulation.** `phi` is volumetric, `rhoPhi` is
  mass-weighted, `phid` carries compressibility, and `phirb` is the artificial
  compression velocity used to keep a VoF interface sharp. Multiphase solvers
  therefore generate a different key, `div(rhoPhi,U)`, for the same physical
  term. Note that the key is the *lookup name*, which does not always match the
  flux the matrix is built from: compressible turbulence equations are assembled
  with a mass-weighted `alphaRhoPhi` but still look up `div(phi,k)`.
- **Not every `div` is convection.** `div((nuEff*dev2(...)))`, `div(R)` and
  `div(phirb,alpha)` are divergences of already-computed quantities. They take
  `Gauss linear` and are not tuning decisions.
- **Turbulence quantities are almost always limited.** `k`, `epsilon`, `omega`
  and `nuTilda` must remain positive; an unbounded scheme can drive them
  negative, and the run then fails in the turbulence model rather than in the
  solver.

### 3.5 What each application requires

The other sub-dictionaries are usually satisfied by a `default`. These are the
`divSchemes` keys each application needs:

| Application | Required `divSchemes` keys (typical) |
|---|---|
| `laplacianFoam` | none — pure diffusion |
| `potentialFoam` | none; it solves a Laplacian for `Phi` |
| `scalarTransportFoam` | `div(phi,T)` |
| `icoFoam` | `div(phi,U)` only — laminar, no turbulence fields |
| `simpleFoam`, `pimpleFoam`, `pisoFoam` | `div(phi,U)`, one per turbulence field, `div((nuEff*dev2(T(grad(U)))))` |
| `rhoSimpleFoam`, `rhoPimpleFoam` | `div(phi,U)`, `div(phi,h)` or `div(phi,e)`, `div(phi,K)`, turbulence terms, `div(((rho*nuEff)*dev2(T(grad(U)))))`; plus `div(phid,p)` if transonic, `div(phiv,p)` for the internal-energy form |
| `buoyantSimpleFoam`, `buoyantPimpleFoam` | as compressible, plus `div(phi,Ekp)` in some versions |
| `interFoam` | `div(rhoPhi,U)`, `div(phi,alpha)`, `div(phirb,alpha)`, `div(((rho*nuEff)*dev2(T(grad(U)))))` |
| `chtMultiRegionFoam` (fluid) | as buoyant; **one `fvSchemes` per region** |
| `chtMultiRegionFoam` (solid) | none — conduction only, so `laplacianSchemes` alone matters |
| `reactingFoam` | as compressible, plus `div(phi,Yi_h)` for the species |

"Turbulence fields" means whichever the model transports: `k` and `epsilon` for
k-epsilon, `k` and `omega` for k-omega SST, `nuTilda` for Spalart-Allmaras, and
none for a laminar case.

The reliable way to complete this list for an unfamiliar application is to run
the case with `default none;` and read the fatal error, which names the exact
missing key.

---

## 4. Scheme families

Before the individual sub-dictionaries, the concepts they share.

### 4.1 The accuracy–stability trade

Every face-interpolation choice sits on one axis:

- **Upwind-biased schemes** take the face value from the upstream cell. They are
  **bounded** — they cannot produce a value outside the range of the neighbouring
  cells — so they never generate spurious oscillations. The cost is **numerical
  diffusion**: the scheme smears gradients, behaving as if the fluid had extra
  viscosity. First-order upwind is the extreme case: unconditionally stable and
  significantly inaccurate on a coarse mesh.
- **Central schemes** interpolate linearly between the two adjacent cells. They
  are second-order accurate and do not smear, but they are **unbounded**: where
  the mesh cannot resolve a gradient they overshoot, producing oscillations that
  can grow until the run diverges.

Nearly every practical scheme is an attempt to get central accuracy where the
solution is smooth and upwind stability where it is not.

### 4.2 Limiters

A **limiter** measures the local smoothness of the solution and blends between a
high-order and a low-order scheme accordingly: central differencing where the
field varies smoothly, upwind where it is changing sharply. This is how schemes
like `limitedLinear`, `vanLeer` and `Minmod` achieve second-order accuracy in
smooth regions while remaining bounded near discontinuities.

Most take a coefficient between 0 and 1:

```c
div(phi,k)      Gauss limitedLinear 1;
```

where **1 is the strongest limiting** (most stable, most diffusive) and 0
approaches the unlimited scheme. `1` is the usual choice.

Two suffix conventions appear throughout:

- **`V` variants** (`limitedLinearV`, `vanLeerV`) are for vector fields. The
  limiter is computed once from the direction of steepest change of the whole
  vector, rather than independently per component, which is more consistent and
  usually preferred for velocity.
- **`01` variants** (`limitedLinear01`, `vanLeer01`) additionally clip the result
  to the range [0, 1], for quantities like phase fractions that are physically
  bounded.

### 4.3 The `Gauss` keyword

Every `divSchemes` and `laplacianSchemes` entry begins with `Gauss`. It selects
Gaussian integration: the standard finite-volume approach of summing face fluxes
described in §1.2. It is effectively the only option for these terms, so it is
best read as required syntax rather than as a choice. What follows it — the
interpolation scheme — is the actual decision.

### 4.4 Mesh non-orthogonality

A face is **orthogonal** when the line joining the two cell centres is parallel
to the face normal. On a distorted or unstructured mesh it usually is not, and
the angle between them is the **non-orthogonality**, reported by `checkMesh`.

This matters because the diffusion term needs the gradient normal to the face. On
a non-orthogonal mesh that gradient cannot be obtained from the two adjacent cell
values alone. It is therefore split into two parts:

- an **implicit orthogonal part**, computed from the two cell values and entering
  the matrix coefficients;
- an **explicit non-orthogonal correction**, computed from the full gradient of
  the previous iteration and added to the source vector.

Because the correction uses old values, it lags. Two entries respond to this, in
two different files:

- `snGradSchemes` (§5.6) decides **how much** correction to apply;
- `nNonOrthogonalCorrectors` in `fvSolution` decides **how many times** to
  re-evaluate it within each solve.

Both are driven by the same `checkMesh` non-orthogonality figure, and they are
effectively two halves of one decision.

---

## 5. The sub-dictionaries

### 5.1 `ddtSchemes` — time derivatives

Controls discretization of `∂/∂t`, and therefore whether the run is steady or
transient at all.

| Scheme | Order | Notes |
|---|---|---|
| `steadyState` | — | Drops the time term entirely. **This is what makes a run steady** |
| `Euler` | 1st | Implicit, bounded, robust. Diffusive in time |
| `backward` | 2nd | Implicit, more accurate, less stable. Can oscillate |
| `CrankNicolson ψ` | 2nd | Takes an off-centering coefficient 0–1. `CrankNicolson 0.9` blends toward Euler for stability; pure `1` is rarely usable |
| `localEuler` | 1st | **Local time stepping**: a different pseudo-time step per cell, for marching to steady state |
| `CoEuler` | 1st | Courant-number-limited Euler |
| `SLTS` | 1st | Stabilised local time stepping |

The practical choice is narrow. Steady runs use `steadyState`. Transient runs use
`Euler` when robustness matters and `backward` or `CrankNicolson 0.9` when
temporal accuracy does, such as in LES.

This entry is also the largest single cost lever in the file, because it changes
the *number of time steps* by orders of magnitude, not merely the cost of each.

### 5.2 `gradSchemes` — gradients

```c
gradSchemes
{
    default         Gauss linear;
    grad(U)         cellLimited Gauss linear 1;
}
```

| Scheme | Notes |
|---|---|
| `Gauss <interpolation>` | Green-Gauss, summing face values. `Gauss linear` is the standard |
| `leastSquares` | Fits a gradient to all neighbouring cells. More accurate on irregular and tetrahedral meshes; slightly more expensive |
| `fourthGrad` | Fourth-order; rarely used |
| `cellLimited <scheme> <k>` | Wrapper limiting the gradient so extrapolated face values stay within the range of neighbouring cell values |
| `faceLimited`, `cellMDLimited`, `faceMDLimited` | Variants limiting per face or per direction |

Gradient limiting is a **stability measure that costs accuracy**, and on
poor-quality meshes it is frequently what keeps a run alive. `k = 1` is full
limiting, `k = 0` is none. Because gradients feed the convection and diffusion
terms, a limited gradient propagates into everything else.

### 5.3 `divSchemes` — convection

The most consequential sub-dictionary, and the one most worth deliberate choice.

Entries take the form `Gauss <interpolationScheme>`, because the real decision is
how a face value is interpolated. The families, in rough order of increasing
accuracy and decreasing stability:

| Scheme | Order | Character |
|---|---|---|
| `upwind` | 1st | Takes the upstream cell value. Unconditionally bounded, very stable, **strongly diffusive** |
| `linearUpwind grad(U)` | 2nd | Upwind-biased with a gradient correction. Requires a gradient argument. The usual default for RANS |
| `limitedLinear <k>` | 1st–2nd | Limited central differencing. `1` is most stable |
| `vanLeer`, `Minmod`, `SuperBee`, `MUSCL`, `QUICK`, `OSPRE`, `UMIST`, `vanAlbada`, `Gamma <k>` | 1st–2nd | Classical limiters, differing in how aggressively they compress gradients. `Minmod` is the most diffusive, `SuperBee` the most compressive |
| `linear` | 2nd | Pure central differencing. Most accurate, **unbounded**. The standard choice for LES and DNS; usually unstable for RANS convection |
| `LUST` | 2nd | A fixed 75/25 blend of `linear` and `linearUpwind`. A pragmatic LES compromise |
| `cellCoBlended`, `CoBlended`, `localBlended`, `fixedBlended` | — | Blend two schemes by Courant number or a fixed factor |

#### Choosing

- **Steady RANS**: `bounded Gauss linearUpwind grad(U)` for velocity,
  `bounded Gauss limitedLinear 1` for turbulence. Turbulence quantities must stay
  positive, so they get the more strongly limited scheme.
- **Transient RANS**: as above without `bounded`, or `limitedLinearV 1` for
  velocity.
- **LES/DNS**: `Gauss linear` for velocity. Upwinding adds numerical diffusion
  that competes directly with the subgrid model, which defeats the purpose of the
  simulation.
- **When a run diverges**: dropping to `Gauss upwind` will almost always stabilise
  it. Treat this as a diagnostic step, not a solution — if the answer is only
  obtainable with first-order upwinding, it is probably mesh-limited.

#### The `bounded` prefix

```c
div(phi,U)      bounded Gauss linearUpwind grad(U);
```

`bounded` subtracts a `div(phi)*vf` term. In a converged steady solution the flux
field is divergence-free and this term is exactly zero, so it changes nothing. On
the way there it is not, and subtracting it prevents the temporary imbalance from
driving bounded scalars out of range. It is therefore used in **steady-state runs
only**, where partially converged fluxes are expected throughout.

### 5.4 `laplacianSchemes` — diffusion

```c
laplacianSchemes
{
    default         Gauss linear corrected;
}
```

The form is `Gauss <interpolation> <snGradScheme>`:

- `<interpolation>` — how the diffusivity is interpolated to the face. Nearly
  always `linear`; `harmonic` is occasionally used where diffusivity jumps
  sharply, such as across a material interface.
- `<snGradScheme>` — the surface-normal gradient treatment, which handles mesh
  non-orthogonality. The options are those of §5.6.

`Gauss linear corrected` is correct for almost all cases. On a poor-quality mesh
`Gauss linear limited 0.5` is the common fallback.

### 5.5 `interpolationSchemes` — general cell-to-face interpolation

```c
interpolationSchemes
{
    default         linear;
}
```

Covers interpolations not already specified by a convection or diffusion entry.
Alternatives exist — `cubic`, `midPoint`, `harmonic`, `pointLinear`, the various
`*Fit` families — but this sub-dictionary is rarely tuned, because the
interpolation choices that matter are made in `divSchemes`.

### 5.6 `snGradSchemes` — surface-normal gradients

Where mesh quality meets numerics. As set out in §4.4, the non-orthogonal part of
the face gradient is an explicit correction, and this entry decides how much of
it to apply.

| Scheme | Behaviour |
|---|---|
| `corrected` | Full non-orthogonal correction. Most accurate; the correction is explicit, so it can destabilise on bad meshes |
| `uncorrected` | No correction. Stable, and inaccurate in proportion to the non-orthogonality |
| `limited <ψ>` | Blends the two. `limited 1` equals `corrected`, `limited 0` equals `uncorrected` |
| `limited corrected <ψ>` | The modern spelling of the same thing |
| `orthogonal` | Assumes a perfectly orthogonal mesh |
| `faceCorrected`, `skewCorrected`, `relaxed` | Variants for particular mesh pathologies |

The coefficient has a precise meaning at its most common value: **`limited 0.5`
limits the correction so the non-orthogonal component cannot exceed the
orthogonal component**. That is the reason 0.5 appears so often rather than being
an arbitrary midpoint.

Choosing from `checkMesh`'s reported maximum non-orthogonality:

| Max non-orthogonality | Recommended |
|---|---|
| below 60° | `corrected` |
| 60° to 70° | `limited corrected 0.5` |
| 70° to 80° | `limited corrected 0.33` |
| above 80° | Improve the mesh; `checkMesh` itself reports failure above 70° |

### 5.7 `wallDist` — distance to the nearest wall

```c
wallDist
{
    method          meshWave;
}
```

Required by turbulence models that use wall distance, such as k-omega SST and
Spalart-Allmaras. `meshWave` is the standard choice. Alternatives `Poisson` and
`advectionDiffusion` trade accuracy for speed and matter mainly when the distance
must be recomputed every step on a moving mesh.

### 5.8 `fluxRequired` and `d2dt2Schemes`

- **`fluxRequired`** — legacy. Names fields for which a flux is stored after the
  solution, typically pressure. Modern solvers set this internally and the entry
  is usually absent.
- **`d2dt2Schemes`** — second time derivative, `∂²/∂t²`. Used only by
  solid-mechanics solvers. `Euler` is the only common choice.

---

## 6. Practical guidance

### 6.1 A starting point

For a steady turbulent case, the configuration in §1.3 is a sound default. For
transient work, replace `steadyState` with `Euler` and remove the `bounded`
prefixes.

### 6.2 Diagnosing instability

If a run diverges and the mesh and boundary conditions are sound, `fvSchemes` is
usually the next place to look. In order of increasing severity:

1. Change `snGradSchemes` from `corrected` to `limited corrected 0.5`.
2. Add gradient limiting: `grad(U) cellLimited Gauss linear 1`.
3. Make convection more diffusive: `limitedLinear 1` in place of an unlimited
   scheme, or `linearUpwind` in place of `linear`.
4. As a diagnostic only, set `div(phi,U) Gauss upwind`. If this is the only thing
   that works, the mesh or the setup is the real problem.

Each step trades accuracy for stability, so stop at the first that works.

### 6.3 Checking the cost of stability

Because `fvSchemes` changes the equations rather than just the solution path, a
faster run is not automatically a better one. First-order upwinding converges
readily and produces a demonstrably more diffusive answer. When schemes have been
relaxed to obtain convergence, it is worth confirming that a physically
meaningful quantity — a drag coefficient, a heat transfer rate, a pressure drop —
is insensitive to the change before accepting the result.
