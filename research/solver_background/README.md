# Solver background notes

Reference documents on the OpenFOAM case dictionaries — what each file controls,
what every entry means, and how to choose values.

| Document | Covers |
|---|---|
| [`fvSchemes.md`](fvSchemes.md) | Discretization: how each derivative becomes matrix coefficients |
| [`fvSolution.md`](fvSolution.md) | Linear solvers, iteration structure, relaxation |
| [`pressure_velocity_coupling.md`](pressure_velocity_coupling.md) | How SIMPLE, PISO and PIMPLE work, derived from the equations; why the Courant number sets `nCorrectors` and `maxCo` |
| [`pressure_matrix_formation.md`](pressure_matrix_formation.md) | How the pressure $A\mathbf{x}=\mathbf{b}$ is assembled: from the governing equations to a worked symbolic matrix, what each coefficient contains, how the first time step builds it from the `0/` directory, how much it changes between correctors and time steps, its measured condition number, and which properties of $A$ drive the GAMG iteration count |
| [`logs.md`](logs.md) | Reading solver output: residuals, continuity errors, Courant number, and the per-application differences |

`template/` holds a worked case directory used as a concrete example while
writing these.

Still to be written: `controlDict`, `decomposeParDict`, `blockMeshDict`,
`snappyHexMeshDict`, and the `constant/` dictionaries (`turbulenceProperties`,
`transportProperties`, `thermophysicalProperties`).

---

## Why these exist

OpenFOAM's official documentation describes *what* an entry is called and what
type it takes. It is much thinner on *why* you would choose one value over
another, which is the part that actually matters when setting up a case. The
remaining knowledge is spread across the source code, tutorial cases, forum
threads and folklore, and is re-derived by every person who needs it.

These notes consolidate that into one place per dictionary, with three aims:

1. **Answer "why", not just "what".** The available options are easy to find. The
   reasoning behind a choice — why pressure gets multigrid, why turbulence fields
   get a limiter, why intermediate solves are deliberately loose — is not.
2. **Be verifiable.** Every default value and behavioural claim is checked against
   the OpenFOAM source rather than recalled or copied from another document.
3. **Be self-contained.** A reader should be able to configure a case from the
   document without also having the source tree open.

They are written as general-purpose CFD reference. Nothing in them is specific to
any particular project or study, so they remain useful independently of whatever
work prompted them.

---

## Rules

These are the conventions the existing documents follow. New documents in this
folder should follow them too, and edits to existing ones should preserve them.

### 1. Verify against the source, not from memory

**Every default value, class name, and behavioural claim must be checked in the
OpenFOAM source tree before being written down.** Model recall and web sources
are both unreliable for this: defaults change between versions, and plausible
wrong values are easy to produce and hard to spot.

Concretely, before stating a default, find the line that sets it:

```bash
OF=/usr/lib/openfoam/openfoam2406/src
grep -rn "getOrDefault\|readIfPresent" $OF/path/to/Class.C
```

Behaviour claims — what happens when a limit is reached, when a switch changes
the equation, what a wrapper does — should come from reading the implementation
or the class header's `Description` block, not from what the name suggests.

Several errors were caught this way while writing the current documents, so the
rule earns its cost:

- `nCellsInCoarsestLevel` is a **per-process** count, compared against
  `nProcs * nCellsInCoarsestLevel`. Reading the name alone gives the wrong model.
- Reaching `maxIter` produces **no warning** and is not an error — the run
  continues with an unconverged field. Widely assumed otherwise.
- `pMinFactor`/`pMaxFactor` are **fatal** if no boundary patch fixes a pressure
  value, and are ignored entirely by incompressible solvers.
- Compressible turbulence equations are assembled with a mass-weighted
  `alphaRhoPhi` but still look up the scheme as `div(phi,k)`. A key written
  `div(alphaRhoPhi,k)` appears in zero tutorials.

### 2. Cross-check against tutorials

Source reading establishes what the code does. **Tutorial cases establish what is
actually used**, which is a different and equally useful question. Where a
document claims a key or a value is typical, confirm it:

```bash
T=/usr/lib/openfoam/openfoam2406/tutorials
grep -rl --include=fvSchemes -F "div(phi,K)" $T | wc -l
```

A claimed entry that appears in no tutorial is a signal to re-check — that is
exactly how the `div(alphaRhoPhi,k)` error above was found.

### 3. Prefer real output over invented examples

Log excerpts, error messages and file contents should be taken from a real run
where one is available, and should be reproduced verbatim. Invented output tends
to be too clean and to omit precisely the confusing parts a reader needs
explaining.

### 4. Structure

Each document follows the same shape, which makes them navigable in the same way:

| Section | Contents |
|---|---|
| **1. Introduction** | What the file does; where it sits relative to the other dictionaries; a table of its components; one complete worked example, read back in prose; a short roadmap |
| **2. File structure** | Syntax: layout, key naming, defaults, macro expansion, any matching rules |
| **3. Context** | Whatever the reader needs before the entries make sense — the loop structure, the applications, the equations and the terms they generate |
| **…** | One section per component, in the order they appear in the file |
| **Final** | Practical guidance: a starting point, and how to diagnose common failures |

Shared concepts are defined **once**, in their own section, and referred to
afterwards rather than repeated per entry.

### 5. Writing style

- **Say what a thing is before listing its options.** A table of smoother names
  is useless to a reader who does not know what a smoother is. Define it, explain
  when it applies, then tabulate.
- **Tables for enumerations, prose for reasoning.** Options, defaults and
  per-application requirements belong in tables. Trade-offs and mechanisms do
  not compress into table cells.
- **State the mechanism, not just the recommendation.** "Use `limited 0.5` on
  poor meshes" is a rule to memorise. "`limited 0.5` limits the correction so the
  non-orthogonal component cannot exceed the orthogonal component" is a reason
  that generalises.
- **Mark conventions as conventions.** Typical values, rules of thumb and
  recommended starting points are not facts from the source. Label them so a
  reader knows which claims are checkable and which are judgement.
- **Include the failure modes.** Silent failures deserve particular attention,
  because they are what people lose time to. An entry that stops a run with a
  clear message needs less explanation than one that quietly degrades the answer.

### 6. Minimise cross-references

**Repeat a short explanation rather than sending the reader elsewhere.** A
sentence or two restated in place costs less than breaking the reader's flow.

Reserve `§n.n` references for material genuinely too large to restate — a full
table, a derivation, an entire section. When a reference is used, name what is
being referenced so the sentence still reads without following it: "the loop
structure of §4.2", not "see §4.2".

Any renumbering must be followed by an audit that every reference still resolves:

```bash
python3 - <<'PY'
import re
s = open('fvSolution.md').read()
heads = set(re.findall(r'^#{2,4}\s+(\d+(?:\.\d+)?)\.?\s', s, re.M))
bad = [m.group(1) for l in s.split('\n')
       for m in re.finditer(r'§(\d+(?:\.\d+)?)', l) if m.group(1) not in heads]
print("unresolved:", bad or "none")
PY
```

### 7. General purpose, no project coupling

These are CFD reference documents. They should contain no reference to any
particular project, research question, model or pipeline, and no "relevance to X"
sections. If a project needs project-specific commentary, it belongs in that
project's own notes, linking here.

A document should also not carry its own status: no "open questions", "to do", or
"status" sections. Gaps belong in this file's list of documents still to be
written.

### 8. No sources section

Citations are not listed at the end. The rule in §1 means everything was checked
against the source anyway, and a citation list adds maintenance burden without
helping a reader who wants to *use* the document. Where a specific file is
genuinely illuminating — a class header whose `Description` is worth reading — it
can be named inline.

### 9. Version

State the OpenFOAM version the document was verified against, in the header. The
current documents use **v2406**. Defaults do change between versions, so this is
load-bearing rather than decorative.

Available locally for checking:

```
/usr/lib/openfoam/openfoam2406    # current reference
/usr/lib/openfoam/openfoam2212
```

---

## Adding a document

1. Read the corresponding source directory and class headers first; write nothing
   before knowing what the code actually does.
2. Collect the defaults with `grep` on `getOrDefault` / `readIfPresent`.
3. Survey the tutorials to see what is used in practice, and which entries vary
   between applications.
4. Draft following the structure in §4, with the worked example written early —
   it tends to expose whatever is still unclear.
5. Audit before finishing: every reference resolves, every default matches the
   source, every claimed key appears somewhere in the tutorials.
