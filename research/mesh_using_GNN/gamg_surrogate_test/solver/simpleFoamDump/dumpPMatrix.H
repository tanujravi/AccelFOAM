/*---------------------------------------------------------------------------*\
    dumpPMatrix.H

    Part of the AccelFOAM GAMG-classifier mechanism test
    (research/mesh_using_GNN/gamg_surrogate_test). See the plan and
    gamg_parameter_space.md for full rationale.

    Writes the pressure (pEqn) lduMatrix -- as assembled at the FIRST call,
    on the case's initial field -- to plain-text files under
    $FOAM_CASE/pMatrixDump/, then stops the run (throws a controlled abort
    caught in simpleFoamDump.C).

    Key design decisions encoded here:

      - Snapshot pinned to the INITIAL FIELD (t=0, first assembly). No
        warmup steps, no time-varying metrics -- see CLAUDE.md Sec 4.6 and
        the plan's "Matrix pinned to the initial field" decision. This is
        the ONLY dump: the program exits immediately afterwards.

      - fvMatrix publicly inherits lduMatrix (fvMatrix.H), so pEqn.diag(),
        pEqn.upper(), pEqn.lduAddr() etc. are called directly on pEqn -- no
        cast needed.

      - Uses ONLY const accessors: diag(), upper(), lduAddr().lowerAddr()/
        upperAddr(). The non-const lduMatrix::lower() ALLOCATES A COPY of
        upper() when the matrix is symmetric and no lower is stored --
        calling it would silently double memory and fabricate a triangle
        that was never assembled. Gate on symmetric()/asymmetric() instead;
        the non-const lower() is never called anywhere in this file.

      - Refuses (FatalError) rather than silently mishandling a matrix that
        is neither symmetric() nor asymmetric() nor diagonal(), which
        should not occur for a standard simpleFoam pEqn but is checked
        rather than assumed.

    Included once, immediately after the pEqn is constructed and BEFORE
    pEqn.solve() -- see the call site in pEqn.H.
\*---------------------------------------------------------------------------*/

{
    Info<< "dumpPMatrix: dumping pEqn at first assembly (initial field)"
        << endl;

    const fvMesh& dumpMesh = mesh;   // "mesh" is already in scope in pEqn.H
    const lduAddressing& addr = pEqn.lduAddr();

    const label nRows = addr.size();
    const label nFaces = addr.lowerAddr().size();   // one entry per internal face

    fileName dumpDir(dumpMesh.time().path()/"pMatrixDump");
    mkDir(dumpDir);

    // --- diag() : always allocated, const-safe -----------------------
    //
    //     IMPORTANT (found during Step-0 validation on real pitzDaily
    //     output, see step0_report.md): pEqn.diag() alone is the RAW
    //     INTERIOR Laplacian diagonal only. OpenFOAM keeps boundary
    //     contributions in separate internalCoeffs()/boundaryCoeffs()
    //     arrays (set up by gaussLaplacianScheme.C) and only folds them
    //     into the diagonal actually used for solving inside .solve(),
    //     via the (public, const) addBoundaryDiag() method. Dumping
    //     pEqn.diag() directly -- as an earlier version of this file did --
    //     produces a matrix with ZERO boundary-condition information: row
    //     sums were ~0 on all 12225 pitzDaily rows and alpha was exactly
    //     1.0000 (std 0) everywhere, i.e. a pure unweighted geometric
    //     Laplacian, not "geometric Laplacian + pressure BC structure" as
    //     input_map.md originally (incorrectly) claimed.
    //
    //     Fix: use the PUBLIC fvMatrix::D() accessor, which does exactly
    //     this -- copies diag(), adds the boundary contribution via the
    //     (protected) addCmptAvBoundaryDiag(), and returns the result. It
    //     is OpenFOAM's own sanctioned "give me the real diagonal" call;
    //     an earlier version of this fix tried calling addBoundaryDiag()
    //     directly, which does not compile (it is protected). D() is
    //     const and returns a fresh tmp<scalarField> -- pEqn itself is
    //     never mutated by this.
    {
        const scalarField d(pEqn.D()());

        OFstream os(dumpDir/"diag.txt");
        os << "# nRows " << nRows << nl;
        forAll(d, i)
        {
            os << d[i] << nl;
        }
    }

    // --- connectivity : lowerAddr()/upperAddr() give, per internal face,
    //     the owner cell and neighbour cell index. This IS the edge list
    //     (identical in content to constant/polyMesh/owner,neighbour). ---
    {
        OFstream os(dumpDir/"addressing.txt");
        os << "# nFaces " << nFaces
           << "  columns: lowerAddr(owner) upperAddr(neighbour)" << nl;
        const labelUList& lowerAddr = addr.lowerAddr();
        const labelUList& upperAddr = addr.upperAddr();
        forAll(lowerAddr, fi)
        {
            os << lowerAddr[fi] << ' ' << upperAddr[fi] << nl;
        }
    }

    // --- off-diagonal coefficients : symmetric() vs asymmetric() -------
    //     CONST accessors only. Never call the non-const lower(), which
    //     allocates a copy of upper() for a symmetric matrix.
    if (pEqn.symmetric())
    {
        Info<< "  pEqn is symmetric (upper() only, as expected for the"
            << " incompressible pressure equation)" << endl;

        OFstream os(dumpDir/"upper.txt");
        os << "# nFaces " << nFaces
           << "  (symmetric: same value applies to both directions)" << nl;
        const scalarField& u = pEqn.upper();
        forAll(u, fi)
        {
            os << u[fi] << nl;
        }
    }
    else if (pEqn.asymmetric())
    {
        Info<< "  pEqn is ASYMMETRIC -- writing upper.txt and lower.txt"
            << " separately (both genuinely stored, no allocation)" << endl;

        OFstream osU(dumpDir/"upper.txt");
        osU << "# nFaces " << nFaces << nl;
        const scalarField& u = pEqn.upper();
        forAll(u, fi) { osU << u[fi] << nl; }

        OFstream osL(dumpDir/"lower.txt");
        osL << "# nFaces " << nFaces << nl;
        // asymmetric() guarantees lowerPtr_ is already allocated, so this
        // const lower() call is a plain read, not an allocation.
        const scalarField& l = pEqn.lower();
        forAll(l, fi) { osL << l[fi] << nl; }
    }
    else if (pEqn.diagonal())
    {
        FatalErrorInFunction
            << "pEqn has diagonal only (no off-diagonal coefficients)."
            << " This should not happen for a real pressure equation on a"
            << " connected mesh -- refusing rather than silently emitting"
            << " a degenerate graph."
            << exit(FatalError);
    }
    else
    {
        FatalErrorInFunction
            << "pEqn matches none of symmetric()/asymmetric()/diagonal()."
            << " Unexpected matrix state -- refusing rather than guessing."
            << exit(FatalError);
    }

    // --- summary stats, for the Step-0 report / sanity checks ----------
    //     Uses the SAME pEqn.D() field as diag.txt above, not the raw
    //     pEqn.diag() -- otherwise these summary numbers would silently
    //     disagree with what was actually written to diag.txt.
    {
        const scalarField d(pEqn.D()());

        scalar minAbsDiag = GREAT;
        scalar maxAbsDiag = -GREAT;
        for (const scalar& di : d)
        {
            minAbsDiag = min(minAbsDiag, mag(di));
            maxAbsDiag = max(maxAbsDiag, mag(di));
        }

        OFstream os(dumpDir/"summary.txt");
        os << "nRows " << nRows << nl
           << "nFaces " << nFaces << nl
           << "nnz_estimate " << (nRows + 2*nFaces) << nl
           << "symmetric " << pEqn.symmetric() << nl
           << "asymmetric " << pEqn.asymmetric() << nl
           << "avgNonZeroPerRow " << (scalar(2*nFaces)/scalar(nRows)) << nl
           << "minAbsDiag " << minAbsDiag << nl
           << "maxAbsDiag " << maxAbsDiag << nl
           << "timeName " << dumpMesh.time().timeName() << nl
           << "timeIndex " << dumpMesh.time().timeIndex() << nl;

        Info<< "  nRows=" << nRows << " nFaces=" << nFaces
            << " symmetric=" << pEqn.symmetric()
            << " minAbsDiag=" << minAbsDiag
            << " maxAbsDiag=" << maxAbsDiag << endl;
    }

    Info<< "dumpPMatrix: wrote " << dumpDir << ", stopping." << endl;
}
