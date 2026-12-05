/*---------------------------------------------------------------------------*\
Application
    simpleFoamDump

Group
    grpIncompressibleSolvers

Description
    A direct copy of simpleFoam (OpenFOAM v2406), for the AccelFOAM
    GAMG-classifier mechanism test
    (research/mesh_using_GNN/gamg_surrogate_test).

    Adds exactly one thing: an optional "-dumpPMatrix" switch that, on the
    very first pEqn assembly (initial field, timeIndex 1), writes the
    pressure lduMatrix to $FOAM_CASE/pMatrixDump/ and exits -- instead of
    proceeding with the normal SIMPLE loop.

    Without the switch this solver is byte-for-byte upstream simpleFoam
    behaviour, so it can also be used for the real GAMG-timing runs in
    Step 3 (label generation) without needing a second binary.

    See dumpPMatrix.H for exactly what is written and why (const-only
    lduMatrix accessors, symmetric()/asymmetric() gating, etc).
\*---------------------------------------------------------------------------*/

#include "fvCFD.H"
#include "singlePhaseTransportModel.H"
#include "turbulentTransportModel.H"
#include "simpleControl.H"
#include "fvOptions.H"

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

int main(int argc, char *argv[])
{
    argList::addNote
    (
        "Steady-state solver for incompressible, turbulent flows.\n"
        "AccelFOAM variant: '-dumpPMatrix' dumps the pEqn matrix at the"
        " initial field and exits."
    );

    argList::addBoolOption
    (
        "dumpPMatrix",
        "Dump the pEqn lduMatrix at the first assembly (initial field)"
        " to pMatrixDump/ and exit, instead of running the solver."
    );

    #include "postProcess.H"

    #include "addCheckCaseOptions.H"
    #include "setRootCaseLists.H"
    #include "createTime.H"
    #include "createMesh.H"
    #include "createControl.H"
    #include "createFields.H"
    #include "initContinuityErrs.H"

    const bool dumpPMatrixAndExit = args.found("dumpPMatrix");

    turbulence->validate();

    // * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

    Info<< "\nStarting time loop\n" << endl;

    while (simple.loop())
    {
        Info<< "Time = " << runTime.timeName() << nl << endl;

        // --- Pressure-velocity SIMPLE corrector
        {
            #include "UEqn.H"
            #include "pEqn.H"
        }

        laminarTransport.correct();
        turbulence->correct();

        runTime.write();

        runTime.printExecutionTime(Info);
    }

    Info<< "End\n" << endl;

    return 0;
}


// ************************************************************************* //
