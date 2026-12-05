"""
test_gamg_config_field.py

Tests for FullGamgConfig.write_to / read_back with a non-`p` pressure field
(`p_rgh`, family_study's buoyantPimpleFoam cases), and that the default
field still writes what it always did.

Run: python3 test_gamg_config_field.py
"""
from __future__ import annotations

import re
import shutil
import sys
import tempfile
from pathlib import Path

from gamg_config_full import FullGamgConfig, read_back

HERE = Path(__file__).resolve().parent
P_RGH_CASE = HERE.parents[1] / "family_study" / "data" / "nominal_r05"
P_CASE = HERE.parents[1] / "refinement_study" / "data" / "pitzDaily_struct_L1"


def check(name: str, cond: bool) -> bool:
    print(f"  {'PASS' if cond else 'FAIL'}  {name}")
    return cond


def block(text: str, name: str) -> str | None:
    m = re.search(rf"\n    {re.escape(name)}\s*\n    \{{.*?\n    \}}", text, re.S)
    return m.group(0) if m else None


def strip_block(text: str, name: str) -> str:
    b = block(text, name)
    return text.replace(b, "") if b else text


def with_copy(case: Path, fn):
    tmp = Path(tempfile.mkdtemp())
    try:
        (tmp / "system").mkdir()
        shutil.copy(case / "system" / "fvSolution", tmp / "system" / "fvSolution")
        return fn(tmp)
    finally:
        shutil.rmtree(tmp)


def main() -> int:
    ok = True
    cfg = FullGamgConfig(smoother="DIC", nCellsInCoarsestLevel=100, nPostSweeps=3)

    print("p_rgh field (family_study nominal_r05):")
    before = (P_RGH_CASE / "system" / "fvSolution").read_text()

    def run_p_rgh(tmp: Path):
        cfg.write_to(tmp, field="p_rgh")
        return (tmp / "system" / "fvSolution").read_text(), read_back(tmp, field="p_rgh")

    after, rb = with_copy(P_RGH_CASE, run_p_rgh)
    ok &= check("read_back smoother == DIC", rb.get("smoother") == "DIC")
    ok &= check("read_back nCellsInCoarsestLevel == 100", rb.get("nCellsInCoarsestLevel") == "100")
    ok &= check("case tolerance/relTol kept (1e-06 / 0.01)",
                rb.get("tolerance") == "1e-06" and rb.get("relTol") == "0.01")
    ok &= check("p_rghFinal block unchanged",
                block(before, "p_rghFinal") == block(after, "p_rghFinal"))
    ok &= check("no extra p_rghFinal added", after.count("p_rghFinal") == before.count("p_rghFinal"))
    ok &= check("everything outside the p_rgh block byte-identical",
                strip_block(before, "p_rgh") == strip_block(after, "p_rgh"))

    print("\nfield p must not touch p_rgh:")

    def run_p_on_p_rgh(tmp: Path):
        try:
            cfg.write_to(tmp)  # field="p": this case has no `p` block
            return "wrote"
        except ValueError:
            return "refused"
    ok &= check("write_to(field='p') refuses a case with only p_rgh",
                with_copy(P_RGH_CASE, run_p_on_p_rgh) == "refused")

    print("\nfield p, regression vs the pre-change writer (pitzDaily L1):")
    orig = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    if orig and orig.exists():
        import importlib.util
        spec = importlib.util.spec_from_file_location("gcf_orig", orig)
        mod = importlib.util.module_from_spec(spec)
        sys.modules["gcf_orig"] = mod
        spec.loader.exec_module(mod)
        new_txt = with_copy(P_CASE, lambda t: (cfg.write_to(t), (t / "system/fvSolution").read_text())[1])
        import dataclasses
        known = {f.name for f in dataclasses.fields(mod.FullGamgConfig)}
        old_cfg = mod.FullGamgConfig(**{k: v for k, v in cfg.as_dict().items() if k in known})
        old_txt = with_copy(P_CASE, lambda t: (old_cfg.write_to(t), (t / "system/fvSolution").read_text())[1])
        ok &= check("new write_to() == original write_to() byte-for-byte", new_txt == old_txt)
    else:
        print("  SKIP  (pass the original gamg_config_full.py path as argv[1])")

    print("\nscale-study fields (mergeLevels, agglomerator, processorAgglomerator):")
    cfg2 = FullGamgConfig(smoother="DIC", mergeLevels=2, agglomerator="algebraicPair",
                          processorAgglomerator="masterCoarsest", nProcessorsPerMaster=2)

    def run_new(tmp: Path):
        cfg2.write_to(tmp)
        return read_back(tmp)
    rb2 = with_copy(P_CASE, run_new)
    ok &= check("new fields written and read back",
                rb2.get("mergeLevels") == "2" and rb2.get("agglomerator") == "algebraicPair"
                and rb2.get("processorAgglomerator") == "masterCoarsest"
                and rb2.get("nProcessorsPerMaster") == "2")
    ok &= check("default label unchanged by the new fields",
                FullGamgConfig().label() == "GaussSeidel_td_rd_c10_pre0x1m4_post2x1m4_fin2"
                "_cache1_interp0_scaled_pad_cd")

    print("\n" + ("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
