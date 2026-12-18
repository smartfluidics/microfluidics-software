# -*- coding: utf-8 -*-
from __future__ import annotations

import asyncio
import tempfile
import unittest
from pathlib import Path

from closed_loop import handoff_setup as hs


class ChemistryNoTeosTests(unittest.TestCase):
    def test_teos_not_in_chem_reagents(self):
        chem = hs.default_chemistry()
        self.assertNotIn("TEOS", chem.var_names())
        self.assertIn("Ag", chem.var_names())
        self.assertEqual(chem.always_on, ("Ag", "ASC"))

    def test_lab_pumps_include_teos_port(self):
        self.assertEqual(hs.LAB_PUMPS[0], "TEOS")
        ports = hs.default_ports()
        self.assertEqual(ports["TEOS"], ("A", 0))


class AssemblyTests(unittest.TestCase):
    def test_stages_synth_time(self):
        st = hs.make_stages(synth_s=70)
        synth = next(s for s in st if s.kind == "synth")
        self.assertAlmostEqual(float(synth.time_s), 70.0)

    def test_shared_assembly_prescribed(self):
        async def _main():
            with tempfile.TemporaryDirectory() as td:
                SYNTH_S = 70.0
                chem = hs.default_chemistry()
                ports = hs.default_ports()
                stages = hs.make_stages(synth_s=SYNTH_S)
                lab = hs.make_lab(None, ports=ports, stages=stages, scans_dir=str(Path(td) / "scans"), dry_run=True)
                obj = hs.make_objective()
                opt = hs.make_prescribed_optimizer(
                    csv=Path(__file__).resolve().parents[1] / "examples" / "bayes_first_points_replay.csv",
                    chemistry=chem,
                )
                opt._queue = opt._queue[:2]
                opt.stop.max_points = 2
                camp = hs.make_campaign(lab=lab, objective=obj, optimizer=opt, campaign_dir=str(Path(td) / "camp"))
                await asyncio.wait_for(camp.start(), timeout=30)
                self.assertEqual(len(camp.state.points), 2)
                self.assertEqual(camp.state.points[0]["x"].get("TEOS", 0.0), 0.0)

        asyncio.run(_main())

    def test_aligned_pca_optimizer_uses_chem_without_teos(self):
        chem = hs.default_chemistry()
        opt = hs.make_aligned_pca_optimizer(chem=chem, max_points=5)
        self.assertNotIn("TEOS", chem.var_names())
        self.assertIs(opt.chemistry, chem)
        self.assertEqual(opt.acq_mode, "global_evr")
        self.assertNotIn("TEOS", list(opt.gen.var_names))


if __name__ == "__main__":
    unittest.main(verbosity=2)
