"""Automated unit & integration tests for the sigorigin pre-deployment toolkit."""
import unittest
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd

from sigorigin import ReferenceAtlas, audit_statistical_gate, render_html_card


class TestSigOrigin(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.atlas = ReferenceAtlas()

    def test_faithful_tcell_anchor_is_green(self):
        bagaev_t = ["CD3D", "CD3E", "CD3G", "CD2", "CD28", "CD5", "CD6", "ICOS", "ITK", "TRAT1"]
        res = self.atlas.audit_signature(bagaev_t, parent_lineage="T_NK", signature_name="Bagaev_T_cells")
        self.assertEqual(res["overall_traffic_light"], "GREEN")
        self.assertGreater(res["med_mol_share_parent"], 0.80)
        self.assertEqual(res["pruning"]["status"], "ALREADY_FAITHFUL")
        self.assertFalse(res["depmap_epithelial_leakage_flag"])

    def test_neutifn15_is_red_unrescuable_in_tumor_but_green_in_blood(self):
        neutifn15 = [
            "IFIT1", "MX1", "HERC5", "IFI6", "ISG15", "IFIT3", "RSAD2", "GBP1",
            "IFIT2", "XAF1", "PARP9", "UBE2L6", "IRF7", "PARP14", "APOL6",
        ]
        res = self.atlas.audit_signature(neutifn15, parent_lineage="Neutrophil", signature_name="NeutIFN-15")
        self.assertEqual(res["overall_traffic_light"], "RED")
        self.assertEqual(res["blood_paired"]["traffic_light"], "GREEN")
        self.assertIn(res["pruning"]["status"], ("UNRESCUABLE_STILL_RED", "UNRESCUABLE_NO_CORE"))
        self.assertTrue(res["depmap_epithelial_leakage_flag"])

    def test_ecotyper_fibroblast_s05_is_red_no_core(self):
        # Canonical epithelial-enriched subset of Fibroblast S05 markers
        s05_sub = ["ERBB3", "OVOL2", "CAMSAP3", "TMC4", "TSPAN15", "KRT19", "EPCAM", "CLDN7", "SPINT1", "RAB25"]
        res = self.atlas.audit_signature(s05_sub, parent_lineage="stroma", signature_name="FibS05_check")
        self.assertEqual(res["overall_traffic_light"], "RED")
        self.assertEqual(res["pruning"]["status"], "UNRESCUABLE_NO_CORE")

    def test_impure_mixed_signature_is_rescued_by_pruning(self):
        # Mix 6 faithful CAF markers with 8 epithelial/housekeeping contaminants
        mixed_caf = [
            "COL1A1", "COL1A2", "COL3A1", "DCN", "LUM", "FAP",
            "EPCAM", "KRT8", "KRT18", "KRT19", "ACTB", "GAPDH", "HSP90AA1", "MKI67",
        ]
        res = self.atlas.audit_signature(mixed_caf, parent_lineage="stroma", signature_name="Mixed_CAF")
        self.assertIn(res["pruning"]["status"], ("RESCUED_TO_GREEN", "IMPROVED_TO_AMBER", "ALREADY_FAITHFUL"))
        self.assertGreater(res["pruning"]["pruned_med_mol_share"], res["med_mol_share_parent"])
        self.assertLess(res["pruning"]["pruned_depmap_mean_log2"], res["depmap_epi_mean_log2"])

    def test_custom_target_f_context_switch(self):
        tls_b = ["CD79A", "CD79B", "MS4A1", "BANK1", "CD19", "FCRL5", "MZB1", "JCHAIN", "BLK"]
        res_hi = self.atlas.audit_signature(tls_b, parent_lineage="B", target_f=0.05)
        res_lo = self.atlas.audit_signature(tls_b, parent_lineage="B", target_f=0.0002)
        self.assertEqual(res_hi["target_override"]["traffic_light"], "GREEN")
        self.assertEqual(res_lo["target_override"]["traffic_light"], "RED")

    def test_axis2_statistical_gate_detects_eq1_inflation(self):
        rng = np.random.default_rng(123)
        n1, n0, m_tot = 80, 220, 200
        # 15 correlated target genes with modest patient separation (Cohen's d ~ 0.35 -> AUC ~ 0.60, Welch z ~ 2.7 -> Phi(z) ~ 0.996!)
        shared = rng.normal(0, 1.0, n1 + n0)
        y = np.array([1] * n1 + [0] * n0)
        shared[:n1] += 0.38
        mat = rng.normal(0, 1.0, (m_tot, n1 + n0))
        for i in range(15):
            mat[i] = 0.85 * shared + np.sqrt(1 - 0.85**2) * rng.normal(0, 1.0, n1 + n0)
        df = pd.DataFrame(mat, index=[f"G{i}" for i in range(m_tot)], columns=[f"P{j}" for j in range(n1 + n0)])
        st = audit_statistical_gate(df, y, [f"G{i}" for i in range(15)], n_boot=200)
        self.assertGreater(st["patient_auc_zscore"], 0.55)
        self.assertLess(st["patient_auc_zscore"], 0.70)
        self.assertGreater(st["eq2_group_sim_phi_z"], 0.95)
        self.assertEqual(st["group_sim_distortion_risk"], "HIGH")
        self.assertGreater(st["mean_pairwise_gene_r"], 0.60)

    def test_html_card_renders_cleanly(self):
        res = self.atlas.audit_signature(["CD3D", "CD3E", "CD3G", "CD2", "CD5"], parent_lineage="T_NK", signature_name="MiniT")
        html_out = render_html_card(res)
        self.assertIn("SigOrigin Pre-Deployment Audit: MiniT", html_out)
        self.assertIn("GREEN", html_out)

    def test_zero_scrna_bulk_nnls_recovers_composition(self):
        # Construct synthetic 5-sample bulk mixture (70% epithelial, 15% T_NK, 15% stroma) from CRC reference
        ci = self.atlas.cancers.index("CRC")
        true_f = np.zeros(7)
        true_f[self.atlas.lineages.index("epithelial")] = 0.70
        true_f[self.atlas.lineages.index("T_NK")] = 0.15
        true_f[self.atlas.lineages.index("stroma")] = 0.15
        mix = true_f @ self.atlas.cancer_cpm[ci]
        df = pd.DataFrame({f"S{k}": mix * (1.0 + 0.02 * k) for k in range(5)}, index=self.atlas.genes)
        est = self.atlas.estimate_bulk_f_nnls(df, exclude_cancers=["CRC"])
        self.assertGreater(est["median_f_hat"]["epithelial"], 0.40)
        self.assertGreater(est["median_f_hat"]["T_NK"], 0.05)

    def test_pruning_reports_within_parent_rho_drop(self):
        mixed_caf = [
            "COL1A1", "COL1A2", "COL3A1", "DCN", "LUM", "FAP",
            "EPCAM", "KRT8", "KRT18", "KRT19", "ACTB", "GAPDH", "HSP90AA1", "MKI67",
        ]
        res = self.atlas.audit_signature(mixed_caf, parent_lineage="stroma", signature_name="Mixed_CAF")
        self.assertIn("within_parent_rho_drop", res["pruning"])
        self.assertIn("state_collapse_warning", res["pruning"])

    def test_cli_bulk_audit_and_gate_sim(self):
        from sigorigin.cli import main as cli_main
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            # Minimal bulk matrix using first 400 genes + key markers
            ci = self.atlas.cancers.index("CRC")
            true_f = np.array([0.02, 0.10, 0.60, 0.12, 0.04, 0.12, 0.0])
            mix = true_f @ self.atlas.cancer_cpm[ci]
            df = pd.DataFrame({f"P{k}": mix for k in range(6)}, index=self.atlas.genes)
            expr_p = td_p / "bulk.tsv"
            df.iloc[:4000].to_csv(expr_p, sep="\t")
            out_j = td_p / "bulk_out.json"
            rc = cli_main([
                "bulk-audit", "--bulk-expr", str(expr_p),
                "--genes", "CD3D,CD3E,CD3G,CD2,CD5,ITK",
                "--parent", "T_NK", "--out-json", str(out_j),
            ])
            self.assertEqual(rc, 0)
            self.assertTrue(out_j.exists())

            # Standalone gate-sim test
            rng = np.random.default_rng(7)
            mat = rng.normal(5.0, 1.0, (40, 20))
            mat[:10, :10] += 0.8
            g_df = pd.DataFrame(mat, index=[f"G{i}" for i in range(40)], columns=[f"S{j}" for j in range(20)])
            l_df = pd.DataFrame({"sample": [f"S{j}" for j in range(20)], "y": [1]*10 + [0]*10})
            e2, l2, oj2 = td_p / "g.tsv", td_p / "l.tsv", td_p / "gate.json"
            g_df.to_csv(e2, sep="\t"); l_df.to_csv(l2, sep="\t", index=False)
            rc2 = cli_main([
                "gate-sim", "--expr", str(e2), "--labels", str(l2),
                "--genes", ",".join(f"G{i}" for i in range(10)), "--out-json", str(oj2),
            ])
            self.assertEqual(rc2, 0)
            self.assertTrue(oj2.exists())

    def test_median_ratio_recovers_rare_and_major_lineages(self):
        # Synthetic CRC bulk mixture with rare T_NK (2%), B (1%), Neutrophil (0.5%) + major epithelial (70%), stroma (21.5%), myeloid (5%)
        ci = self.atlas.cancers.index("CRC")
        true_f = np.zeros(7)
        true_f[self.atlas.lineages.index("epithelial")] = 0.70
        true_f[self.atlas.lineages.index("stroma")] = 0.215
        true_f[self.atlas.lineages.index("myeloid")] = 0.05
        true_f[self.atlas.lineages.index("T_NK")] = 0.02
        true_f[self.atlas.lineages.index("B")] = 0.01
        true_f[self.atlas.lineages.index("Neutrophil")] = 0.005
        mix = true_f @ self.atlas.cancer_cpm[ci]
        df = pd.DataFrame({f"S{k}": mix * (1.0 + 0.03 * k) for k in range(5)}, index=self.atlas.genes)
        est = self.atlas.estimate_bulk_f(df, estimator="median_ratio", exclude_cancers=["CRC"])
        self.assertEqual(est["estimator"], "median_ratio")
        self.assertGreater(est["median_f_hat"]["epithelial"], 0.40)
        self.assertGreater(est["median_f_hat"]["T_NK"], 0.005)
        self.assertGreater(est["median_f_hat"]["B"], 0.002)

    def test_cli_bulk_audit_nnls_and_median_ratio(self):
        from sigorigin.cli import main as cli_main
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            ci = self.atlas.cancers.index("CRC")
            true_f = np.array([0.01, 0.08, 0.65, 0.10, 0.04, 0.12, 0.0])
            mix = true_f @ self.atlas.cancer_cpm[ci]
            df = pd.DataFrame({f"P{k}": mix for k in range(4)}, index=self.atlas.genes)
            expr_p = td_p / "bulk.tsv"
            df.iloc[:4000].to_csv(expr_p, sep="\t")
            for est in ("median_ratio", "nnls"):
                oj = td_p / f"out_{est}.json"
                rc = cli_main([
                    "bulk-audit", "--bulk-expr", str(expr_p), "--estimator", est,
                    "--genes", "CD3D,CD3E,CD3G,CD2,CD5,ITK", "--parent", "T_NK", "--out-json", str(oj),
                ])
                self.assertEqual(rc, 0)
                self.assertTrue(oj.exists())

    def test_patient_level_state_screen_dual_pass_and_collapse_warnings(self):
        # 1. Dual pass: Monocyte/macrophage S05-like panel (myeloid core + shared contaminants)
        pass_genes = [
            "CD163", "MRC1", "C1QA", "C1QB", "C1QC", "VSIG4", "MS4A4A", "MARCO",
            "EPCAM", "KRT8", "KRT18", "MKI67",
        ]
        res_pass = self.atlas.audit_signature(pass_genes, parent_lineage="myeloid", signature_name="Myel_Pass")
        pr_p = res_pass["pruning"]
        self.assertEqual(pr_p["state_screen_method"], "patient_within_cancer_midrank")
        self.assertIn("within_parent_rho_part", pr_p)
        self.assertTrue(np.isfinite(pr_p["within_parent_rho_drop"]))
        self.assertTrue(np.isfinite(pr_p["within_parent_rho_part"]))

        # 2. Collapse warning: pure NK/T anchor mixed with unrelated epithelial/stromal genes -> low rho_drop
        collapse_genes = [
            "NKG7", "GNLY", "KLRD1", "KLRB1", "PRF1", "GZMA",
            "COL1A1", "COL1A2", "DCN", "LUM", "EPCAM", "KRT8", "KRT19", "KRT18",
        ]
        res_col = self.atlas.audit_signature(collapse_genes, parent_lineage="T_NK", signature_name="TNK_Collapse")
        self.assertTrue(res_col["pruning"]["state_collapse_warning"])
        self.assertEqual(res_col["pruning"]["state_screen_status"], "WARN_COLLAPSE")

    def test_state_screen_not_evaluable_when_few_dropped_or_no_core(self):
        # All genes kept (<2 dropped) -> NOT_EVALUABLE
        pure_t = ["CD3D", "CD3E", "CD3G", "CD2", "CD28", "CD5", "CD6", "ICOS"]
        res_pure = self.atlas.audit_signature(pure_t, parent_lineage="T_NK", signature_name="PureT")
        self.assertEqual(res_pure["pruning"]["state_screen_status"], "NOT_EVALUABLE")
        self.assertFalse(res_pure["pruning"]["state_collapse_warning"])
        # No core -> NOT_EVALUABLE
        no_core = ["EPCAM", "KRT8", "KRT18", "KRT19", "ACTB", "GAPDH"]
        res_nc = self.atlas.audit_signature(no_core, parent_lineage="stroma", signature_name="NoCore")
        self.assertEqual(res_nc["pruning"]["status"], "UNRESCUABLE_NO_CORE")
        self.assertEqual(res_nc["pruning"]["state_screen_status"], "NOT_EVALUABLE")

    def test_shapley_additivity_exact_to_machine_precision(self):
        from sigorigin.audit import _shapley_7
        ci = self.atlas.cancers.index("CRC")
        mat = self.atlas.cancer_cpm[ci] * self.atlas.cancer_med_f[ci][:, None]
        _, ix, _ = self.atlas.resolve_genes(["CD3D", "CD3E", "CD3G", "CD2", "CD5", "NKG7"])
        sh = _shapley_7(mat, ix)
        self.assertAlmostEqual(float(np.sum(sh)), 1.0, places=12)

    def test_html_card_renders_state_screen_banner(self):
        collapse_genes = [
            "NKG7", "GNLY", "KLRD1", "KLRB1", "PRF1", "GZMA",
            "COL1A1", "COL1A2", "DCN", "LUM", "EPCAM", "KRT8", "KRT19", "KRT18",
        ]
        res = self.atlas.audit_signature(collapse_genes, parent_lineage="T_NK", signature_name="WarnCard")
        html_out = render_html_card(res)
        self.assertIn("WARN_COLLAPSE", html_out)
        self.assertIn("drop", html_out)

    def test_bundle_lineage_weights_sum_to_one_and_eval_tissue_is_scale_invariant(self):
        # Every bundled cancer and blood composition vector must sum strictly to 1.0 (no S < 1 denominator drift)
        row_sums = self.atlas.cancer_med_f.sum(axis=1)
        self.assertTrue(np.allclose(row_sums, 1.0, atol=1e-5), f"Row sums drifted: {row_sums}")
        self.assertAlmostEqual(float(self.atlas.blood_med_f.sum()), 1.0, places=5)
        # Scaling f_7 by an arbitrary S < 1 must yield identical R_parent, omega, and mol_share
        ci = self.atlas.cancers.index("NSCLC")
        pi = self.atlas.lineages.index("Neutrophil")
        _, ix, _ = self.atlas.resolve_genes(["FCGR3B", "CSF3R", "CXCR2", "S100A8", "S100A9"])
        ev1 = self.atlas._eval_tissue(self.atlas.cancer_cpm[ci], self.atlas.cancer_med_f[ci], ix, pi)
        ev_scaled = self.atlas._eval_tissue(self.atlas.cancer_cpm[ci], 0.73 * self.atlas.cancer_med_f[ci], ix, pi)
        self.assertAlmostEqual(ev1["R_parent"], ev_scaled["R_parent"], places=5)
        self.assertAlmostEqual(ev1["mol_share_parent"], ev_scaled["mol_share_parent"], places=5)
        self.assertEqual(ev1["traffic_light"], ev_scaled["traffic_light"])

    def test_exclude_cancers_parity_between_predict_eq1_share_and_audit_signature(self):
        genes = ["CD3D", "CD3E", "CD3G", "CD2", "CD5", "ITK", "NKG7", "GZMA"]
        for par, hc in [("T_NK", "CRC"), ("Neutrophil", "NSCLC")]:
            pred = self.atlas.predict_eq1_share(genes, par, target_f=0.05, exclude_cancers=[hc])
            full = self.atlas.audit_signature(genes, par, target_f=0.05, exclude_cancers=[hc])
            ov = full["target_override"]
            self.assertAlmostEqual(pred["R_ref"], ov["R_parent"], places=5)
            self.assertAlmostEqual(pred["mol_share_hat"], ov["mol_share_parent"], places=5)
            self.assertEqual(pred["traffic_light"], ov["traffic_light"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
