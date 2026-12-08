import itertools
import unittest
import numpy as np
import pandas as pd
from scipy.stats import rankdata

from neutifn_audit import attribute_sample, audit_workflow, compare_draws, make_designs


class RankAudit(unittest.TestCase):
    def test_permutation_definition_and_zero_background_ties(self):
        mat = np.array([[3,0,1,5,0],[0,5,3,1,0],[2,1,4,0,0]],dtype=float)
        table = pd.DataFrame(mat,columns=list("abcde"),index=list("ABC"))
        out = attribute_sample(table, {"set":["a","b"]})
        base = mat.sum(axis=0)
        base[:2] = 0
        def value(v):
            return rankdata(v)[:2].mean()/len(v)
        parts = np.zeros(3)
        for order in itertools.permutations(range(3)):
            v = base.copy()
            for i in order:
                prev = value(v)
                v[:2] += mat[i,:2]
                parts[i] += (value(v)-prev)/6
        np.testing.assert_allclose(out.contribution, parts, atol=1e-13)
        np.testing.assert_allclose(out.score_share.sum(),1)
        np.testing.assert_allclose(out.equal_gene_share, (mat[:,:2]/mat[:,:2].sum(axis=0)).mean(axis=1))
        reversed_out = attribute_sample(table.iloc[::-1,::-1], {"set":["b","a"]}).iloc[::-1]
        np.testing.assert_allclose(out.contribution,reversed_out.contribution)

    def test_coverage_and_no_gain(self):
        x = pd.DataFrame([[0,2,0],[0,1,1]],columns=list("abc"))
        for panel, status in [(["a"],"no_increment"),(["z"],"no_coverage"),(["b","z"],"partial")]:
            out = attribute_sample(x, {"set":panel}, allow_partial=True)
            self.assertTrue(out.status.eq(status).all())
            if status != "partial":
                self.assertTrue(out.score_share.isna().all())
        for genes in [["a","a"],["missing"],list("abc")]:
            with self.assertRaises(ValueError):
                attribute_sample(x,{"set":genes})

    def test_blocked_refits_and_signed_auc_with_ties(self):
        pts = pd.DataFrame(dict(sample=list("abcd"),label=[1,0,1,0],score=[1,3,2,2],block=list("XXYY")))
        calls = []
        def fit(draw, labels):
            calls.append(draw)
            self.assertEqual(list(labels.index),list("abcd"))
            self.assertEqual(labels[:2].sum(),1)
            return None if draw == "permutation_002" else .95
        out, summary = audit_workflow(pts,fit,n_permutations=5)
        self.assertEqual(len(set(calls)),6)
        self.assertEqual(summary["fixed_auc_observed"],.125)
        self.assertEqual(summary["group_auc_extreme"],4)
        self.assertEqual(summary["group_permutations_estimable"],4)
        designs = make_designs(pts,5)
        pd.testing.assert_frame_equal(designs,make_designs(pts,5))
        with self.assertRaises(ValueError):
            compare_draws(pts,designs.iloc[:-1],out[["draw","group_auc"]])
        altered = designs.copy()
        altered.loc[altered.draw=="observed","label"] = [0,1,0,1]
        with self.assertRaises(ValueError):
            compare_draws(pts,altered,out[["draw","group_auc"]])


if __name__ == "__main__":
    unittest.main()
