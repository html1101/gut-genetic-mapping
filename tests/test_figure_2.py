"""Regression checks for allele filtering, mixed-model inference, and calibration."""
import sys
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import chi2
from threadpoolctl import threadpool_limits
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'analysis'))
import figure_2_gwas as g
from paper_statistics import published_marker_counts

class ScanTests(unittest.TestCase):
    def test_maf_allele_invariance_and_missing(self):
        calls = np.array([[0, 1, 2, np.nan], [2, 2, 2, np.nan], [0, 0, 1, 2]])
        np.testing.assert_allclose(g.minor_allele_frequency(calls, '1'), [.5, 0, .375])
        np.testing.assert_allclose(g.minor_allele_frequency(calls, '1'),
                                   g.minor_allele_frequency(2-calls, '1'))
        np.testing.assert_allclose(g.minor_allele_frequency(calls, 'X'), [.5, 0, 1/3])

    def test_reference_filter_and_autosomal_kinship(self):
        calls = np.array([[0., 0., 1., 2.], [0., 1., 2., 2.]])
        np.testing.assert_array_equal(g.marker_filter(calls, "1"), [True, False])
        np.testing.assert_array_equal(g.marker_filter(calls, "1", "maf"), [True, True])
        info = pd.DataFrame({"chr":g.CHROMOSOMES})
        x = np.tile([0., 1., 2., 0.], (20,1))
        original = g.make_loco_kinship(x, info)
        x[-1] = [2., 0., 0., 2.]
        changed = g.make_loco_kinship(x, info)
        for chromosome in g.CHROMOSOMES:
            np.testing.assert_allclose(original[chromosome], changed[chromosome])
        centered = x[:-1] - x[:-1].mean(axis=1, keepdims=True)
        np.testing.assert_allclose(original["X"], centered.T@centered/19)

    def test_ml_and_reml_against_ordinary_least_squares(self):
        rng = np.random.default_rng(42)
        n = 50
        x = np.column_stack([np.ones(n), rng.normal(size=n)])
        y = x @ np.array([.2, .7]) + rng.normal(size=n)
        beta = np.linalg.lstsq(x, y, rcond=None)[0]
        rss = np.sum((y-x@beta)**2)
        with threadpool_limits(limits=1):
            for reml in [False, True]:
                fit = g.fit_mixed_model(y, x, np.eye(n), np.eye(n), reml=reml)
                np.testing.assert_allclose(fit.beta, beta, atol=1e-6)
                variance = rss / (n-2 if reml else n)
                np.testing.assert_allclose(fit.beta_covariance,
                    variance*np.linalg.inv(x.T@x), rtol=2e-4)
                if not reml:
                    self.assertAlmostEqual(fit.nll, n/2*(np.log(2*np.pi*variance)+1), places=5)

    def test_low_rank_fit_against_independent_dense_likelihood(self):
        from scipy.linalg import cho_factor, cho_solve
        from scipy.optimize import minimize
        rng = np.random.default_rng(71)
        n = 36
        z = rng.normal(size=(n, 50))
        kinship = z @ z.T / 50
        groups = np.repeat(np.arange(9), 4)
        pair = (groups[:, None] == groups[None, :]).astype(float)
        x = np.column_stack([np.ones(n), rng.normal(size=n)])
        covariance = .5*kinship + .4*pair + .3*np.eye(n)
        y = x @ np.array([.2, .7]) + rng.multivariate_normal(np.zeros(n), covariance)
        for reml in [False, True]:
            def objective(log_vars):
                v = np.exp(log_vars)
                c = v[0]*kinship + v[1]*pair + v[2]*np.eye(n)
                factor = cho_factor(c, lower=True)
                inv_x = cho_solve(factor, x)
                information = x.T @ inv_x
                beta = np.linalg.solve(information, inv_x.T @ y)
                residual = y-x@beta
                value = (2*np.log(np.diag(factor[0])).sum()
                         + residual @ cho_solve(factor, residual)
                         + (n-x.shape[1] if reml else n)*np.log(2*np.pi))
                if reml:
                    value += np.linalg.slogdet(information)[1]
                return value/2
            with threadpool_limits(limits=1):
                fit = g.fit_mixed_model(y,x,kinship,pair,reml=reml)
                dense = minimize(objective, np.log([.3,.2,.5]), method="L-BFGS-B",
                                 bounds=[(-20,8)]*3, options={"ftol":1e-11,"maxiter":250})
            self.assertTrue(dense.success)
            self.assertAlmostEqual(fit.nll, objective(fit.log_variances), places=7)
            self.assertAlmostEqual(fit.nll, dense.fun, places=5)

    def test_complete_cases_x_and_aliased_design(self):
        rng = np.random.default_rng(9)
        calls = np.array([[0., 1., 2.] * 12, [0., 2.] * 18])
        calls[0, 0] = np.nan
        y = rng.normal(size=36)
        info = pd.DataFrame({"marker":["a","b"], "position_mb":[1.,2.]})
        with threadpool_limits(limits=1):
            for chromosome in ["1", "X"]:
                out = g.refit_chromosome(y, calls, info, np.eye(36), np.eye(36),
                    g.ScanTarget("DNA", "otu", "test", .05, chromosome, "maf"))
                self.assertEqual(out.loc[out.marker.eq("a"), "n_mice"].iloc[0],
                                 23 if chromosome == "X" else 35)
                b = out.loc[out.marker.eq("b")]
                self.assertEqual(b.loc[b["P.type"].eq("P"), "df"].iloc[0], 1)
                self.assertNotIn("dom.P", b["P.type"].tolist())
                if chromosome == "X":
                    self.assertEqual(set(out["P.type"]), {"P"})

    def test_fast_scan_matches_fixed_covariance_gls(self):
        rng = np.random.default_rng(14)
        n = 60
        calls = np.array([[0.,1.,2.]*20])
        calls[0,0] = np.nan
        y = rng.normal(size=n)
        info = pd.DataFrame({'marker':['a'],'position_mb':[1.]})
        out = g.fixed_covariance_scan(y,calls,info,np.eye(n),np.eye(n),
                    g.ScanTarget('DNA','otu','test',.05,'1','maf'),np.array([.2,.3,.5]))
        ad = 1-calls[0]
        dom = np.where(np.isnan(calls[0]),np.nan,(calls[0]==1).astype(float))
        ad = np.where(np.isnan(ad),np.nanmean(ad),ad)
        dom = np.where(np.isnan(dom),np.nanmean(dom),dom)
        x = np.column_stack([np.ones(n),ad,dom])
        cov = np.linalg.inv(x.T@x)
        beta = cov@x.T@y
        expected = {'P':beta[1:]@np.linalg.solve(cov[1:,1:],beta[1:]),
                    'add.P':beta[1]**2/cov[1,1], 'dom.P':beta[2]**2/cov[2,2]}
        for row in out.to_dict('records'):
            self.assertAlmostEqual(row['lrt'],expected[row['P.type']],places=8)
            self.assertEqual(row['n_mice'],n)
            self.assertTrue(row['statistic_type'].startswith('APPROX'))

    def test_gc_before_threshold_and_no_deflation(self):
        scores = chi2.ppf(np.linspace(.001, .999, 999), 1)
        frame = pd.DataFrame({'P.type':['P']*999, 'raw_p_value':chi2.sf(2*scores,1)})
        result = g.calibrate_tests(frame)
        np.testing.assert_allclose(result.lambda_gc, 2)
        np.testing.assert_allclose(result.p_value, chi2.sf(scores,1))
        frame.raw_p_value = chi2.sf(.8*scores,1)
        np.testing.assert_allclose(g.calibrate_tests(frame).p_value, frame.raw_p_value)

    def test_recurrence_collapses_tests_not_traits(self):
        loci = pd.DataFrame({'assay':['DNA']*3, 'level':['otu']*3,
                             'trait':['a','a','b'], 'markers':['m1, m2','m1, m2','m1']})
        snps = pd.DataFrame({'marker':['m1','m2'], 'chr':['1','1'], 'position_mb':[1,2]})
        counts = published_marker_counts(loci,snps).set_index('marker')['count']
        self.assertEqual(counts.to_dict(), {'m1':2,'m2':1})

if __name__ == '__main__': unittest.main()
