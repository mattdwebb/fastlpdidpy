"""Owned panel differences for repeated assignments and whole-cluster deletions."""
import numpy as np
import pandas as pd
from .core import _setup, _regress


class PreparedEstimator:
    """Internal scalar path; public ``fit`` retains all horizon diagnostics.

    Only outcome/covariate leads and panel row lookups are invariant. Clean
    controls, regression weights, coefficients and native scores are recomputed.
    """
    def __init__(self, data, y, time, unit=None, gvar=None, treatment=None,
                 cluster=None, covariates=None, event_window=None,
                 data_mode="auto", **options):
        f, self.post, self.lo, self.hi, self.weighting, self.covariates, self.lag = _setup(
            data, y, time, unit, gvar, treatment, cluster, covariates,
            event_window, data_mode, options)
        if options.get('null', 0) != 0:
            raise NotImplementedError('prepare adjusted outcomes for a nonzero sharp null')
        self._f = f[[c for c in f if c.startswith('_')]].copy(deep=True)
        self.cluster_ids = tuple(sorted(f._cluster.unique()))
        if f.groupby('_cluster')._g.nunique().max() != 1:
            raise ValueError('prepared assignments require one cohort per cluster')
        self.cohorts = f.groupby('_cluster')._g.first().reindex(self.cluster_ids).to_numpy()
        self.cohorts.setflags(write=False)
        self._positions, self._values = {}, {}
        source = pd.MultiIndex.from_frame(f[['_unit', '_time']])
        offsets = set(range(self.lo, self.hi + 1)) | {-1, -self.lag, 0}
        for h in offsets:
            keys = pd.MultiIndex.from_arrays([f._unit, f._time + h])
            pos = source.get_indexer(keys)
            pos.setflags(write=False)
            self._positions[h] = pos
        for col in ['_y'] + [f'_x{j}' for j in range(len(self.covariates))]:
            for h, pos in self._positions.items():
                value = f[col].to_numpy(dtype=float)[np.maximum(pos, 0)].copy()
                value[pos < 0] = np.nan
                value.setflags(write=False)
                self._values[col, h] = value

    def at(self, f, col, offset):
        ids = f.index.to_numpy()
        if col != '_d':
            return self._values[col, offset][ids]
        pos = self._positions[offset][ids]
        # A whole-cluster deletion removes whole panel units. Existing leads
        # within every retained unit therefore have exactly the same row map.
        values = self._current_d[np.maximum(pos, 0)].copy()
        values[pos < 0] = np.nan
        return values

    def evaluate(self, cohorts=None, omit=None, native=False):
        a = self.cohorts if cohorts is None else np.asarray(cohorts, float)
        if a.shape != self.cohorts.shape:
            raise ValueError('assignment length differs from prepared clusters')
        a = np.where(np.isnan(a) | (a == 0), np.inf, a)
        if not (np.isposinf(a) | (np.isfinite(a) & (a == np.floor(a)))).all():
            raise ValueError('invalid cohort dates')
        if omit is not None and omit not in self.cluster_ids:
            raise ValueError('unknown deleted cluster')
        f = self._f.copy(deep=False)
        g = f._cluster.map(dict(zip(self.cluster_ids, a))).to_numpy()
        self._current_d = (f._time.to_numpy() >= g).astype(float)
        f = f.assign(_g=g, _d=self._current_d)
        if omit is not None:
            f = f.loc[f._cluster != omit]
        r = _regress(f, self.post, self.weighting, len(self.covariates),
                     self.lag, native=native, prepared=self)
        r.update(status='PASS', estimator='lpdid', data_mode='panel',
                 weighting=self.weighting, event_window=[self.lo, self.hi],
                 pooled_horizons=self.post, covariates_used=self.covariates,
                 covariate_timing=f't-{self.lag}', horizons=[], inference={},
                 target_label=f"{self.weighting} pooled LP-DiD {'RA ' if self.covariates and self.weighting == 'reweighted' else ''}ATT [{self.post[0]},{self.hi}]")
        return r


def prepare_estimator(*args, **kwargs):
    return PreparedEstimator(*args, **kwargs)
