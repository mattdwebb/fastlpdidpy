import numpy as np
import pytest
from fastlpdidpy import fit, prepare_estimator
from test_core import fixture


@pytest.mark.parametrize('weighting',['variance','reweighted'])
@pytest.mark.parametrize('covariates',[[],['x']])
def test_prepared_assignments_deletions(weighting,covariates):
    d=fixture()
    # Actual integer gaps must remain gaps; deleting a cluster removes units.
    d=d.loc[~((d.i==1)&(d.t==2))].copy()
    options=dict(y='y',time='t',unit='i',gvar='g',event_window=(-2,2),
                 weighting=weighting,covariates=covariates)
    p=prepare_estimator(d,**options)
    rng=np.random.default_rng(371)
    for a in [p.cohorts,*[rng.permutation(p.cohorts) for _ in range(3)]]:
        f=d.assign(g=d.i.map(dict(zip(p.cluster_ids,a))))
        for omit in [None,*p.cluster_ids]:
            q=f if omit is None else f.loc[f.i!=omit]
            expected=fit(q,**options)
            actual=p.evaluate(a,omit=omit,native=True)
            point=p.evaluate(a,omit=omit,native=False)
            for key in ['estimate','native_se','native_p']:
                assert actual[key]==pytest.approx(expected[key],abs=3e-11)
            assert point['estimate']==actual['estimate']
            assert np.isnan(point['native_se'])
            for key in ['nobs','n_treated','n_clusters','cohorts_used','support_times','estimation_clusters']:
                assert actual[key]==expected[key]


def test_prepared_owns_input_and_avoids_horizon_regressions(monkeypatch):
    d=fixture(); p=prepare_estimator(d,'y','t',unit='i',gvar='g',event_window=(-2,2))
    first=p.evaluate()['estimate']; d.y=100
    import fastlpdidpy.core as core
    monkeypatch.setattr(core,'_at',lambda *a: (_ for _ in ()).throw(AssertionError('uncached panel lookup')))
    assert p.evaluate()['estimate']==first
    with pytest.raises(ValueError,match='length'):
        p.evaluate([3])
    with pytest.raises(ValueError,match='unknown'):
        p.evaluate(omit=123)
