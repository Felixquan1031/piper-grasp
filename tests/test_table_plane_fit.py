"""Table-plane regression from a narrow visible strip; no hardware imports."""
import sys
from pathlib import Path
import numpy as np
import pytest
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from bottle_perception import fit_table


def test_recorded_narrow_table_passes_without_weakening_support_or_residual():
    with np.load(ROOT/'tests/fixtures/gbag_narrow_table_points.npz') as data:
        points=data['points']
    plane=fit_table(points)
    assert plane['points']>=100
    assert plane['inlier_fraction']>=.3
    assert plane['rms_mm']<2.
    assert plane['support_spans_m'][0]>.04 and plane['support_spans_m'][1]>.1
    n=np.array(plane['normal']);height=(.48*n[0]+plane['offset'])/-n[2]
    assert .005<height<.015
    assert fit_table(points)==plane


def test_broad_noisy_table_with_foreground_outliers():
    rng=np.random.default_rng(18)
    xy=rng.uniform([.15,-.3],[.7,.3],(1400,2))
    table=np.c_[xy,.02*xy[:,0]+rng.normal(0,.0007,len(xy))]
    foreground=rng.uniform([.15,-.3,.025],[.7,.3,.06],(700,3))
    plane=fit_table(np.r_[table,foreground])
    assert plane['normal'][2]>.99 and plane['rms_mm']<1.5


@pytest.mark.parametrize('kind',['few','line','patch','no_plane'])
def test_insufficient_or_degenerate_table_evidence_still_rejected(kind):
    rng=np.random.default_rng(4)
    if kind=='few':points=np.zeros((99,3))
    elif kind=='line':
        points=np.c_[np.linspace(.2,.6,500),rng.normal(0,.0003,500),rng.normal(0,.0003,500)]
    elif kind=='patch':points=rng.uniform([.3,-.01,-.0005],[.32,.01,.0005],(500,3))
    else:points=rng.uniform([.15,-.3,-.039],[.7,.3,.059],(1800,3))
    with pytest.raises(RuntimeError):fit_table(points)
