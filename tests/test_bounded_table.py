"""Offline geometry regressions for release outside the table edge."""
import json
import sys
from pathlib import Path
import numpy as np
import fcl
import pytest
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'examples/piper_samples')]
from bounded_table import BoundedTable
from common import guard,Scene
from go_zero import make_home_scene

@pytest.fixture
def config():return json.loads((ROOT/'examples/piper_samples/gbag_config.json').read_text())


def box(center,extents=(.03,.03,.03)):
    return fcl.CollisionObject(fcl.Box(*extents),fcl.Transform(center))


def test_outside_release_is_clear_but_actual_table_and_edge_stay_solid(config):
    table=BoundedTable(config)
    assert not table.collides(box([-.35,-.17,-.02]))
    assert table.collides(box([.1,0,-.02]))
    assert table.collides(box([-.17,0,-.02],(.04,.03,.03)))
    assert not table.collides(box([.1,0,.1]))
    # Do not interpret unmeasured front/side regions as empty.
    assert table.collides(box([2.,-2.,-.2]))


def test_vertices_above_below_plane_at_different_xy_cannot_hide_table_crossing(config):
    table=BoundedTable(config)
    vertices=np.array([[-.30,-.05,-.1],[-.30,.05,-.1],[-.30,0,-.05],
                       [.3,-.05,.1],[.3,.05,.1],[.3,0,.15]])
    assert table.collides_vertices(vertices)


def test_carried_bag_can_descend_only_outside_table(config):
    from gbag import box_corners
    table=BoundedTable(config)
    rear=box_corners([-.5,-.25,-.45],[-.25,-.05,.02])
    assert not table.collides_vertices(rear,clearance_m=-.004)
    assert table.collides_vertices(rear+[.6,0,0],clearance_m=-.004)


def test_calibrated_positive_y_side_keeps_crossing_and_margin_solid(config):
    from gbag import box_corners
    config['table_workspace']['side_edge_y_m'] = .20
    table = BoundedTable(config)
    assert table.side_limit == pytest.approx(.215)
    outside = box_corners([.05, .22, -.12], [.15, .33, -.02])
    assert not table.collides_vertices(outside)
    assert table.collides_vertices(outside - [0., .01, 0.])
    assert table.collides(box([.1, .22, -.05]))
    assert not table.collides(box([.1, .24, -.05]))


def test_live_table_height_is_used(config):
    table=BoundedTable(config,{'normal':[0,0,1],'offset':-.10})
    assert table.collides(box([.1,0,.09]))
    assert not table.collides(box([-.35,0,.09]))


def test_only_opted_in_scene_changes_and_full_opening_envelope_stays_checked(config):
    q=np.rint(np.degrees(config['release_joint_rad'])*1000)/1000
    old=make_home_scene(.07)
    assert {'table:link7','table:link8'}<=set(old.check(q)['problems'])
    scene=make_home_scene(.07,table_geometry=BoundedTable(config))
    assert scene.check(q)['problems']==[]
    front=q.copy();front[0]=0
    assert {'table:link7','table:link8'}<=set(scene.check(front)['problems'])


def test_unknown_edge_is_not_silently_inferred(config):
    config['table_workspace']['basis']='missing_depth'
    with pytest.raises(ValueError,match='布置信息'):BoundedTable(config)
