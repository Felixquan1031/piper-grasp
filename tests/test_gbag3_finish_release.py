import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'examples/piper_samples'))
import gbag3_finish_release as task


def test_only_exact_interrupted_release_can_resume(tmp_path):
    (tmp_path/'ERROR.json').write_text(json.dumps({'error':'张爪期间机械臂移动'}))
    (tmp_path/'resume_plan.json').write_text(json.dumps({'release_tilt':{}}))
    (tmp_path/'source.json').write_text(json.dumps({'source_run':'a','trial_run':'b'}))
    (tmp_path/'table_return_position.json').write_text('{}')
    plan,source=task.load_interrupted(tmp_path)
    assert 'release_tilt' in plan and source['trial_run']=='b'
    (tmp_path/'result.json').write_text('{}')
    with pytest.raises(RuntimeError,match='未完成释放'):task.load_interrupted(tmp_path)


def test_other_failure_cannot_be_replayed_as_release(tmp_path):
    for name,value in [('ERROR.json',{'error':'other'}),('resume_plan.json',{}),
                       ('source.json',{}),('table_return_position.json',{})]:
        (tmp_path/name).write_text(json.dumps(value))
    with pytest.raises(RuntimeError,match='不是在张爪'):task.load_interrupted(tmp_path)
