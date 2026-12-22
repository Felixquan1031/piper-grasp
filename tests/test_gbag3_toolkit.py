import json
import subprocess
import sys
from pathlib import Path

import pytest


ROOT=Path(__file__).resolve().parents[1]
TOOL=ROOT/'tools/gbag3_pick_place'
sys.path.insert(0,str(TOOL))
import cycle


def config():return cycle.read_config(TOOL/'tool_config.json')


def test_toolkit_stage_order_is_complete_and_fail_closed():
    stages=cycle.build_stages(config())
    assert [stage.name for stage in stages]==['initial_home','pick_place','final_home']
    assert stages[0].command[-1]=='--execute'
    assert stages[0].command[:2]==(str(ROOT/'.venv/bin/python'),
                                  str(ROOT/'examples/piper_samples/go_zero.py'))
    assert stages[1].command[:2]==(str(ROOT/'.venv/bin/python'),
                                  str(ROOT/'examples/piper_samples/gbag3.py'))
    assert '--auto-observe' in stages[1].command
    assert '--no-view' in stages[1].command
    assert stages[2].command==stages[0].command
    assert '--direct' in stages[2].command
    assert '--close-gripper-after-zero' in stages[2].command
    assert '--auto-enable' in stages[0].command
    assert '--auto-enable' in stages[2].command
    assert stages[0].command[stages[0].command.index('--speed')+1]=='9'
    assert '闭合空夹爪' in stages[2].description


def test_yaml_home_speed_is_forwarded_to_both_home_stages():
    stages=cycle.build_stages({**config(),'home_speed_percent':30})
    for stage in (stages[0],stages[2]):
        assert stage.command[stage.command.index('--speed')+1]=='30'


def test_auto_enable_is_explicitly_configurable_for_home_stages():
    enabled=cycle.build_stages(config())
    disabled=cycle.build_stages({**config(),'auto_enable_arm':False})
    assert all('--auto-enable' in stage.command for stage in (enabled[0],enabled[2]))
    assert all('--auto-enable' not in stage.command for stage in (disabled[0],disabled[2]))


def test_offline_check_reports_single_view_open_loop_lift_policy():
    report=cycle.offline_check(config())
    assert report['adaptive_second_view'] is False
    assert report['visual_lift_verification'] is False


def test_configured_trial_flags_are_forwarded_only_to_pick():
    trial=cycle.build_stages(config())
    normal=cycle.build_stages({**config(),'experimental_handle_base_contact':False,
                              'no_planning_timeout':False})
    for flag in ('--experimental-handle-base-contact','--no-planning-timeout'):
        assert all(flag not in stage.command for stage in normal)
        assert flag in trial[1].command
        assert flag not in trial[0].command and flag not in trial[2].command


def test_failed_pick_never_runs_final_home(tmp_path,monkeypatch):
    seen=[]
    monkeypatch.setattr(cycle,'git_revision',lambda:'test')
    def runner(stage,run_dir,environment):
        seen.append(stage.name)
        return {'name':stage.name,'exit_code':2}
    code=cycle.execute_cycle(config(),tmp_path,runner)
    assert code==2 and seen==['initial_home']
    # Let initial home pass and the pick fail.
    seen.clear()
    def pick_failure(stage,run_dir,environment):
        seen.append(stage.name)
        return {'name':stage.name,'exit_code':0 if stage.name=='initial_home' else 3}
    code=cycle.execute_cycle(config(),tmp_path,pick_failure)
    assert code==3 and seen==['initial_home','pick_place']
    report=json.loads((tmp_path/'cycle.json').read_text())
    assert report['failed_stage']=='pick_place'
    assert report['final_home_stage_started'] is False


def test_success_runs_both_homing_stages(tmp_path,monkeypatch):
    seen=[];monkeypatch.setattr(cycle,'git_revision',lambda:'test')
    def runner(stage,run_dir,environment):
        seen.append(stage.name);return {'name':stage.name,'exit_code':0}
    release=lambda result:{'confirmed':True,'result_file':'test/result.json'}
    home=lambda result:{'confirmed':True,'result_file':'test/home-result.json'}
    assert cycle.execute_cycle(config(),tmp_path,runner,release,home)==0
    assert seen==['initial_home','pick_place','final_home']
    report=json.loads((tmp_path/'cycle.json').read_text())
    assert report['schema_version']==2 and report['status']=='complete'
    assert report['release_confirmation']['confirmed'] is True
    assert report['final_home_stage_started'] is True
    assert report['final_home_stage_completed'] is True
    assert report['final_home_confirmation']['confirmed'] is True
    assert report['stages_completed']==['initial_home','pick_place','final_home']
    assert report['started_at_local'] and report['started_at_utc']


@pytest.mark.parametrize('key,value',[('schema_version',2),('schema_version',True),('planning_timeout_s',301),
                                       ('planning_timeout_s',0),('headless','yes'),
                                       ('home_speed_percent',31),('home_speed_percent',True),
                                       ('auto_enable_arm','yes')])
def test_bad_tool_config_is_rejected(tmp_path,key,value):
    data=json.loads((TOOL/'tool_config.json').read_text());data[key]=value
    data['task_config']=str(ROOT/'examples/piper_samples/gbag3_config.json')
    path=tmp_path/'bad.json';path.write_text(json.dumps(data))
    with pytest.raises(ValueError):cycle.read_config(path)


def test_toolkit_check_is_offline_and_ready():
    result=subprocess.run([str(ROOT/'gbag3-cycle'),'--check'],cwd=ROOT,
        text=True,capture_output=True,timeout=30,check=True)
    report=json.loads(result.stdout)
    assert report['status']=='toolkit_ready'
    assert report['motion_commanded'] is False
    assert report['stage_order']==['initial_home','pick_place','final_home']
    assert report['waypoint_check']['status']=='endpoints_clear'


def test_atomic_json_fsyncs_file_and_parent_directory(tmp_path,monkeypatch):
    calls=[];real=cycle.os.fsync
    monkeypatch.setattr(cycle.os,'fsync',lambda fd:calls.append(fd) or real(fd))
    path=tmp_path/'cycle.json';cycle.atomic_json(path,{'status':'running'})
    assert json.loads(path.read_text())=={'status':'running'}
    assert len(calls)==2 and not path.with_name('cycle.json.tmp').exists()


def test_stage_exception_and_interrupt_are_persisted(tmp_path,monkeypatch):
    monkeypatch.setattr(cycle,'git_revision',lambda:'test')
    calls=[]
    def error_runner(stage,*args):
        calls.append(stage.name)
        if stage.name=='pick_place':raise OSError('synthetic stage failure')
        return {'name':stage.name,'exit_code':0}
    with pytest.raises(OSError,match='synthetic'):
        cycle.execute_cycle(config(),tmp_path,error_runner)
    report=json.loads((tmp_path/'cycle.json').read_text())
    assert report['status']=='error' and report['failed_stage']=='pick_place'
    assert report['stages'][-1]['outcome']=='error'
    assert report['stages'][-1]['command'][1].endswith('gbag3.py')
    assert report['error_type']=='OSError' and 'current_stage' not in report

    def interrupted(stage,*args):raise KeyboardInterrupt()
    with pytest.raises(KeyboardInterrupt):
        cycle.execute_cycle(config(),tmp_path,interrupted)
    report=json.loads((tmp_path/'cycle.json').read_text())
    assert report['status']=='interrupted' and report['failed_stage']=='initial_home'
    assert report['stages'][-1]['outcome']=='interrupted'


def test_unconfirmed_release_stops_before_final_home(tmp_path,monkeypatch):
    seen=[];monkeypatch.setattr(cycle,'git_revision',lambda:'test')
    def runner(stage,*args):seen.append(stage.name);return {'name':stage.name,'exit_code':0}
    def unconfirmed(result):raise RuntimeError('no release proof')
    assert cycle.execute_cycle(config(),tmp_path,runner,unconfirmed)==1
    assert seen==['initial_home','pick_place']
    report=json.loads((tmp_path/'cycle.json').read_text())
    assert report['status']=='failed' and report['failed_stage']=='pick_place'
    assert report['final_home_stage_started'] is False
    assert report['release_confirmation'] is None


def test_release_verifier_uses_latest_structured_run_and_strict_boolean(tmp_path,monkeypatch):
    allowed=tmp_path/'results/user_samples/run';allowed.mkdir(parents=True)
    monkeypatch.setattr(cycle,'PROJECT_ROOT',tmp_path)
    result_path=allowed/'result.json'
    result_path.write_text(json.dumps({'status':cycle.RELEASE_STATUS,'released':True,
        'released_opening_feedback_mm':84.5,'physical_release_visually_verified':False}))
    evidence=cycle.verify_pick_release({'latest_generated_run_directory':str(allowed)})
    assert evidence['confirmed'] is True and evidence['released_opening_feedback_mm']==84.5
    result_path.write_text(json.dumps({'status':cycle.RELEASE_STATUS,'released':1}))
    with pytest.raises(RuntimeError,match='未明确确认'):
        cycle.verify_pick_release({'latest_generated_run_directory':str(allowed)})


def test_final_home_verifier_requires_zero_then_stable_full_close(tmp_path,monkeypatch):
    allowed=tmp_path/'results/user_samples/home';allowed.mkdir(parents=True)
    monkeypatch.setattr(cycle,'PROJECT_ROOT',tmp_path)
    result_path=allowed/'result.json'
    payload={'status':'zero_reached','mode':'direct_zero','state':{
        'joints_mdeg':[0]*6,'arm_status':0,'motion_status':0,'error_code':0,
        'motors':[{'enabled':True,'fault':False} for _ in range(6)]},
        'gripper_home':{'zero_definition':'full_close','target_feedback_mm':-.6,
            'actual_feedback_mm':-.7,'logical_position_mm':-.1,
            'encoder_zero_changed':False}}
    result_path.write_text(json.dumps(payload))
    evidence=cycle.verify_final_home({'latest_generated_run_directory':str(allowed)})
    assert evidence['confirmed'] is True
    assert evidence['closed_actual_feedback_mm']==-.7
    payload['gripper_home']['zero_definition']='full_open'
    result_path.write_text(json.dumps(payload))
    with pytest.raises(RuntimeError,match='稳定闭合'):
        cycle.verify_final_home({'latest_generated_run_directory':str(allowed)})


def test_missing_final_close_evidence_marks_cycle_failed(tmp_path,monkeypatch):
    seen=[];monkeypatch.setattr(cycle,'git_revision',lambda:'test')
    def runner(stage,*args):seen.append(stage.name);return {'name':stage.name,'exit_code':0}
    release=lambda result:{'confirmed':True}
    home=lambda result:(_ for _ in ()).throw(RuntimeError('not closed'))
    assert cycle.execute_cycle(config(),tmp_path,runner,release,home)==1
    report=json.loads((tmp_path/'cycle.json').read_text())
    assert seen==['initial_home','pick_place','final_home']
    assert report['status']=='failed' and report['failed_stage']=='final_home'
    assert report['final_home_stage_completed'] is False
    assert report['final_home_confirmation'] is None


def test_structured_run_directory_parser_tolerates_ansi_and_legacy():
    event='GBAG3_EVENT '+json.dumps({'event':'run_directory','path':'/tmp/new'})
    assert cycle.parse_run_directory('\x1b[32m'+event+'\x1b[0m\n')=='/tmp/new'
    assert cycle.parse_run_directory('日志目录: /tmp/legacy\n')=='/tmp/legacy'
    assert cycle.parse_run_directory('GBAG3_EVENT not-json') is None


def test_offline_timeout_has_friendly_error(monkeypatch):
    monkeypatch.setattr(cycle.subprocess,'run',lambda *args,**kwargs:
        (_ for _ in ()).throw(subprocess.TimeoutExpired(args[0],60)))
    with pytest.raises(RuntimeError,match='60 秒'):
        cycle.offline_check(config())


def test_check_cli_prints_friendly_runtime_error_without_traceback(monkeypatch,capsys):
    monkeypatch.setattr(sys,'argv',['cycle.py','--check'])
    monkeypatch.setattr(cycle,'offline_check',lambda config:
        (_ for _ in ()).throw(RuntimeError('synthetic timeout')))
    assert cycle.main()==2
    error=capsys.readouterr().err
    assert error=='离线检查失败：synthetic timeout\n' and 'Traceback' not in error
