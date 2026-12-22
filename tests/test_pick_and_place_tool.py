import importlib.util
import json
from pathlib import Path

import pytest
import yaml


ROOT=Path(__file__).resolve().parents[1]
MODULE_PATH=ROOT/'tools/pick_and_place/pick_and_place.py'
SPEC=importlib.util.spec_from_file_location('pick_and_place_tool',MODULE_PATH)
tool=importlib.util.module_from_spec(SPEC);SPEC.loader.exec_module(tool)


def test_object_adapters_keep_grasp_configs_and_runners_separate(tmp_path):
    bag = tool.resolve_task('table', 'basket', 'takeout_bag')
    bottle = tool.resolve_task('table', 'basket', 'bottle')
    assert bag['adapter'] == 'gbag3' and bag['mode'] == 1
    assert bottle['adapter'] == 'bottle' and bottle['mode'] == 2
    assert bag['base_task_config'] != bottle['base_task_config']
    before = {p: p.read_bytes() for p in (bag['base_task_config'], bottle['base_task_config'])}
    commands = {}
    for name, task in [('bag', bag), ('bottle', bottle)]:
        directory = tmp_path / name
        directory.mkdir()
        _, commands[name] = tool.build_effective(task, directory)
    assert Path(commands['bag'][0]).name == 'gbag3-cycle'
    assert 'bottle_cycle.py' in ' '.join(commands['bottle'])
    assert all(p.read_bytes() == content for p, content in before.items())


@pytest.mark.parametrize('initial_code', [0, 1])
@pytest.mark.parametrize('profile',['low_v2','fixed_waypoints'])
def test_bottle_cycle_uses_guarded_initial_home_and_integrated_final_home(tmp_path, monkeypatch, initial_code,profile):
    spec = importlib.util.spec_from_file_location('test_low_bottle_cycle', ROOT / 'tools/pick_and_place/bottle_cycle.py')
    cycle = importlib.util.module_from_spec(spec); spec.loader.exec_module(cycle)
    task = tmp_path / 'bottle.json'
    task.write_text(json.dumps({'grasp_table_contact_reviewed': True,
        'bottle_transfer': {'profile': profile, 'return_home_after_release': True}}))
    monkeypatch.setattr(cycle, 'load_config', lambda path: {
        'task_config_path': task, 'planning_timeout_s': 120, 'auto_enable_arm': True})
    commands = []
    def run(cmd):
        commands.append(cmd)
        return initial_code if len(commands) == 1 else 0
    monkeypatch.setattr(cycle, 'run', run)
    assert cycle.main(['--execute', '--config', 'unused']) == initial_code
    assert '--home-only' in commands[0]
    assert all(cmd[cmd.index('--speed')+1]=='18' for cmd in commands)
    assert not any('go_zero.py' in arg for cmd in commands for arg in cmd)
    assert len(commands) == (2 if initial_code == 0 else 1)


def test_first_calibrated_task_resolves_from_three_parameters():
    task=tool.resolve_task('筐子','桌面','外卖袋')
    assert (task['source'],task['destination'],task['object_type'])==(
        'basket','table','takeout_bag')
    assert task['mode']==1 and task['adapter']=='gbag3'
    assert task['motion_speeds_percent']=={
        'home':30,'observe':30,'approach':20,'lift':20,
        'transfer':25,'release':20,'retreat':30}
    assert task['observe_joint_deg']==[-149.3,38.524,-41.311,-4.021,4.231,0.]
    assert len(task['release_joint_deg'])==6
    expected_above=[-12.667886057545381,64.43199214814827,-105.0971070243938,
                    14.596494934098411,28.563333250636823,-1.4957079694756639]
    assert task['approach_joint_deg']==expected_above
    assert task['retreat_joint_deg']==expected_above
    assert task['pose_sources']=={
        'observe':'calibrated','release':'calibrated_seed_live_adjusted',
        'approach':'calibrated','retreat':'calibrated'}


def test_effective_bag_config_uses_calibrated_required_poses_and_optional_fallbacks(tmp_path):
    task=tool.resolve_task('basket','table','takeout_bag')
    task_path,cycle_path=tool.build_gbag3_files(task,tmp_path)
    effective=json.loads(task_path.read_text())
    assert 'pickup_support_surface' not in effective
    release=effective['table_return']
    assert release['release_joint_deg']==task['release_joint_deg']
    assert release['approach_joint_deg']==task['approach_joint_deg']
    assert release['retreat_joint_deg']==task['retreat_joint_deg']
    assert release['release_joint_policy']=='calibrated_seed_live_geometry'
    assert release['body_center_xy_m']==[0.4061676015408846,-0.05053855566411013]
    assert len(effective['observe_joint_rad'])==6
    assert {key:effective[key] for key in (
        'observe_speed_percent','approach_speed_percent','lift_speed_percent',
        'transfer_speed_percent','release_speed_percent','retreat_speed_percent')}=={
        'observe_speed_percent':30,'approach_speed_percent':20,
        'lift_speed_percent':20,'transfer_speed_percent':25,
        'release_speed_percent':20,'retreat_speed_percent':30}
    cycle=json.loads(cycle_path.read_text())
    assert cycle['task_config']==str(task_path)
    assert cycle['no_planning_timeout'] is True
    assert cycle['home_speed_percent']==30
    assert cycle['auto_enable_arm'] is True


def test_reverse_table_to_basket_uses_only_calibrated_location_yaml(tmp_path):
    task=tool.resolve_task('桌面','筐子','外卖袋')
    assert task['pickup_support_surface']=='table'
    assert task['observe_joint_deg']==pytest.approx(
        [0.,0.,-50.13380707394703,0.,38.10169337642041,0.])
    assert task['release_joint_deg']==pytest.approx(
        [-149.3,150.2390934576508,-153.8,-58.55108069203087,
         48.20765627545788,-26.009503780626584])
    task_path,_=tool.build_gbag3_files(task,tmp_path)
    table_return=json.loads(task_path.read_text())['table_return']
    assert json.loads(task_path.read_text())['pickup_support_surface']=='table'
    assert table_return['release_joint_policy']=='fixed_joint'
    assert table_return['approach_joint_deg']==task['approach_joint_deg']
    assert table_return['retreat_joint_deg']==task['retreat_joint_deg']


def test_missing_source_observation_or_destination_release_is_rejected(tmp_path):
    locations=yaml.safe_load(tool.DEFAULT_LOCATIONS.read_text())
    objects=tool.DEFAULT_OBJECTS
    locations['locations']['basket']['observe']=None
    path=tmp_path/'locations.yaml';path.write_text(yaml.safe_dump(locations,allow_unicode=True))
    with pytest.raises(ValueError,match='basket.observe未标定'):
        tool.resolve_task('basket','table','takeout_bag',path,objects)
    locations=yaml.safe_load(tool.DEFAULT_LOCATIONS.read_text())
    locations['locations']['table']['placements']['takeout_bag']['release']=None
    path.write_text(yaml.safe_dump(locations,allow_unicode=True))
    with pytest.raises(ValueError,match='release未标定'):
        tool.resolve_task('basket','table','takeout_bag',path,objects)


@pytest.mark.parametrize('mutation,match',[
    (lambda speeds:speeds.update(transfer=31),'1–30'),
    (lambda speeds:speeds.pop('retreat'),'缺少阶段'),
])
def test_invalid_yaml_motion_speed_profile_is_rejected(tmp_path,mutation,match):
    objects=yaml.safe_load(tool.DEFAULT_OBJECTS.read_text())
    mutation(objects['objects']['takeout_bag']['motion_speeds_percent'])
    path=tmp_path/'objects.yaml'
    path.write_text(yaml.safe_dump(objects,allow_unicode=True))
    with pytest.raises(ValueError,match=match):
        tool.resolve_task('basket','table','takeout_bag',tool.DEFAULT_LOCATIONS,path)


def test_optional_calibrated_approach_and_retreat_are_forwarded(tmp_path):
    locations=yaml.safe_load(tool.DEFAULT_LOCATIONS.read_text())
    placement=locations['locations']['table']['placements']['takeout_bag']
    placement['approach']={'joint_deg':[1,2,3,4,5,6]}
    placement['retreat']={'joint_deg':[6,5,4,3,2,1]}
    path=tmp_path/'locations.yaml';path.write_text(yaml.safe_dump(locations,allow_unicode=True))
    task=tool.resolve_task('basket','table','takeout_bag',path,tool.DEFAULT_OBJECTS)
    assert task['approach_joint_deg']==[1.,2.,3.,4.,5.,6.]
    assert task['retreat_joint_deg']==[6.,5.,4.,3.,2.,1.]
    task_path,_=tool.build_gbag3_files(task,tmp_path)
    effective=json.loads(task_path.read_text())['table_return']
    assert effective['approach_joint_deg']==task['approach_joint_deg']
    assert effective['retreat_joint_deg']==task['retreat_joint_deg']


def test_registered_bottle_mode_uses_the_same_two_yaml_contract(tmp_path):
    locations=yaml.safe_load(tool.DEFAULT_LOCATIONS.read_text())
    known_release=(locations['locations']['table']['placements']
                   ['takeout_bag']['release'])
    locations['locations']['basket']['placements']['bottle']={
        'release':known_release,'approach':None,'retreat':None}
    path=tmp_path/'locations.yaml';path.write_text(
        yaml.safe_dump(locations,allow_unicode=True))
    task=tool.resolve_task('table','basket','bottle',path,tool.DEFAULT_OBJECTS)
    assert task['mode']==2 and task['adapter']=='bottle'
    assert task['observe_joint_deg']==pytest.approx(
        [-81.36,44.92,-63.78,3.10,11.29,-9.70])
    assert task['pose_sources']['observe']=='calibrated_object_specific'
    task_path,cycle_path=tool.build_bottle_files(task,tmp_path)
    effective=json.loads(task_path.read_text())
    assert effective['observe_joint_deg']==task['observe_joint_deg']
    assert effective['placement']=={
        'release_joint_deg':task['release_joint_deg'],
        'approach_joint_deg':None,'retreat_joint_deg':None}
    assert json.loads(cycle_path.read_text())['task_config']==str(task_path)
    assert json.loads(cycle_path.read_text())['auto_enable_arm'] is True


def test_bottle_dispatcher_preserves_transition_hold_and_stored_placement(tmp_path):
    task=tool.resolve_task('table','basket','bottle')
    base=json.loads(task['base_task_config'].read_text())
    assert task['release_joint_deg']==base['placement']['release_joint_deg']
    assert task['approach_joint_deg']==[98.718,32.495,-93.720,-1.289,25.192,.584]
    assert task['retreat_joint_deg']==task['approach_joint_deg']
    task_path,_=tool.build_bottle_files(task,tmp_path)
    effective=json.loads(task_path.read_text())
    assert effective['bottle_transfer']['profile']=='fixed_waypoints'
    assert effective['bottle_transfer']['stop_at_observation_transition'] is True
    assert effective['observe_joint_deg']==base['observe_joint_deg']
    assert effective['lift_m']==.04
    assert effective['bottle_transfer']==base['bottle_transfer']
    assert effective['bottle_active_perception']==base['bottle_active_perception']
    assert effective['placement']=={
        'release_joint_deg':task['release_joint_deg'],
        'approach_joint_deg':task['approach_joint_deg'],
        'retreat_joint_deg':task['retreat_joint_deg']}


def test_bottle_observation_does_not_reuse_takeout_bag_view():
    with pytest.raises(ValueError,match=r'basket\.observations\.bottle未标定'):
        tool.resolve_task('basket','table','bottle')


def test_auto_enable_policy_must_be_boolean_in_object_yaml(tmp_path):
    objects=yaml.safe_load(tool.DEFAULT_OBJECTS.read_text())
    objects['objects']['takeout_bag']['cycle']['auto_enable_arm']='yes'
    path=tmp_path/'objects.yaml';path.write_text(
        yaml.safe_dump(objects,allow_unicode=True))
    with pytest.raises(ValueError,match='auto_enable_arm'):
        tool.resolve_task('basket','table','takeout_bag',tool.DEFAULT_LOCATIONS,path)
