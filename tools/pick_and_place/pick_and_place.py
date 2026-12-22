#!/usr/bin/env python3
"""Configuration-driven pick-and-place dispatcher.

The public task identity is exactly ``source``, ``destination`` and
``object_type``.  Observation and placement poses are resolved from two YAML
files; execution remains delegated to a tested object adapter.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import yaml


TOOL_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = TOOL_DIR.parents[1]
DEFAULT_LOCATIONS = TOOL_DIR / 'locations.yaml'
DEFAULT_OBJECTS = TOOL_DIR / 'objects.yaml'
GBAG_CYCLE = PROJECT_ROOT / 'gbag3-cycle'
BOTTLE_CYCLE = TOOL_DIR / 'bottle_cycle.py'
VENV_PYTHON = PROJECT_ROOT / '.venv/bin/python'
GBAG_SPEED_KEYS = ('home', 'observe', 'approach', 'lift', 'transfer',
                   'release', 'retreat')


def load_yaml(path: Path, label: str):
    path = path.resolve()
    try:
        value = yaml.safe_load(path.read_text(encoding='utf-8'))
    except (OSError, yaml.YAMLError) as error:
        raise ValueError(f'{label} YAML 无法读取：{path}') from error
    if not isinstance(value, dict) or value.get('schema_version') != 1:
        raise ValueError(f'{label} YAML schema_version 必须为 1')
    return value, path


def aliases(rows, kind):
    result = {}
    if not isinstance(rows, dict) or not rows:
        raise ValueError(f'{kind} YAML 不能为空')
    for canonical, profile in rows.items():
        if not isinstance(canonical, str) or not canonical or not isinstance(profile, dict):
            raise ValueError(f'{kind} YAML 包含无效条目')
        names = [canonical, *(profile.get('aliases') or [])]
        for name in names:
            if not isinstance(name, str) or not name.strip():
                raise ValueError(f'{kind} {canonical} 包含无效别名')
            key = name.strip().lower()
            if key in result and result[key] != canonical:
                raise ValueError(f'{kind}别名重复：{name}')
            result[key] = canonical
    return result


def resolve(name, index, kind):
    key = name.strip().lower()
    if key not in index:
        choices = '、'.join(sorted(set(index.values())))
        raise ValueError(f'未配置{kind} {name!r}；可用：{choices}')
    return index[key]


def joint_deg(value, label, *, required=True):
    if value is None:
        if required:
            raise ValueError(f'{label}未标定')
        return None
    if isinstance(value, dict):
        value = value.get('joint_deg')
    if (not isinstance(value, list) or len(value) != 6
            or any(isinstance(x, bool) or not isinstance(x, (int, float))
                   or not math.isfinite(x) for x in value)):
        raise ValueError(f'{label}.joint_deg 必须是 6 个有限角度值')
    return [float(x) for x in value]


def resolve_path(base: Path, raw, label):
    if not isinstance(raw, str) or not raw:
        raise ValueError(f'{label}未配置')
    path = Path(raw)
    if not path.is_absolute():
        path = (base.parent / path).resolve()
    if not path.is_file():
        raise ValueError(f'{label}不存在：{path}')
    return path


def motion_speeds(value, adapter, label):
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ValueError(f'{label} 必须是对象')
    allowed = set(GBAG_SPEED_KEYS if adapter == 'gbag3' else ('home', 'pick'))
    unknown = sorted(set(value) - allowed)
    missing = sorted(allowed - set(value))
    if unknown:
        raise ValueError(f'{label} 包含未知阶段：{"、".join(unknown)}')
    if missing:
        raise ValueError(f'{label} 缺少阶段：{"、".join(missing)}')
    for key, speed in value.items():
        if isinstance(speed, bool) or not isinstance(speed, int) or not 1 <= speed <= 30:
            raise ValueError(f'{label}.{key} 必须是 1–30 的整数百分比')
    if adapter == 'bottle' and value['pick'] > 18:
        raise ValueError(f'{label}.pick 当前饮料瓶适配器限于 1–18%')
    return copy.deepcopy(value)


def resolve_task(source_name, destination_name, object_name,
                 locations_path=DEFAULT_LOCATIONS, objects_path=DEFAULT_OBJECTS):
    locations_doc, locations_path = load_yaml(Path(locations_path), '位置')
    objects_doc, objects_path = load_yaml(Path(objects_path), '物品')
    locations = locations_doc.get('locations')
    objects = objects_doc.get('objects')
    location_index = aliases(locations, '位置')
    object_index = aliases(objects, '物品')
    source = resolve(source_name, location_index, '来源位置')
    destination = resolve(destination_name, location_index, '目标位置')
    object_type = resolve(object_name, object_index, '物品')
    if source == destination:
        raise ValueError('来源位置与目标位置不能相同')
    source_profile = locations[source]
    destination_profile = locations[destination]
    object_profile = objects[object_type]
    cycle = copy.deepcopy(object_profile.get('cycle') or {})
    if not isinstance(cycle, dict):
        raise ValueError(f'{object_type}.cycle 必须是对象')
    if type(cycle.get('auto_enable_arm', False)) is not bool:
        raise ValueError(f'{object_type}.cycle.auto_enable_arm 必须为布尔值')
    object_observations = source_profile.get('observations') or {}
    if not isinstance(object_observations, dict):
        raise ValueError(f'{source}.observations 必须是对象')
    observation_profile = object_observations.get(object_type)
    if observation_profile is None:
        if object_type != 'takeout_bag':
            raise ValueError(f'{source}.observations.{object_type}未标定')
        observation_profile = source_profile.get('observe')
        observation_label = f'{source}.observe'
    else:
        observation_label = f'{source}.observations.{object_type}'
    observe = joint_deg(observation_profile, observation_label)
    pickup_support_surface = source_profile.get('pickup_support_surface')
    if pickup_support_surface not in (None, 'table'):
        raise ValueError(f'{source}.pickup_support_surface 只支持 table')
    placements = destination_profile.get('placements') or {}
    placement = placements.get(object_type)
    if not isinstance(placement, dict):
        raise ValueError(f'{destination}.placements.{object_type} 尚未标定')
    release = joint_deg(placement.get('release'),
                        f'{destination}.placements.{object_type}.release')
    approach = joint_deg(placement.get('approach'),
                         f'{destination}.placements.{object_type}.approach', required=False)
    retreat = joint_deg(placement.get('retreat'),
                        f'{destination}.placements.{object_type}.retreat', required=False)
    placement_overrides = copy.deepcopy(placement.get('adapter_overrides') or {})
    table_return_overrides = placement_overrides.get('table_return') or {}
    release_policy = (table_return_overrides.get('release_joint_policy')
                      if isinstance(table_return_overrides, dict) else None)
    mode = object_profile.get('mode')
    if isinstance(mode, bool) or not isinstance(mode, int) or mode < 1:
        raise ValueError(f'{object_type}.mode 必须是正整数')
    adapter = object_profile.get('adapter')
    if adapter not in ('gbag3', 'bottle'):
        raise ValueError(f'{object_type}.adapter 不受支持：{adapter!r}')
    speeds = motion_speeds(object_profile.get('motion_speeds_percent'), adapter,
                           f'{object_type}.motion_speeds_percent')
    base_config = resolve_path(objects_path, object_profile.get('base_task_config'),
                               f'{object_type}.base_task_config')
    return {
        'schema_version': 1,
        'source': source,
        'destination': destination,
        'object_type': object_type,
        'mode': mode,
        'adapter': adapter,
        'perception': object_profile.get('perception'),
        'motion_speeds_percent': speeds,
        'observe_joint_deg': observe,
        'pickup_support_surface': pickup_support_surface,
        'release_joint_deg': release,
        'approach_joint_deg': approach,
        'retreat_joint_deg': retreat,
        'pose_sources': {
            'observe': ('calibrated_object_specific'
                        if object_type in object_observations else 'calibrated'),
            'release': ('calibrated_seed_live_adjusted'
                        if release_policy == 'calibrated_seed_live_geometry'
                        else 'calibrated'),
            'approach': 'calibrated' if approach is not None else 'dynamic',
            'retreat': 'calibrated' if retreat is not None else 'dynamic_reuse_approach',
        },
        'placement_overrides': placement_overrides,
        'cycle': cycle,
        'base_task_config': base_config,
        'locations_yaml': locations_path,
        'objects_yaml': objects_path,
    }


def dump_json(path: Path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def build_gbag3_files(task, directory: Path):
    base = json.loads(task['base_task_config'].read_text(encoding='utf-8'))
    base['observe_joint_rad'] = [math.radians(value) for value in task['observe_joint_deg']]
    if task.get('pickup_support_surface') is None:
        base.pop('pickup_support_surface', None)
    else:
        base['pickup_support_surface'] = task['pickup_support_surface']
    table_return = copy.deepcopy(base.get('table_return') or {})
    overrides = task['placement_overrides'].get('table_return') or {}
    if not isinstance(overrides, dict):
        raise ValueError('adapter_overrides.table_return 必须是对象')
    table_return.update(copy.deepcopy(overrides))
    table_return['release_joint_deg'] = task['release_joint_deg']
    for key in ('approach', 'retreat'):
        value = task[key + '_joint_deg']
        table_return[key + '_joint_deg'] = value
    base['table_return'] = table_return
    speeds = task.get('motion_speeds_percent') or {}
    for stage in ('observe', 'approach', 'lift', 'transfer', 'release', 'retreat'):
        if stage in speeds:
            base[stage + '_speed_percent'] = speeds[stage]
    task_config = directory / 'effective_task_config.json'
    dump_json(task_config, base)
    cycle = task['cycle']
    tool_config = {
        'schema_version': 1,
        'planning_timeout_s': float(cycle.get('planning_timeout_s', 120)),
        'no_planning_timeout': bool(cycle.get('no_planning_timeout', False)),
        'experimental_handle_base_contact': bool(
            cycle.get('experimental_handle_base_contact', False)),
        'task_config': str(task_config),
        'headless': bool(cycle.get('headless', True)),
        'home_speed_percent': int(speeds.get('home', 9)),
        'auto_enable_arm': cycle.get('auto_enable_arm', False),
    }
    tool_path = directory / 'effective_cycle_config.json'
    dump_json(tool_path, tool_config)
    return task_config, tool_path


def build_bottle_files(task, directory: Path):
    base=json.loads(task['base_task_config'].read_text(encoding='utf-8'))
    base['observe_joint_deg']=task['observe_joint_deg']
    base['placement']={
        'release_joint_deg':task['release_joint_deg'],
        'approach_joint_deg':task['approach_joint_deg'],
        'retreat_joint_deg':task['retreat_joint_deg'],
    }
    overrides=task['placement_overrides'].get('bottle') or {}
    if not isinstance(overrides,dict):
        raise ValueError('adapter_overrides.bottle 必须是对象')
    base['placement'].update(copy.deepcopy(overrides))
    task_config=directory/'effective_task_config.json';dump_json(task_config,base)
    cycle=task['cycle']
    runner_config=directory/'effective_cycle_config.json'
    dump_json(runner_config,{
        'schema_version':1,'task_config':str(task_config),
        'planning_timeout_s':float(cycle.get('planning_timeout_s',120)),
        'headless':bool(cycle.get('headless',True)),
        'auto_enable_arm':cycle.get('auto_enable_arm',False),
        'record_act_approach':cycle.get('record_act_approach',False),
    })
    return task_config,runner_config


def build_effective(task, directory: Path):
    if task['adapter'] == 'gbag3':
        task_config, runner_config = build_gbag3_files(task, directory)
        command = [str(GBAG_CYCLE), '--config', str(runner_config)]
    else:
        task_config,runner_config=build_bottle_files(task,directory)
        command=[str(VENV_PYTHON),str(BOTTLE_CYCLE),
                 '--config',str(runner_config)]
    report = {
        **{key: value for key, value in task.items()
           if key not in ('base_task_config', 'locations_yaml', 'objects_yaml')},
        'base_task_config': str(task['base_task_config']),
        'locations_yaml': str(task['locations_yaml']),
        'objects_yaml': str(task['objects_yaml']),
        'effective_task_config': str(task_config),
        'runner_config': str(runner_config),
        'runner_command': command,
    }
    dump_json(directory / 'resolved_task.json', report)
    return report, command


def run_command(command, execute):
    full = [*command, '--execute' if execute else '--check']
    process = subprocess.Popen(full, cwd=PROJECT_ROOT, text=True,
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               env={**os.environ, 'PYTHONUNBUFFERED': '1'})
    assert process.stdout is not None
    for line in process.stdout:
        print(line, end='', flush=True)
    return process.wait()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source')
    parser.add_argument('destination')
    parser.add_argument('object_type')
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--check', action='store_true', help='解析 YAML 并离线检查，不运动')
    mode.add_argument('--execute', action='store_true', help='执行完整回零、抓取、放置、撤离和回零')
    parser.add_argument('--locations', type=Path, default=DEFAULT_LOCATIONS)
    parser.add_argument('--objects', type=Path, default=DEFAULT_OBJECTS)
    parser.add_argument('--record-act-approach',action='store_true',
                        help='仅水瓶执行：采集正常接近段用于本机 ACT 训练')
    args = parser.parse_args(argv)
    task = resolve_task(args.source, args.destination, args.object_type,
                        args.locations, args.objects)
    if args.record_act_approach:
        if not args.execute or task['adapter']!='bottle':
            parser.error('--record-act-approach 仅适用于 bottle --execute')
        task['cycle']={**task['cycle'],'record_act_approach':True}
    if args.execute:
        root = PROJECT_ROOT / 'results' / 'pick_and_place'
        root.mkdir(parents=True, exist_ok=True)
        from datetime import datetime
        directory = root / (datetime.now().strftime('%Y%m%d_%H%M%S') + '_' +
                            task['source'] + '_' + task['destination'] + '_' +
                            task['object_type'])
        directory.mkdir()
        report, command = build_effective(task, directory)
        print('通用 pick_and_place 日志目录:', directory, flush=True)
        print(json.dumps({'status': 'resolved', **report}, ensure_ascii=False), flush=True)
        return run_command(command, True)
    runtime = PROJECT_ROOT / 'runtime'
    runtime.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='pick_and_place_check_', dir=runtime) as temporary:
        report, command = build_effective(task, Path(temporary))
        print(json.dumps({'status': 'resolved', 'motion_commanded': False, **report},
                         ensure_ascii=False, indent=2), flush=True)
        return run_command(command, False)


if __name__ == '__main__':
    raise SystemExit(main())
