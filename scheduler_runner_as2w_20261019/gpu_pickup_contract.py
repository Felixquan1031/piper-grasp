"""Read-only description of the existing project GPU entry points."""
import ast
import hashlib
from pathlib import Path

BACKEND='graspgenx_curobo'
GPU_FLAGS={
    'grasp_bottle':('--grasp-generator','graspgenx','--motion-planner','curobo',
        '--gpu-geometry','--gpu-observation','--gpu-collision','--persistent-workers','--persistent-camera',
        '--approach-speed-factor','1.0','--gripper-close-mode','fast'),
    'grasp_bag':('--gpu-observation','--gpu-collision','--persistent-workers','--persistent-camera',
        '--observe-duration','2','--approach-duration','7',
        '--approach-speed-factor','1.0','--gripper-close-mode','fast'),
}


def describe(project,action):
    if action not in GPU_FLAGS:raise ValueError('GPU 取餐仅支持瓶子和袋子')
    folder=Path(project)/'examples/piper_samples'
    entry=folder/('bottle_pick.py' if action=='grasp_bottle' else 'bag_graspgenx_pick.py')
    common=folder/('bottle_pick.py' if action=='grasp_bottle' else 'bag_pick.py')
    sources={path.name:path.read_text(encoding='utf8') for path in {entry,common}}
    trees={name:ast.parse(source,filename=name) for name,source in sources.items()}
    functions={name:{n.name for n in ast.walk(tree) if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef))}
               for name,tree in trees.items()}
    if 'main' not in functions[entry.name]:raise ValueError('GPU 抓取入口未提供 main')
    required={'execute_grasp','transfer_behind_and_release'} if action=='grasp_bottle' else {'finish_after_close','finish_fixed_waypoints'}
    if not required<=functions[common.name]:raise ValueError('GPU 抓取的等待衔接接口已变化')
    flags=[flag for flag in GPU_FLAGS[action] if flag.startswith('--')]
    if any(repr(flag) not in sources[entry.name] and '"'+flag+'"' not in sources[entry.name] for flag in flags):
        raise ValueError('GPU 抓取入口缺少所需命令行接口')
    return dict(backend=BACKEND,entry=str(entry),original_grasp=str(common),flags=list(GPU_FLAGS[action]),
        wait_boundary='fixed_transfer_and_release' if action=='grasp_bottle' else 'finish_fixed_waypoints',
        source_sha256={name:hashlib.sha256(source.encode()).hexdigest() for name,source in sources.items()},
        original_sources_modified=False)


def preflight(project):
    entries={};errors=[]
    for action in GPU_FLAGS:
        try:entries[action]=describe(project,action)
        except (OSError,ValueError,SyntaxError) as exc:errors.append(str(exc))
    scripts=Path(project)/'scripts'
    required=('graspgenx_bridge.py','graspgenx_worker.py','curobo_bridge.py','curobo_worker.py',
              'bag_graspgenx_bridge.py','bag_curobo_worker.py')
    missing=[name for name in required if not (scripts/name).is_file()]
    if missing:errors.append('GPU 模块缺失：'+', '.join(missing))
    return dict(ready=not errors,entries=entries,errors=errors)
