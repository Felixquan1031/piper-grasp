"""Reproducible compute benchmark and historical timing audit; never opens CAN."""
import hashlib
import json
import time
from collections import Counter,defaultdict
from pathlib import Path

import numpy as np

from grasp_ipc import ROOT,write_json
from plan_bottle_approach import Scene,load_robot_assets
from bottle_preview import BottlePreview
import guarded_can_approach as guard


def main():
    output=ROOT/'results/optimization_20260911';output.mkdir(parents=True,exist_ok=True)
    source=ROOT/'results/desktop_grasp/20260911_212738_e5ff1e6f/events.jsonl'
    events=[json.loads(line) for line in source.read_text().splitlines()]
    seconds=defaultdict(float);counts=Counter(e['phase'] for e in events)
    for a,b in zip(events,events[1:]):seconds[a['phase']]+=b['time']-a['time']
    with np.load(ROOT/'assets/grasp/reference.npz') as z:f={k:z[k].copy() for k in z.files}
    q=f['joint_deg'];cold=[];warm=[];expected=None
    for _ in range(3):
        load_robot_assets.cache_clear();start=time.perf_counter();scene=Scene(guard.CAL,[.435,.02,.025]);result=scene.check(q)
        cold.append(time.perf_counter()-start)
        if expected is not None:assert result==expected
        expected=result
    for _ in range(15):
        start=time.perf_counter();scene=Scene(guard.CAL,[.435,.02,.025]);assert scene.check(q)==expected;warm.append(time.perf_counter()-start)
    preview=BottlePreview().analyze(f,output/'bottle_preview')
    source_files=['scripts/grasp_engine.py','scripts/grasp_timing.py','scripts/grasp_camera.py','scripts/plan_bottle_approach.py',
                  'scripts/bottle_perception.py','scripts/bottle_planning.py','scripts/bottle_preview.py','ui/grasp_desktop.py']
    captures=2+1+counts['step_verified']+counts['closing']+3
    report={'time':time.time(),'hardware_connected_or_commanded':False,
            'historical_run':str(source.parent),'historical_elapsed_s':events[-1]['time']-events[0]['time'],
            'event_interval_seconds':dict(seconds),'event_counts':dict(counts),
            'event_intervals_include_waiting_and_processing':True,
            'collision_cold_median_ms':float(np.median(cold)*1000),'collision_warm_median_ms':float(np.median(warm)*1000),
            'collision_speedup':float(np.median(cold)/np.median(warm)),
            'collision_results_unchanged':True,'bottle_replay_timings_s':preview['timings_s'],
            'bottle_measurements':preview['objects'],'bottle_plans':[{'status':p['status'],'candidate_count':p['candidate_count'],'executable':p['executable']} for p in preview['plans']],
            'wait_budget_comparison':{'estimated_capture_count':captures,'old_fixed_sample_wait_s':captures*3.,
                                     'new_minimum_sample_wait_s':captures*.75,'removed_fixed_postmove_wait_s':(counts['step_verified']+1)*1.5,
                                     'note':'条件良好时的等待预算对比；不含计算、运动、异常等待，不是新实机耗时'},
            'hardware_timing_validation_pending':True,'new_bottle_and_place_execution_enabled':False,
            'source_sha256':{n:hashlib.sha256((ROOT/n).read_bytes()).hexdigest() for n in source_files}}
    write_json(output/'benchmark.json',report)
    print(json.dumps({k:report[k] for k in ['historical_elapsed_s','collision_cold_median_ms','collision_warm_median_ms','collision_speedup','bottle_replay_timings_s','bottle_plans','wait_budget_comparison']},ensure_ascii=False,indent=2))


if __name__=='__main__':main()
