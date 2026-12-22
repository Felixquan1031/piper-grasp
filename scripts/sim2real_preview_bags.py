#!/usr/bin/env python3
"""Render a saved native USD stage; optional separate GUI, no robot I/O or controller."""
from pathlib import Path
import argparse,json,sys
p=argparse.ArgumentParser();p.add_argument('--stage',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--camera',default='/World/MeasuredCamera');p.add_argument('--gui',action='store_true');p.add_argument('--keep-open',action='store_true');p.add_argument('--watch-assets',action='store_true');a=p.parse_args();a.stage=a.stage.resolve();a.output=a.output.resolve();sys.argv=sys.argv[:1]
from isaacsim import SimulationApp
app=SimulationApp({'headless':not a.gui,'width':1280,'height':800,'renderer':'RaytracedLighting','anti_aliasing':0})
try:
 import omni.usd
 import numpy as np
 from PIL import Image
 from pxr import UsdGeom
 from isaacsim.sensors.camera import Camera
 ctx=omni.usd.get_context();ctx.open_stage(str(a.stage))
 for _ in range(25):app.update()
 stage=ctx.get_stage();cam=Camera(prim_path=a.camera,resolution=(848,530),frequency=30);cam.initialize()
 from omni.kit.viewport.utility import get_active_viewport
 vp=get_active_viewport()
 if vp:vp.camera_path=a.camera
 for _ in range(50):app.update()
 import omni.replicator.core as rep
 rep.orchestrator.step(rt_subframes=8,delta_time=0.0,pause_timeline=True)
 for _ in range(8):app.update()
 rgb=cam.get_rgba();assert rgb is not None and rgb.shape[:2]==(530,848),str(np.shape(rgb));Image.fromarray(rgb[:,:,:3].astype('uint8')).save(a.output)
 result={'stage':str(a.stage),'camera':a.camera,'native_isaac_render':str(a.output),'gui':a.gui,'stage_loaded':True,'physics_running':False,'real_robot_commands':False}
 a.output.with_suffix('.json').write_text(json.dumps(result,indent=2));print('BAG_PREVIEW '+json.dumps(result),flush=True)
 if a.keep_open:
  import time
  from pxr import Sdf
  assetdir=a.stage.parent/'assets';watched={str(p):p.stat().st_mtime_ns for p in assetdir.glob('*.usda')};lastcheck=0.
  while app.is_running():
   app.update()
   if a.watch_assets and time.monotonic()-lastcheck>1.:
    lastcheck=time.monotonic();changed=False
    for path,stamp in list(watched.items()):
     newstamp=Path(path).stat().st_mtime_ns
     if newstamp!=stamp:
      layer=Sdf.Layer.Find(path)
      if layer:layer.Reload()
      watched[path]=newstamp;changed=True
    if changed:
     for _ in range(10):app.update()
     rep.orchestrator.step(rt_subframes=8,delta_time=0.,pause_timeline=True)
     rgb=cam.get_rgba();Image.fromarray(rgb[:,:,:3].astype('uint8')).save(a.output)
     print('BAG_ASSET_RELOADED',flush=True)
except Exception as exc:
 import traceback;traceback.print_exc();a.output.with_suffix('.failure.json').write_text(json.dumps({'error':str(exc)}))
finally:app.close()
