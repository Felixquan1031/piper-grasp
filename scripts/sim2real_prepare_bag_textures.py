#!/usr/bin/env python3
"""Extract observed front-panel textures; crop strictly inside real bag surfaces."""
from pathlib import Path
import argparse,json
import cv2,numpy as np
p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args();r=a.root;out=r/'isaac_assets/textures';out.mkdir(parents=True,exist_ok=True);im=cv2.imread(str(r/'reference_1.jpg'))
quads={'KFC':[[142,355],[588,352],[594,836],[211,836]],'GOODME':[[670,366],[1049,363],[1025,819],[664,816]],'CHAGEE':[[104,1090],[443,1076],[482,1425],[228,1440]],'FUFU':[[765,879],[1279,850],[1268,1309],[820,1327]]}
for name,quad in quads.items():
 H=cv2.getPerspectiveTransform(np.float32(quad),np.float32([[0,0],[767,0],[767,1023],[0,1023]]));texture=cv2.warpPerspective(im,H,(768,1024),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE);cv2.imwrite(str(out/f'{name}_front.png'),texture)
(r/'source_texture_quads.json').write_text(json.dumps({'reference':'reference_1.jpg','front_panel_quad_px':quads,'status':'observed front photograph rectification; unobserved back and side use plain material; original lighting remains baked in'},indent=2))
