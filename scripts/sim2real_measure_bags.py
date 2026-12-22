#!/usr/bin/env python3
"""Constrain bag geometry with ruler data, RGB-D table plane and observed pixel contours.
Does not import robot drivers. Source measurements and estimates remain distinct.
"""
from pathlib import Path
import argparse,json
import numpy as np
import cv2
FRONT_TOP={'KFC':[[357,81],[486,79]],'GOODME':[[526,83],[645,83]],'CHAGEE':[[331,282],[476,283]],'FUFU':[[565,251],[770,251]]}
FOOT={'KFC':([484,224],'right'),'GOODME':([566.5,228.5],'center'),'CHAGEE':([359,463],'left'),'FUFU':([639,424],'center')}
HANDLES={'KFC':(355,12,486,79),'GOODME':(525,16,635,84),'CHAGEE':(328,215,478,282),'FUFU':(563,112,774,251)}
GUSSET={'KFC':.225,'GOODME':.150,'CHAGEE':.090,'FUFU':.148}
STRAPS={'KFC':(.025,.100,.014),'GOODME':(.025,.095,.014),'CHAGEE':(.025,.075,.012),'FUFU':(.025,.105,.025)}
COLORS={'KFC':[.90,.89,.82],'GOODME':[.47,.33,.18],'CHAGEE':[.015,.025,.045],'FUFU':[.57,.44,.27]}
FUFU_HANDLE_PIXELS=[[632,244],[641,225],[657,204],[665,184],[676,165],[692,146],[713,131],[737,128],[746,145],[742,164],[736,183],[729,202],[721,224],[714,244]]
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);a=p.parse_args();root=a.root
 f=np.load(root/'clear_fused.npz');P=f['points_table'];valid=f['stable'];T=f['T_camera_table'];K=f['camera_matrix'];masks=np.load(root/'clear_masks.npz');planes=json.loads((root/'plane_probes.json').read_text());rulers=json.loads((root/'ruler_measurements.json').read_text());image=cv2.imread(str(root/'capture_clear/color.png'));camorg=-T[:3,3]@T[:3,:3]
 def rays(uv):return np.c_[np.atleast_2d(uv),np.ones(len(np.atleast_2d(uv)))]@np.linalg.inv(K).T@T[:3,:3]
 def onheight(uv,z):
  rr=rays(uv);return camorg+rr*((z-camorg[2])/rr[:,2])[:,None]
 measured={'units':{'length':'m','mass':'kg','angle':'rad'},'camera_matrix':K.tolist(),'T_camera_table_raw':T.tolist(),'objects':[],
  'geometry_status':'Ruler constraints where supplied; RGB-D/contour estimates elsewhere; empty-bag shape depends on handling.',
  'physics_status':'UNIDENTIFIED: mass, friction, tensile/bending stiffness and seam strength.',
  'table_fit':json.loads((root/'clear_table.json').read_text()),'source_capture':'capture_clear','ruler_measurements':rulers,'robot_commands_sent':False}
 for name in ['KFC','GOODME','CHAGEE','FUFU']:
  e=planes[name];ru=rulers.get(name,{});n=np.array(e['front_plane_table_normal']);off=e['front_plane_offset_m'];ex=np.cross([0,0,1.],n);ex/=np.linalg.norm(ex);ex*=np.sign(ex[0]);ey=np.cross([0,0,1.],ex);R=np.stack([ex,ey,[0,0,1]],1)
  rr=rays(FRONT_TOP[name]);top=camorg+rr*(-(camorg@n+off)/(rr@n))[:,None];cameraW=float(abs((top[1]-top[0])@ex));cameraH=float(top[:,2].mean());W=ru.get('body_width_m',round(cameraW,3));H=ru.get('body_height_m',round(cameraH,3))
  if 'body_height_m' in ru:top=onheight(FRONT_TOP[name],H)
  footuv,kind=FOOT[name];foot=onheight(footuv,0)[0]
  if kind=='left':foot+=ex*W/2
  if kind=='right':foot-=ex*W/2
  delta=top.mean(0)-foot;shift=float(delta@ey);shear=float(delta@ex);width,span,mouth=STRAPS[name];width=ru.get('strap_width_m',width);D=ru.get('body_base_depth_m',max(GUSSET[name],shift+mouth+.008));origin=foot+ey*D/2
  a0,b0,c0,d0=HANDLES[name];roi=np.zeros(valid.shape,bool);roi[b0:d0,a0:c0]=1;hp=P[roi&masks[name]&valid];hp=hp[(hp[:,2]>H+.01)&(hp[:,2]<.5)];q=np.percentile(hp[:,2],98);peak=hp[hp[:,2]>q-.012];Htotal=round(float(np.median(peak[:,2])),3)
  if 'handle_rise_m' in ru:Htotal=H+ru['handle_rise_m']
  ppeak=(np.median(peak,axis=0)-origin)@R;control=None
  if name=='FUFU':
   samples=[]
   for u,v in FUFU_HANDLE_PIXELS:
    ok=valid[v-3:v+4,u-3:u+4]&masks[name][v-3:v+4,u-3:u+4];pts=P[v-3:v+4,u-3:u+4][ok]
    if len(pts)>=15:samples.append(np.median(pts,0))
   control=(np.array(samples)-origin)@R
   if len(control)>=8:
    span=float(control[-1,0]-control[0,0]);basez=(control[0,2]+control[-1,2])/2;control[:,2]=H+(control[:,2]-basez)/(control[:,2].max()-basez)*(Htotal-H-width/2);control[0,2]=control[-1,2]=H
    ppeak=control[np.argmax(control[:,2])].copy()
  handles=[]
  for side,yoff in [('front',0),('back',mouth)]:
   cy=-D/2+shift+yoff;anchorcx=shear;apexy=float(ppeak[1]+(yoff-mouth/2));center=[float(ppeak[0]),apexy,Htotal-width/2]
   h={'name':side,'anchor_span_m':span,'anchor_center_x_m':anchorcx,'strap_width_m':width,'strap_width_source':'user ruler: approximately 2.5 cm','strap_thickness_m':.001,'strap_thickness_status':'UNMEASURED numerical contact thickness',
     'anchor_y_m':cy,'anchor_z_m':H-.045,'rim_z_m':H,'outer_top_z_m':Htotal,'apex_y_m':apexy,'apex_x_m':float(ppeak[0]),'grasp_center_local_m':center,
     'inner_width_m':span-width,'inner_height_m':max(.005,Htotal-H-width),'opening_status':'open ribbon geometry; check local mesh when selecting finger insertion'}
   if name=='FUFU' and control is not None:
    ctrl=control.copy();ss=np.r_[0,np.cumsum(np.linalg.norm(np.diff(ctrl,axis=0),axis=1))];ss/=ss[-1];weight=np.sin(np.pi*ss);anchorcx=float((ctrl[0,0]+ctrl[-1,0])/2);anchorcorrection=cy-(ctrl[0,1]+ctrl[-1,1])/2;ctrl[:,1]+=anchorcorrection*(1-weight)+(-.003 if side=='front' else .003)*weight;ctrl[0,1]=ctrl[-1,1]=cy
    h['anchor_center_x_m']=anchorcx;h['centerline_local_m']=ctrl.tolist();apex=ctrl[np.argmax(ctrl[:,2])];h['apex_x_m'],h['apex_y_m']=map(float,apex[:2]);h['grasp_center_local_m']=apex.tolist();h['twist_profile_s_deg']=[[0,0],[.15,60],[.32,65],[.45,15],[.5,0],[.65,0],[.85,10],[1,0]];h['twist_status']='projected contour constrains provisional twist; side close-up still needed';h['centerline_source']='opaque RGB-D median samples along observed loop, normalized to ruler 135 mm exposed height; occluded loop inferred'
   handles.append(h)
  tf=np.eye(4);tf[:3,:3]=R;tf[:3,3]=origin
  budgets={'body_width':5 if 'body_width_m' in ru else 15,'body_height':5 if 'body_height_m' in ru else 20,'base_depth':5 if 'body_base_depth_m' in ru else 35,'total_height':10 if 'handle_rise_m' in ru else 15,'strap_width':3,'position_xy':15}
  obj={'id':name,'category':'takeout_bag','grasp_part':'handle_material','body_width_m':W,'body_height_m':H,'body_base_depth_m':D,'body_top_gap_m':mouth,'front_panel_top_shift_m':shift,'body_top_shift_x_m':shear,'total_height_m':Htotal,'T_table_object':tf.tolist(),'bottom_center_table_raw_m':origin.tolist(),'yaw_rad':float(np.arctan2(ex[1],ex[0])),'handles':handles,'base_color_srgb':COLORS[name],'front_quad_px':e['front_quad_px'],'floor_contact_pixel':footuv,
    'depth_stable_fraction':float(valid[masks[name]].mean()),'front_plane_rms_mm':e['front_plane_rms_mm'],'front_plane_inlier_fraction':e['front_plane_inlier_fraction'],
    'body_width_source':'user ruler' if 'body_width_m' in ru else 'RGB-D panel-plane / contour estimate','body_height_source':'user ruler' if 'body_height_m' in ru else 'RGB-D panel-plane / table estimate','base_depth_source':'user ruler' if 'body_base_depth_m' in ru else 'incomplete side RGB-D + photo topology construction estimate','pose_source':'visible floor-contact pixel rays intersect measured table; top rim at ruler-constrained height where available','handle_source':'user ruler width; FUFU exposed height 135 mm; RGB-D centerline and inferred second loop','unvalidated_error_budgets_mm':budgets,'camera_body_width_before_ruler_m':cameraW,'camera_body_height_before_ruler_m':cameraH,'contents_status':'user confirmed all four empty','mass_kg':None,'friction':None,'stretch_stiffness':None,'bend_stiffness':None,'dynamics_placeholder':{'mass_kg':.08,'static_friction':.8,'dynamic_friction':.6,'restitution':0.0},'real_physics_validated':False,'occlusions':['back face and second loop partly hidden']}
  obj['exposed_handle_height_m']=Htotal-H
  obj['handle_height_source']='user ruler' if 'handle_rise_m' in ru else 'RGB-D height envelope estimate, not ruler validated'
  obj['total_height_source']='ruler body height plus ruler exposed handle height' if 'handle_rise_m' in ru and 'body_height_m' in ru else 'partly camera estimated'
  measured['objects'].append(obj);cv2.putText(image,f'{name} {W*1000:.0f} x {H*1000:.0f} mm',(max(4,a0-15),min(525,d0+10)),cv2.FONT_HERSHEY_SIMPLEX,.42,(0,255,255),1)
 anchor=np.array(measured['objects'][2]['bottom_center_table_raw_m']);newT=T.copy();newT[:3,3]+=T[:3,:3]@anchor;measured['T_camera_table']=newT.tolist();measured['T_table_camera']=np.linalg.inv(newT).tolist();measured['coordinate_frame']='table plane, CHAGEE base center origin, x camera-right projected on table, y away, z up'
 for o in measured['objects']:
  tr=np.array(o['T_table_object']);tr[:3,3]-=anchor;o['T_table_object']=tr.tolist();o['bottom_center_table_m']=tr[:3,3].tolist()
  for h in o['handles']:h['grasp_center_table_m']=(tr@np.r_[h['grasp_center_local_m'],1])[:3].tolist()
 (root/'bag_parameters.json').write_text(json.dumps(measured,ensure_ascii=False,indent=2));cv2.imwrite(str(root/'measurement_preview.png'),image)
 print(json.dumps([{k:o[k] for k in ['id','body_width_m','body_height_m','body_base_depth_m','total_height_m','front_panel_top_shift_m','body_top_shift_x_m']} for o in measured['objects']],indent=2))
if __name__=='__main__':main()
