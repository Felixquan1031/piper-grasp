#!/usr/bin/env python3
"""Generate the local bag modeling workbench and plain-text engineering notes."""
from pathlib import Path
import argparse,json,shutil
p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args();root=a.root.resolve();out=root/'isaac_assets';e=out/'evidence';e.mkdir(exist_ok=True)
shutil.copy2(root/'capture_clear/color.png',e/'real_rgbd.png');shutil.copy2(root/'reference_1.jpg',e/'reference_front.jpg');shutil.copy2(root/'ruler_measurements.json',out/'ruler_measurements.json');shutil.copy2(root/'source_texture_quads.json',out/'source_texture_quads.json')
html='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>四袋实物建模 · Isaac Sim</title>
<style>*{box-sizing:border-box}body{margin:0;background:#10171d;color:#e3e9ed;font:15px/1.65 system-ui,sans-serif}main{max-width:1480px;margin:auto;padding:26px}h1{font-size:25px;margin:0}h2{font-size:19px;margin:0 0 12px}p{margin:8px 0 16px}a{color:#81cddd}.sub{color:#a7bac8}.grid{display:grid;grid-template-columns:1fr 1fr;gap:18px}.panel{padding:18px;background:#1b252d;border:1px solid #30414d;border-radius:12px;margin-top:18px}img{width:100%;display:block;object-fit:contain;border-radius:6px}.status{color:#8bdfba}.warn{color:#efc28a}table{width:100%;border-collapse:collapse;white-space:nowrap}th,td{text-align:left;padding:9px 10px;border-bottom:1px solid #34434c}th{color:#abc0cc;font-weight:500}.small{font-size:13px}.links{display:flex;gap:18px;flex-wrap:wrap}.badge{display:inline-block;padding:2px 9px;border:1px solid #59775e;border-radius:16px;color:#9de5bb;margin-right:8px}@media(max-width:900px){.grid{grid-template-columns:1fr}main{padding:14px}.scroll{overflow:auto}}details{margin:12px 0}code{color:#a5d9ec;overflow-wrap:anywhere}</style>
<main><h1>四个外卖袋 · 实物几何与 Isaac Sim</h1><p class="sub">KFC / goodme / CHAGEE / FUFU · 米制 USD · 空袋 · 提手实体夹取</p>
<div class="grid"><section class="panel"><h2>当前真实画面 <span id="liveStatus" class="small status">连接中</span></h2><img id="live" alt="Gemini 305g 实时 RGB-D"><p class="small sub">读相机；没有发送机械臂运动命令。测量采用保存的静止多帧采样，表格使用尺量约束。</p></section><section class="panel"><h2>当前几何模型 · Isaac 原生渲染</h2><a href="isaac_geometry_current.png" target="_blank"><img id="model" src="isaac_geometry_current.png" alt="Isaac 四袋模型"></a><p class="small sub">黑袋贴图只取真实袋面；FUFU 带宽 25 mm、露出高度 135 mm，扭转与隐蔽的第二根提手仍有形状估计。</p></section></div>
<section class="panel"><h2>尺寸基准 <span class="small sub">毫米；所有尺量值均为近似值</span></h2><div class="scroll"><table><thead><tr><th>袋子</th><th>正面宽</th><th>底面前后深</th><th>袋身高</th><th>含提手总高</th><th>带宽</th><th>露出高度</th></tr></thead><tbody id="sizes"></tbody></table></div><p id="sources" class="small sub"></p><p class="small sub">桌面、相机内参与相对位置来自 RGB-D；底面接触边缘投影到测得桌面。误差预算是工程估计，不是统计置信区间。带 * 的总高仍由相机估计，待尺量确认。薄膜厚度、背面、折痕和第二根提手的完整空间曲线还未全部测量。</p></section>
<div class="grid"><section class="panel"><h2>仿真检查</h2><div id="checks">等待当前版本验证</div><p class="small sub">测试夹指尺寸 35×8×22 mm，驱动每指最多 4 N；夹持、摩擦、重量均为试验设置。接触提升测试没有固定关节吸附，未测试 PiPER 整臂搬运。</p><div class="links small"><a href="isaac_rigid_lift.png" target="_blank">查看夹指提升</a><a href="isaac_rigid_validation.json">完整检查记录</a></div></section><section class="panel"><h2>柔性版 · 未通过实物一致性验收</h2><p class="warn">原生 GPU 布料可运行；静置约 2 秒会明显塌落，与真实空袋自立状态不同。当前刚度、质量、摩擦及数值厚度尚未标定，不能用其预测实物抓取成功率。</p><details><summary>查看柔性试验结果</summary><a href="isaac_cloth_after_2s.png" target="_blank"><img src="isaac_cloth_after_2s.png" alt="柔性版静置塌落结果"></a></details><a class="small" href="isaac_cloth_validation.json">柔性运行记录</a></section></div>
<section class="panel"><h2>使用文件</h2><div class="links"><a href="four_takeout_bags_isaac.zip" download>下载四袋资产包</a><a href="scene_rigid.usda">刚体接触场景</a><a href="scene_parameters.json">尺寸、位姿与来源 JSON</a><a href="grasp_frames_SIMULATION_ONLY.json">候选提手抓取坐标</a><a href="READ_ME_zh.txt">搭建说明</a></div><p class="small sub">资产包可直接在 Isaac Sim 5.1 中打开 scene_rigid.usda。LOCAL_PIPER_training.usda 和 LOCAL_PIPER_measured.usda 依赖此电脑原有 PiPER 工程，另存于当前输出目录；原工程文件保留。训练场景把一个袋子放到前方，其他袋子在桌面暂存，摆位不代表当前实物布局。</p><details><summary>当前工程中切换训练对象</summary><p class="small">打开 LOCAL_PIPER_training.usda，停止时间线，在 Script Editor 中加载 activate_training_bag.py，然后调用 <code>activate_training_bag('KFC')</code>、<code>activate_training_bag('GOODME')</code>、<code>activate_training_bag('CHAGEE')</code> 或 <code>activate_training_bag('FUFU')</code>。此操作只改变仿真物体摆位。候选 IK 未做碰撞或整臂接触验收。</p></details></section>
<section class="panel"><h2>测量原图</h2><div class="grid"><a href="evidence/real_rgbd.png" target="_blank"><img src="evidence/real_rgbd.png" alt="保存的标定 RGB-D 观察图"></a><a href="evidence/reference_front.jpg" target="_blank"><img style="max-height:440px" src="evidence/reference_front.jpg" alt="用户正面参考照片"></a></div><p class="small sub">正面纹理由用户照片透视展开，原照的阴影仍保留；背面和不可见侧面使用纯色材质，没有完整花纹扫描。</p></section></main>
<script>let liveBusy=false;async function live(){if(liveBusy)return;liveBusy=true;try{let s=await(await fetch('/camera-status',{cache:'no-store'})).json();let ok=s.age_s<1.5&&!s.error;document.querySelector('#liveStatus').textContent=ok?'实时 '+new Date(s.timestamp_s*1000).toLocaleTimeString('zh-CN',{timeZone:'Asia/Shanghai'}):'相机中断';document.querySelector('#live').style.visibility=ok?'visible':'hidden';if(ok)document.querySelector('#live').src='/live.jpg?t='+s.timestamp_s}catch(e){document.querySelector('#liveStatus').textContent='相机中断'}finally{liveBusy=false}}setInterval(live,200);live();async function update(){try{let s=await(await fetch('/bundle-status',{cache:'no-store'})).json();let d=s.parameters;let fmt=x=>(x*1000).toFixed(0);document.querySelector('#sizes').innerHTML=d.objects.map(o=>'<tr><td>'+o.id+'</td><td>'+fmt(o.body_width_m)+'</td><td>'+fmt(o.body_base_depth_m)+'</td><td>'+fmt(o.body_height_m)+'</td><td>'+fmt(o.total_height_m)+(o.handle_height_source==='user ruler'?'':'*')+'</td><td>'+fmt(o.handles[0].strap_width_m)+'</td><td>'+fmt(o.total_height_m-o.body_height_m)+'</td></tr>').join('');document.querySelector('#sources').textContent=d.objects.map(o=>o.id+'：'+(o.body_width_source==='user ruler'?'宽/高按尺量':'部分尺寸估计')+'，'+(o.base_depth_source==='user ruler'?'侧深按尺量':'侧深待尺量')).join('；');document.querySelector('#checks').innerHTML=s.rigid_current&&s.rigid.all_checks_passed?'<p class="status">当前版本：四袋加载、提手孔射线检查、带面碰撞、静置和接触提升均通过。</p>':'<p class="warn">几何已更新，当前版本验证进行中。</p>';document.querySelector('#model').src='isaac_geometry_current.png?t='+s.preview_mtime}catch(e){}}setInterval(update,3000);update();</script></html>'''
(out/'index.html').write_text(html)
notes='''四个外卖袋的 Isaac Sim 模型

1. 解压资产包，在 Isaac Sim 5.1 中 File > Open > scene_rigid.usda。
   长度单位为米，质量单位为千克，Z 轴向上。每袋为独立 USD 引用。
   袋体中空、无袋盖；两根提手由带状网格构成，碰撞体分段建立，孔洞保留。
2. scene_parameters.json 列出尺量与相机估计的来源、位姿、误差预算。
   25 mm 带宽来自尺量；FUFU 露出高度为 135 mm。以该 JSON 中的来源和当前值为准；其余提手露出高度有待最后确认。
   数值接触厚度 1 mm 未实测，袋口前后间距及局部扭转仍有估计。
3. 刚体版用于几何、相机、轨迹和接触管线调试；0.08 kg、摩擦 0.8/0.6 是试验值。
   测试夹指是独立的 35×8×22 mm 夹具，未测试 PiPER 整臂或实物抓取。
   验证记录中的提升量证明该代理形状支持接触夹取，不能代表 sim2real 成功率。
4. scene_cloth.usda 是 GPU 粒子布料试验版（安装的 Isaac 5.1 原生旧版 API）。
   参数未标定，静置后会塌落，与真实空袋自立不同，因此未通过实物一致性验收。
   不要把它当成材料数字孪生。还需空袋质量、弯曲/拉伸、摩擦、缝线连接试验。
5. LOCAL_PIPER_training.usda / LOCAL_PIPER_measured.usda 在本机输出目录中。
   它们依赖本机原有 PiPER 工程，未包含在可移植资产包中。
   training 为选定物体接近机械臂的训练摆位；measured 保留采样相对布局。
   activate_training_bag.py 只切换仿真物体，须先停止时间线，不会操作实物机械臂。
6. grasp_frames_SIMULATION_ONLY.json 是候选坐标，包含离线 IK 残差。
   仍需实时重定位、碰撞检查和接触验证；没有向实物控制器写入这些坐标。
7. 原始多帧 RGB-D、用户照片与生成脚本保留在本工作区 results/sim2real_bags_20261016。
   几何采用桌面平面与可见落桌边缘约束，未观察的背面花纹使用纯色。

技术参考：
https://docs.isaacsim.omniverse.nvidia.com/5.1.0/overview/release_notes.html
https://docs.omniverse.nvidia.com/kit/docs/omni_physics/108.0/dev_guide/particles/particles.html
'''
(out/'READ_ME_zh.txt').write_text(notes)
print('REPORT',out/'index.html')
