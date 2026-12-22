"""Independent Tk viewer. Reads frames; never opens camera/CAN or drives robot."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def request_stop(run,source):
    """Preserve the first request so closing later cannot rewrite its source."""
    run=Path(run)
    try:
        if json.loads((run/'view.json').read_text()).get('finished'):return False
    except (OSError,ValueError):pass
    request={'time':time.time(),'source':source,'pid':os.getpid()}
    try:
        with (run/'STOP').open('x') as stream:json.dump(request,stream,ensure_ascii=False)
    except FileExistsError:pass
    with (run/'stop_requests.jsonl').open('a') as stream:
        stream.write(json.dumps(request,ensure_ascii=False)+'\n')
    return True


def publish(run, message=None, **fields):
    from common import write_json
    path=Path(run)/'view.json'
    try:value=json.loads(path.read_text())
    except (OSError,ValueError):value={}
    value.update(fields,time=time.time())
    if message is not None:value['message']=message
    write_json(path,value)


class Viewer:
    def __init__(self,run,stop,enabled=True):
        self.run=Path(run);self.stop=stop;self.enabled=enabled;self.process=None;self.log=None
    def start(self):
        if not self.enabled:return
        if not os.environ.get('DISPLAY') and not os.environ.get('WAYLAND_DISPLAY'):
            raise RuntimeError('当前没有图形桌面；需要可视化请从桌面终端运行，纯终端可显式加 --no-view')
        publish(self.run,'正在启动相机',started=time.time(),finished=False)
        self.log=(self.run/'viewer.log').open('w')
        self.process=subprocess.Popen([sys.executable,str(Path(__file__).resolve()),'--run',str(self.run)],stdout=self.log,stderr=self.log)
        deadline=time.monotonic()+5
        while time.monotonic()<deadline:
            if (self.run/'viewer_ready.json').exists():return
            if self.process.poll() is not None:break
            time.sleep(.05)
        raise RuntimeError('相机可视化窗口未启动，请查看 viewer.log 或显式加 --no-view')
    def finish(self):
        if self.process is None:return
        publish(self.run,finished=True)
        print('动作流程已结束。相机窗口继续实时显示；关闭窗口或按 Q 结束程序。',flush=True)
        while self.process.poll() is None and not self.stop.is_set():time.sleep(.1)
        if self.process.poll() is None:
            self.process.terminate()
            try:self.process.wait(timeout=3)
            except subprocess.TimeoutExpired:self.process.kill();self.process.wait()
        if self.log:self.log.close()


def depth_image(depth):
    import numpy as np
    import cv2
    valid=np.isfinite(depth)&(depth>.05)&(depth<1.2)
    scaled=(np.clip((np.nan_to_num(depth)-.05)/1.15,0,1)*255).astype(np.uint8)
    image=cv2.applyColorMap(255-scaled,cv2.COLORMAP_TURBO);image[~valid]=0
    return image


def draw_detection(frame,objects,mask_path=None,measurement=None):
    import cv2
    import numpy as np
    image=frame.copy();masks={}
    if mask_path:
        try:
            with np.load(mask_path) as z:masks={k:z[k] for k in z.files}
        except (OSError,ValueError):pass
    for obj in objects:
        mask=masks.get(obj.get('mask_key'))
        if mask is not None and mask.shape==image.shape[:2]:
            image[mask]=(.7*image[mask]+.3*np.array([30,240,40])).astype(np.uint8)
        x0,y0,x1,y1=obj['bbox'];cv2.rectangle(image,(x0,y0),(x1,y1),(0,220,0),2)
        label=f"{obj.get('category','object')} {obj.get('score',0):.2f}"
        cv2.putText(image,label,(x0,max(18,y0-7)),cv2.FONT_HERSHEY_SIMPLEX,.48,(0,180,0),2)
    if measurement:
        for target in measurement.get('objects',[]):
            top=target.get('height_estimation',{})
            if top.get('rim_pixels'):
                rim=np.rint(top['rim_pixels']).astype(np.int32)
                cv2.polylines(image,[rim],False,(255,200,0),2)
            x0,y0,x1,y1=target['bbox']
            cv2.putText(image,f"D={target['radius_m']*2000:.1f} H={target['height_m']*1000:.1f} mm",
                        (max(0,x0-35),min(image.shape[0]-10,y1+20)),cv2.FONT_HERSHEY_SIMPLEX,.42,(0,160,0),1)
        for bad in measurement.get('rejected',[]):
            x0,y0,x1,y1=bad['bbox'];cv2.rectangle(image,(x0,y0),(x1,y1),(0,90,255),1)
    return image


def main():
    import tkinter as tk
    from tkinter import ttk,font
    import numpy as np
    from PIL import Image,ImageTk
    from common import ROOT,write_json
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True)
    p.add_argument('--replay',action='store_true',help='只显示历史图像，无相机/CAN连接')
    p.add_argument('--smoke-test',action='store_true');a=p.parse_args()
    if a.smoke_test and not a.replay:p.error('--smoke-test 仅限 --replay 历史回放')
    run=a.run.resolve();root=tk.Tk()
    task='外卖袋提手' if run.name.endswith('_gbag') else '水瓶'
    root.title(f'PiPER {task}测试 · 实时相机与检测结果')
    root.geometry('1240x810');root.minsize(1000,660)
    for name in ('TkDefaultFont','TkTextFont','TkMenuFont'):
        font.nametofont(name).configure(size=-16)
    ttk.Style(root).configure('TNotebook.Tab',font=('Sans',-16))
    status=tk.StringVar(value='等待相机数据');stage=tk.StringVar(value='')
    tk.Label(root,textvariable=status,anchor='w',font=('Sans',-18),wraplength=1180,justify='left').pack(fill='x',padx=12,pady=8)
    tk.Label(root,textvariable=stage,anchor='w',fg='#285d81',wraplength=1180,justify='left').pack(fill='x',padx=12)
    # Reserve controls before allocating the expanding image area, including
    # on desktops whose default UI font is unusually large.
    actions=ttk.Frame(root);actions.pack(side='bottom',fill='x',padx=12,pady=8)
    notebook=ttk.Notebook(root);notebook.pack(fill='both',expand=True,padx=10,pady=8)
    live=ttk.Frame(notebook);snapshot=ttk.Frame(notebook)
    notebook.add(live,text='实时彩色 + 深度');notebook.add(snapshot,text='本次识别快照（非实时）')
    live.columnconfigure((0,1),weight=1)
    rgb=tk.Label(live);dep=tk.Label(live);rgb.grid(row=0,column=0,padx=4,pady=10);dep.grid(row=0,column=1,padx=4,pady=10)
    tk.Label(live,text='彩色画面').grid(row=1,column=0);tk.Label(live,text='深度 0.05–1.20 m；近处暖色，远处冷色；黑色=未知',wraplength=550).grid(row=1,column=1)
    frozen=tk.Label(snapshot);frozen.pack(expand=True)
    def stop(source='stop_button'):
        if not a.replay:request_stop(run,source)
        stage.set('已请求停止动作，控制器将在检查点保持；窗口继续显示相机。')
    def close(source='close_button'):
        stop(source);root.destroy()
    ttk.Button(actions,text='停止动作（Esc）',command=stop).pack(side='left')
    ttk.Button(actions,text='关闭窗口（Q）',command=close).pack(side='right')
    tk.Label(actions,text='Esc 停止动作；Q 关闭画面和程序',anchor='w').pack(side='left',padx=12)
    root.bind('<Escape>',lambda _:stop('escape_key'))
    root.bind('q',lambda _:close('q_key'));root.bind('Q',lambda _:close('q_key'))
    root.protocol('WM_DELETE_WINDOW',lambda:close('window_close'))
    references={};last_snapshot=None;failure_shown=False
    def show(widget,array,key,width,max_height):
        h,w=array.shape[:2];scale=min(max(1,width)/w,max(1,max_height)/h)
        photo=ImageTk.PhotoImage(Image.fromarray(array[:,:,::-1]).resize((max(1,round(w*scale)),max(1,round(h*scale)))))
        references[key]=photo;widget.configure(image=photo)
    def tick():
        nonlocal last_snapshot,failure_shown
        try:state=json.loads((run/'view.json').read_text())
        except (OSError,ValueError):state={}
        stage.set(state.get('message','读取相机中…'))
        try:
            path=run/'observed.npz' if a.replay else ROOT/'runtime/grasp/latest_rgbd.npz'
            with np.load(path) as z:frame={k:z[k].copy() for k in ('color','depth','timestamp_s')}
            age=time.time()-float(frame['timestamp_s'])
            stale=age>.8 or float(frame['timestamp_s'])<state.get('started',0)-1
            status.set('历史回放（不连接硬件）' if a.replay else ('相机帧已过期，显示最后画面' if stale else f'实时 RGB-D · 帧龄 {age*1000:.0f} ms'))
            width=max(100,(notebook.winfo_width()-30)//2);height=max(100,notebook.winfo_height()-100)
            show(rgb,frame['color'],'rgb',width,height);show(dep,depth_image(frame['depth']),'depth',width,height)
        except (OSError,ValueError,KeyError):status.set('等待相机 RGB-D…')
        source=run/state.get('snapshot','observed.png')
        network_file=run/'network/network.json';measurement_file=run/'measurement.json'
        signature=tuple(x.stat().st_mtime_ns if x.exists() else 0 for x in (source,network_file,measurement_file))+(notebook.winfo_width(),notebook.winfo_height())
        if signature!=last_snapshot and source.exists():
            try:
                import cv2
                network=json.loads(network_file.read_text()) if network_file.exists() else {}
                measurement=json.loads(measurement_file.read_text()) if measurement_file.exists() else {}
                picture=draw_detection(cv2.imread(str(source)),network.get('objects',[]),network.get('masks_path'),measurement)
                show(frozen,picture,'snapshot',notebook.winfo_width()-20,notebook.winfo_height()-50);last_snapshot=signature
            except (OSError,ValueError,KeyError):pass
        if state.get('error') and not failure_shown:
            notebook.select(snapshot);failure_shown=True
        if state.get('finished'):status.set(status.get()+' · 动作流程已结束')
        root.after(100,tick)
    write_json(run/'viewer_ready.json',{'pid':os.getpid(),'time':time.time()})
    root.after(0,tick)
    if a.smoke_test:
        def capture():
            from PIL import ImageGrab
            root.update_idletasks()
            x,y=root.winfo_rootx(),root.winfo_rooty()
            ImageGrab.grab(bbox=(x,y,x+root.winfo_width(),y+root.winfo_height())).save(run/'viewer_smoke.png')
        root.after(1200,capture);root.after(1800,root.destroy)
    root.mainloop()


if __name__=='__main__':main()
