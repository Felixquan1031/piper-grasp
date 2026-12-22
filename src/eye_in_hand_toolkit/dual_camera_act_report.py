"""Scientific plots and recorded-video overlays for the offline ACT trial."""
from html import escape
import json
from pathlib import Path

import cv2
import numpy as np

from .dual_camera_act_data import CAMERAS, FPS, letterbox, local_image


def plotting():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    return plt


def history_plot(history, output):
    plt = plotting()
    figure, axes = plt.subplots(1, 2, figsize=(13, 4.4), constrained_layout=True)
    recorded = [row for row in history if 'loss' in row]
    axes[0].plot([row['step'] for row in recorded], [row['loss'] for row in recorded], label='Training objective')
    axes[0].set(title='ACT training loss (L1 + 0.1 KL)', xlabel='Optimizer steps', ylabel='Normalized loss')
    for split, label in (('train', 'Train episodes'), ('validation', 'Whole-episode held-out bag')):
        axes[1].plot([row['step'] for row in history],
                     [row[split + '_chunk_mae_deg'] for row in history], marker='o', label=label)
    axes[1].set(title='Inference with zero latent; no future actions',
                xlabel='Optimizer steps', ylabel='Joint action-chunk MAE (degrees)')
    for axis in axes:
        axis.grid(alpha=.2)
        axis.legend()
    figure.savefig(output / 'training.png', dpi=150)
    plt.close(figure)


def episode_plot(arrays, predicted, entry, output, index):
    plt = plotting()
    figure, axes = plt.subplots(4, 2, figsize=(15, 11), constrained_layout=True)
    stamps = arrays['time_s'] - entry['window']['start_s']
    scale = np.array([180 / np.pi] * 6 + [1.])
    target = arrays['action'] * scale
    next_prediction = predicted[:, 0] * scale
    for axis_index, axis in enumerate(axes.flat):
        if axis_index < 7:
            axis.plot(stamps, target[:, axis_index], color='#1683b5', label='Recorded next feedback (+100 ms)')
            axis.plot(stamps, next_prediction[:, axis_index], color='#e17524', label='ACT prediction (+100 ms)')
            axis.set_ylabel('SDK feedback mm' if axis_index == 6 else 'Degrees')
            axis.set_title('Gripper' if axis_index == 6 else f'J{axis_index + 1}')
            if axis_index == 4:
                axis.axhline(50, color='#c33434', linestyle='--', label='J5 +50 degree ceiling')
        else:
            error = np.mean(abs(next_prediction[:, :6] - target[:, :6]), axis=1)
            baseline = np.mean(abs((arrays['state'][:, :6] - arrays['action'][:, :6]) * scale[:6]), axis=1)
            axis.plot(stamps, error, color='#e17524', label='ACT')
            axis.plot(stamps, baseline, color='#888888', linestyle=':', label='Hold current joints')
            axis.set(title='Next-action error across six joints', ylabel='MAE (degrees)')
        for key, label in (('release_s', 'release'), ('return_s', 'reverse')):
            axis.axvline(entry['window'][key] - entry['window']['start_s'], color='#777777', alpha=.6, linestyle=':')
        axis.set_xlabel('Seconds since placement started')
        axis.grid(alpha=.15)
        axis.legend(fontsize=7)
    figure.suptitle(f"{entry['split'].upper()} | {entry['name']} | recorded observations, NOT a robot rollout")
    filename = f'curves_{index:02d}.png'
    figure.savefig(output / filename, dpi=135)
    plt.close(figure)
    return filename


def recorded_video(arrays, predicted, entry, output, index):
    import imageio_ffmpeg

    directory = Path(entry['source'])
    rows = [json.loads(line) for line in (directory / 'samples.jsonl').read_text().splitlines()]
    filename = f"{'validation' if entry['split'] == 'validation' else 'train'}_{index:02d}.mp4"
    writer = imageio_ffmpeg.write_frames(str(output / filename), (1280, 800), fps=FPS,
        codec='libx264', quality=7, pix_fmt_out='yuv420p', output_params=['-movflags', '+faststart'])
    writer.send(None)
    scale = np.array([180 / np.pi] * 6 + [1.])
    try:
        for frame_index, source_index in enumerate(arrays['source_indices']):
            canvas = np.full((800, 1280, 3), 17, np.uint8)
            row = rows[int(source_index)]
            for camera_index, camera in enumerate(CAMERAS):
                image = cv2.imread(str(local_image(directory, row['images'][camera])))
                canvas[:480, camera_index * 640:(camera_index + 1) * 640] = letterbox(image, (640, 480))
                cv2.putText(canvas, camera.upper() + ' RGB - RECORDED', (camera_index * 640 + 12, 465),
                            cv2.FONT_HERSHEY_SIMPLEX, .65, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.rectangle(canvas, (0, 0), (1280, 38), (14, 14, 14), -1)
            elapsed = arrays['time_s'][frame_index] - entry['window']['start_s']
            title = f"{entry['split'].upper()} | {entry['action']} | t={elapsed:.1f}s | {arrays['phase'][frame_index]}"
            cv2.putText(canvas, title, (12, 26), cv2.FONT_HERSHEY_SIMPLEX, .7, (100, 220, 255), 2, cv2.LINE_AA)
            cv2.putText(canvas, 'OFFLINE PREDICTION ONLY - NO MODEL-CONTROLLED ROBOT MOTION', (22, 515),
                        cv2.FONT_HERSHEY_SIMPLEX, .7, (80, 180, 255), 2, cv2.LINE_AA)
            cv2.putText(canvas, 'Axis       Current      Actual +0.1s       ACT +0.1s       Error', (24, 551),
                        cv2.FONT_HERSHEY_SIMPLEX, .65, (225, 225, 225), 1, cv2.LINE_AA)
            current = arrays['state'][frame_index, :7] * scale
            actual = arrays['action'][frame_index] * scale
            estimate = predicted[frame_index, 0] * scale
            for axis_index in range(7):
                label = 'Grip mm' if axis_index == 6 else f'J{axis_index + 1} deg'
                values = f'{label:8s}  {current[axis_index]:9.2f}     {actual[axis_index]:9.2f}     {estimate[axis_index]:9.2f}    {abs(estimate[axis_index]-actual[axis_index]):7.2f}'
                cv2.putText(canvas, values, (24, 583 + axis_index * 28), cv2.FONT_HERSHEY_SIMPLEX,
                            .60, (220, 220, 220), 1, cv2.LINE_AA)
            cv2.putText(canvas, 'Blue curves: recorded target', (900, 593), cv2.FONT_HERSHEY_SIMPLEX,
                        .6, (230, 180, 50), 1, cv2.LINE_AA)
            cv2.putText(canvas, 'Orange curves: ACT estimate', (900, 625), cv2.FONT_HERSHEY_SIMPLEX,
                        .6, (50, 150, 240), 1, cv2.LINE_AA)
            cv2.putText(canvas, 'Real video is NOT a rollout.', (900, 680), cv2.FONT_HERSHEY_SIMPLEX,
                        .6, (110, 190, 255), 1, cv2.LINE_AA)
            writer.send(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
    finally:
        writer.close()
    return filename


def render_report(dataset, output, summary, history):
    output = Path(output)
    history_plot(history, output)
    entries = []
    for index, entry in enumerate(summary['dataset']['episodes']):
        with np.load(Path(dataset) / entry['arrays'], allow_pickle=False) as source:
            arrays = {key: source[key] for key in source.files if key != 'images'}
        with np.load(output / summary['episodes'][index]['predictions'], allow_pickle=False) as source:
            predicted = source['predicted']
        entries.append({'entry': entry, 'metrics': summary['episodes'][index],
                        'plot': episode_plot(arrays, predicted, entry, output, index),
                        'video': recorded_video(arrays, predicted, entry, output, index)})
    entries.sort(key=lambda item: item['entry']['split'] != 'validation')
    sections = []
    for item in entries:
        entry, metrics = item['entry'], item['metrics']
        label = '整轮留出验证：未参加梯度训练' if entry['split'] == 'validation' else '训练轮次重建：不能当泛化结果'
        sections.append(f'''<section><h2>{label}</h2><p>{escape(entry['name'])}</p>
<div class="metrics"><b>下一步关节 MAE：{metrics['joint_next_mae_deg']:.3f}°</b>
<span>保持当前关节基线（下一步）：{metrics['hold_baseline_joint_next_mae_deg']:.3f}°</span>
<b>1 秒动作块 MAE：{metrics['joint_chunk_mae_deg']:.3f}°</b>
<span>保持当前关节基线（动作块）：{metrics['hold_baseline_joint_chunk_mae_deg']:.3f}°</span>
<span>下一步夹爪误差：{metrics['gripper_next_mae_mm']:.2f} SDK mm</span>
<span>原始预测 J5 超过 +50° 比例：{metrics['raw_j5_over_50_fraction']:.2%}（未截断）</span>
<span>夹爪预测超出源格式范围 [-5,100] SDK mm：{metrics['raw_gripper_outside_source_format_range_fraction']:.2%}</span></div>
<video controls preload="metadata" muted playsinline src="{item['video']}"></video>
<details><summary>展开七维预测／实测曲线</summary><img src="{item['plot']}" alt="ACT prediction and recorded feedback curves"></details></section>''')
    settings = summary['settings']
    alignment = ('因果采样：图像、关节和夹爪输入均不晚于当前时刻；只有训练标签取未来反馈。'
                 if summary['dataset']['sampling'].startswith('causal_') else
                 '旧版最近邻与反馈插值对照，不是最终因果采样试验。')
    validation_metrics = next(item['metrics'] for item in entries if item['entry']['split'] == 'validation')
    if validation_metrics['joint_next_mae_deg'] >= validation_metrics['hold_baseline_joint_next_mae_deg']:
        verdict = '本次下一步预测误差还高于保持当前位姿的基线。'
    else:
        verdict = '本次下一步离线误差低于保持当前位姿的基线，但这不是闭环成功率。'
    if any(item['metrics']['raw_gripper_outside_source_format_range_fraction'] > 0 for item in entries):
        verdict += '夹爪存在超出源格式校验范围的原始预测。'
    html = f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>双相机 ACT 三轮离线试跑</title>
<style>body{{margin:0;background:#f3f6fa;color:#203047;font:16px/1.65 system-ui,sans-serif}}main{{max-width:1250px;margin:auto;padding:24px}}h1{{font-size:29px}}section,.card{{background:white;border-radius:14px;padding:22px;margin:20px 0;box-shadow:0 3px 14px #2030470b}}.warning{{border-left:5px solid #e8902a;background:#fff2dc;padding:16px}}video,img{{width:100%;border-radius:8px;margin-top:15px}}.metrics{{display:flex;gap:12px;flex-wrap:wrap}}.metrics>*{{background:#edf3fa;border-radius:7px;padding:8px 12px}}summary{{cursor:pointer;color:#176a9b}}code{{font-size:13px;word-break:break-all}}a{{color:#176a9b}}</style>
<main><h1>双相机 ACT · 三轮小样本离线试跑</h1>
<p class="warning"><strong>没有连接或移动机械臂。</strong>视频是此前采集的真实录像，表格和曲线是模型在真实观测下的离线预测，不是模型控制录像，更不是闭环成功率。</p>
<div class="card"><h2>本次配置</h2><p>2 组训练（袋子＋瓶子），1 组袋子整轮留出验证。只学习路径1→放置释放→沿原路退出至路径1，不学习抓取、回零。</p>
<p>LeRobot ACT 0.4.4；冻结 ImageNet ResNet18，双 RGB 输入；9 维状态（六轴＋夹爪＋物品 one-hot）；7 维未来实测反馈标签；10 Hz，预测未来 1 秒。训练 {settings['steps']} 步，耗时 {settings['elapsed_s']:.1f} 秒。</p>
<p>{alignment}</p>
<p>训练样本和验证样本不拆帧混用；归一化只来自训练组；推理不提供未来动作、时间或轮次编号。冻结特征缓存与真实图像前向最大差异：{settings['feature_cache_inference_max_abs_difference']:.2g}。</p></div>
{''.join(sections)}<section><h2>训练过程</h2><img src="training.png" alt="Training loss and held-out trajectory error"></section>
<section><h2>不能从本试跑得出的结论</h2><ul><li>只有一组瓶子，瓶子画面是训练重建，没有独立瓶子验证。</li><li>没有闭环动力学与模型控制，不能用曲线误差替代落筐成功率。</li><li>未做视觉消融，不能证明模型真正依赖头部视觉，而不是主要记住关节状态与固定路线。</li><li>源数据未人工确认物品落筐；源文件及 training_ready 标记保持原样。</li><li>模型没有安全执行适配器，不可直接下发这些预测到机械臂。</li></ul>
<p class="warning">{verdict}曲线趋势相近不等于可以安全控制，预测没有静默裁剪修饰。</p>
<p><a href="summary.json">完整指标与来源</a> · <a href="trial.json">训练配置</a> · <a href="normalization.json">训练组归一化参数</a> · <a href="pretrained_model/config.json">ACT 模型配置</a></p></section></main></html>'''
    (output / 'index.html').write_text(html, encoding='utf-8')
