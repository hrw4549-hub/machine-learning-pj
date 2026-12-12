"""Audit finished local rollouts, make paired comparisons and a Task 4 report.

Usage: python analyze_reproduction.py --project HANDOFF --runs LOCAL_RUNS --output NEW_REPORT
"""
import argparse
import collections
import csv
import hashlib
import json
import math
from pathlib import Path
import shutil
import statistics

from audit_handoff import check_episodes, sha


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def table(path, rows):
    if rows:
        with path.open('w', newline='', encoding='utf-8-sig') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


def mean(values):
    return statistics.mean(values) if values else None


def read_traces(path):
    result = collections.defaultdict(list)
    with path.open(encoding='utf-8') as f:
        for line in f:
            r = json.loads(line)
            result[r['episode']].append(r)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project', type=Path, required=True)
    p.add_argument('--runs', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    root, runs, out = args.project.resolve(), args.runs.resolve(), args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    (out/'figures').mkdir()
    (out/'videos').mkdir()
    plan = load(runs/'plan.json')
    status = load(runs/'status.json')
    if not status.get('complete'):
        raise RuntimeError('All planned jobs must finish before generating final report')
    job_summaries, episode_rows, comparisons, audits, failures = [], [], [], [], []
    reference_results=[]
    data_runs, ablation_runs, trajectory_index = {}, {}, {}
    for job in plan['jobs']:
        attempts = [a for a in status['attempts'] if a['job'] == job['id']]
        attempt = attempts[-1]
        if attempt['returncode']:
            raise RuntimeError(job['id']+' failed')
        d = Path(attempt['output'])
        audit = check_episodes(d)
        audits.append(audit)
        if audit['errors']:
            raise RuntimeError(str(audit))
        s, episodes, protocol = load(d/'summary.json'), load(d/'episodes.json'), load(d/'protocol.json')
        traces = read_traces(d/'trajectory.jsonl')
        trajectory_index[job['id']] = traces
        job_summaries.append(dict(job=job['id'],kind=job['kind'],demos=job['demos'],train_seed=job['train_seed'],
            execution_horizon=job['execution_horizon'],episodes=len(episodes),successes=s['successes'],
            success_rate=s['success_rate'],success_only_steps=s['completion_steps_mean_success_only'],
            timeouts=s['timeouts'],failures=s['failures'],wall_seconds=s['wall_seconds'],
            checkpoint_sha256=protocol['checkpoint_sha256'],protocol_sha256=sha(d/'protocol.json')))
        for e in episodes:
            identity = e.get('demo_id', e.get('initial_state_id'))
            base = dict(job=job['id'],kind=job['kind'],demos=job['demos'],train_seed=job['train_seed'],
                execution_horizon=job['execution_horizon'],episode=e['episode'],initial_state=identity,
                status=e['status'],steps=e['steps'],completion_steps=e['completion_steps'],
                first_height_success_step=e['first_height_success_step'],
                max_consecutive_success_steps=e['max_consecutive_success_steps'],
                max_height_m=e['max_cube_height_above_table_m'],failure_reason=e.get('failure_reason'))
            episode_rows.append(base)
            if e['status'] != 'success':
                is_numeric=e.get('failure_reason') in ['invalid_policy_action','nonfinite_simulation_state'] or e['status']=='error'
                classification = ('numerical_or_policy_error' if is_numeric else
                                  'other_termination' if e['status']=='failure' else
                                  'never_crossed_height_threshold' if e['first_height_success_step'] is None else
                                  'transient_lift_no_hold')
                failures.append(dict(base,classification=classification))
        if job['kind']=='data_size':
            data_runs[(job['demos'], job['train_seed'])]=(job,episodes,protocol,d)
        elif job['kind']=='execution_ablation':
            ablation_runs[job['execution_horizon']]=(job,episodes,protocol,d)
        if job['reference']:
            ref = root/job['reference']
            re = load(ref/'episodes.json')
            rs = load(ref/'summary.json')
            reference_results.append(dict(job=job['id'],kind=job['kind'],demos=job['demos'],
                seed=job['train_seed'],reference_success_rate=rs['success_rate'],
                local_success_rate=s['success_rate'],reference_successes=rs['successes'],local_successes=s['successes']))
            rp = load(ref/'protocol.json')
            rt = read_traces(ref/'trajectory.jsonl')
            initial_key = 'initial_states' if 'initial_states' in protocol else 'manifest_sha256'
            if initial_key=='initial_states':
                initial_equal=protocol['initial_states']==rp['initial_states']
            else:
                if initial_key not in protocol or initial_key not in rp:
                    raise RuntimeError('Cannot identify frozen random manifest hash')
                initial_equal=protocol[initial_key]==rp[initial_key]
            action_max=0.0
            action_different=0
            for e,r in zip(episodes,re):
                if e.get('demo_id',e.get('initial_state_id')) != r.get('demo_id',r.get('initial_state_id')):
                    raise RuntimeError('Reference order changed')
                lt,rr=traces[e['episode']],rt[r['episode']]
                diffs=[abs(float(x)-float(y)) for a,b in zip(lt,rr) for x,y in zip(a['action'],b['action'])]
                maximum=max(diffs,default=0.0)
                action_max=max(action_max,maximum)
                action_different+=sum(x>1e-8 for x in diffs)
                comparisons.append(dict(job=job['id'],initial_state=e.get('demo_id',e.get('initial_state_id')),
                    local_status=e['status'],reference_status=r['status'],local_steps=e['steps'],reference_steps=r['steps'],
                    status_match=e['status']==r['status'],steps_match=e['steps']==r['steps'],
                    initial_state_match=initial_equal,checkpoint_match=protocol['checkpoint_sha256']==rp['checkpoint_sha256'],
                    common_prefix_action_max_abs_difference=maximum,
                    action_components_different_above_1e_minus_8=sum(x>1e-8 for x in diffs),
                    local_trace_steps=len(lt),reference_trace_steps=len(rr),
                    full_action_trace_match=(len(lt)==len(rr) and maximum<=1e-8)))

    counts=collections.Counter()
    for r in job_summaries:counts[r['kind']]+=r['episodes']
    if counts != dict(smoke=2,data_size=600,execution_ablation=60,random_initial_states=200):
        raise RuntimeError('Actual completed episode counts differ from the fixed protocol: '+str(counts))
    aggregates=[]
    for demos in [20,50]:
        group=[r for r in job_summaries if r['kind']=='data_size' and r['demos']==demos]
        aggregates.append(dict(demos=demos,training_seeds=len(group),initial_states_per_seed=60,
            success_rate_mean=mean([r['success_rate'] for r in group]),
            success_rate_sample_sd=statistics.stdev([r['success_rate'] for r in group]),
            success_only_steps_mean_across_seed_means=mean([r['success_only_steps'] for r in group if r['success_only_steps'] is not None])))
    paired=[]
    for seed in [11,22,33,44,55]:
        ja,a,pa,da=data_runs[(20,seed)];jb,b,pb,db=data_runs[(50,seed)]
        if pa['initial_states']!=pb['initial_states']:
            raise RuntimeError('Unmatched initial states')
        both=[(x,y) for x,y in zip(a,b) if x['status']=='success' and y['status']=='success']
        paired.append(dict(train_seed=seed,n_matched=60,both_success=len(both),
            only_20_success=sum(x['status']=='success' and y['status']!='success' for x,y in zip(a,b)),
            only_50_success=sum(y['status']=='success' and x['status']!='success' for x,y in zip(a,b)),
            neither_success=sum(x['status']!='success' and y['status']!='success' for x,y in zip(a,b)),
            success_rate_difference_50_minus_20=(sum(y['status']=='success' for y in b)-sum(x['status']=='success' for x in a))/60,
            common_success_step_difference_50_minus_20=mean([y['completion_steps']-x['completion_steps'] for x,y in both])))
    ablation=[]
    for k in [1,5,10]:
        j,e,p,d=ablation_runs[k]
        s=load(d/'summary.json')
        if p['initial_states']!=ablation_runs[1][2]['initial_states'] or p['checkpoint_sha256']!=ablation_runs[1][2]['checkpoint_sha256']:
            raise RuntimeError('Execution length comparison changed checkpoint or states')
        both=[(a,b) for a,b in zip(ablation_runs[1][1],e) if a['status']=='success' and b['status']=='success']
        ablation.append(dict(execution_horizon=k,episodes=20,successes=s['successes'],success_rate=s['success_rate'],
            success_only_steps=s['completion_steps_mean_success_only'],common_success_with_k1=len(both),
            step_difference_vs_k1_common_success=mean([b['completion_steps']-a['completion_steps'] for a,b in both])))
    table(out/'run_metrics.csv',job_summaries)
    table(out/'episodes.csv',episode_rows)
    table(out/'data_size_aggregate.csv',aggregates)
    table(out/'paired_20_vs_50.csv',paired)
    table(out/'execution_ablation.csv',ablation)
    table(out/'reference_comparison.csv',comparisons)
    table(out/'reference_run_comparison.csv',reference_results)
    table(out/'failure_cases.csv',failures)
    profiles=[]
    for demos in [20,50]:
        all_rows=[r for r in episode_rows if r['kind']=='data_size' and r['demos']==demos]
        f=[r for r in failures if r['kind']=='data_size' and r['demos']==demos]
        for classification in ['never_crossed_height_threshold','transient_lift_no_hold','numerical_or_policy_error','other_termination']:
            n=sum(r['classification']==classification for r in f)
            profiles.append(dict(demos=demos,classification=classification,count=n,
                denominator=len(all_rows),fraction=n/len(all_rows),
                note='Descriptive execution count; same 60 initial states repeated across five training seeds'))
    table(out/'failure_profile.csv',profiles)
    write_json(out/'trajectory_metric_audit.json',dict(passed=True,jobs=audits))
    shutil.copy2(runs/'handoff_audit.json',out/'handoff_audit.json')
    shutil.copy2(runs/'plan.json',out/'plan.json')
    shutil.copy2(runs/'execution_sources.json',out/'execution_sources.json')
    if (runs/'runtime.json').exists():shutil.copy2(runs/'runtime.json',out/'runtime.json')
    selection=[]
    candidates=[r for r in episode_rows if r['kind']=='data_size' and r['status']=='success' and r['demos']==50 and r['train_seed']==33]
    if candidates:selection.append(dict(candidates[0],label='success'))
    for classification in ['never_crossed_height_threshold','transient_lift_no_hold']:
        c=[r for r in failures if r['kind']=='data_size' and r['classification']==classification]
        if c:selection.append(dict(sorted(c,key=lambda r:(r['demos'],r['train_seed'],r['episode']))[0],label=classification))
    used={(r['job'],r['episode']) for r in selection}
    extra=[r for r in failures if r['kind']=='data_size' and r['demos']==50 and (r['job'],r['episode']) not in used]
    if extra:
        r=sorted(extra,key=lambda r:(r['train_seed'],r['episode']))[0]
        selection.append(dict(r,label='train50_'+r['classification']))
    extra=[r for r in failures if r['kind']=='execution_ablation' and r['execution_horizon']==10]
    if extra:selection.append(dict(sorted(extra,key=lambda r:r['episode'])[0],label='ablation_K10_timeout'))
    import cv2
    from PIL import Image,ImageDraw,ImageFont
    for item in selection:
        a=next(a for a in reversed(status['attempts']) if a['job']==item['job'])
        video=Path(a['output'])/('%03d_%s.mp4'%(item['episode'],item['initial_state']))
        cap=cv2.VideoCapture(str(video))
        count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT));fps=cap.get(cv2.CAP_PROP_FPS)
        indices=sorted(set([0,count//3,2*count//3,max(0,count-1)]))
        if 'transient_lift_no_hold' in item['label'] and item['first_height_success_step'] is not None:
            first=item['first_height_success_step']
            hold=item['max_consecutive_success_steps']
            indices=sorted(set([max(0,first-8),first,min(count-1,first+hold),min(count-1,first+25)]))
        canvas=Image.new('RGB',(1024,584), 'white')
        draw=ImageDraw.Draw(canvas)
        for idx,frame in enumerate(indices):
            cap.set(cv2.CAP_PROP_POS_FRAMES,frame);ok,pixels=cap.read()
            if not ok:raise RuntimeError('Unreadable video frame')
            image=Image.fromarray(cv2.cvtColor(pixels,cv2.COLOR_BGR2RGB)).resize((512,256))
            x,y=(idx%2)*512,(idx//2)*292
            canvas.paste(image,(x,y+26));draw.text((x+8,y+5),'frame %d | %.2f s'%(frame,frame/fps),fill='black')
        cap.release()
        stem=item['label']+'_'+item['initial_state']
        canvas.save(out/'figures'/(stem+'.png'))
        shutil.copy2(video,out/'videos'/(stem+'.mp4'))
        item.update(video_file='videos/'+stem+'.mp4',contact_sheet='figures/'+stem+'.png',video_frames=count,video_fps=fps,
                    selected_frame_indices=indices,video_sha256=sha(video))
    write_json(out/'selected_cases.json',selection)
    shutil.copy2(runs/'status.json',out/'job_attempts.json')
    for name in ['upstream_tests.log','pip_freeze.txt','torch_wheel_verification.json','checkpoint_audit.json']:
        if (runs/name).exists():shutil.copy2(runs/name,out/name)
    if (runs/'expert_replay/expert_replay.json').exists():
        shutil.copy2(runs/'expert_replay/expert_replay.json',out/'expert_replay_diagnostic.json')
    if (runs/'live_image_alignment/report.json').exists():
        shutil.copytree(runs/'live_image_alignment',out/'live_image_alignment')

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False})
    fig,ax=plt.subplots(figsize=(6.5,4.2))
    for x,demos in enumerate([20,50]):
        values=[r['success_rate']*100 for r in job_summaries if r['kind']=='data_size' and r['demos']==demos]
        ax.scatter([x+(i-2)*.035 for i in range(len(values))],values,s=42,label='%d demos'%demos)
        ax.errorbar(x+.23,statistics.mean(values),yerr=statistics.stdev(values),fmt='D',color='black',capsize=5)
    for seed in [11,22,33,44,55]:
        vals=[next(r['success_rate']*100 for r in job_summaries if r['kind']=='data_size' and r['demos']==d and r['train_seed']==seed) for d in [20,50]]
        ax.plot([0,1],vals,color='gray',alpha=.3,linewidth=1)
    ax.set(xticks=[0,1],xticklabels=['20 demonstrations','50 demonstrations'],ylabel='Success rate (%)',ylim=(0,105),title='Local reproduction: same 60 initial states')
    ax.text(.02,.03,'Dots: 5 training seeds; diamonds: mean ± sample SD',transform=ax.transAxes,fontsize=9)
    fig.tight_layout();fig.savefig(out/'figures/data_size.png',dpi=180);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(9,3.6))
    axes[0].bar([str(r['execution_horizon']) for r in ablation],[r['success_rate']*100 for r in ablation],color=['#1976a3','#3b9b92','#e89b3c'])
    axes[0].set(xlabel='Actions per policy query',ylabel='Success rate (%)',ylim=(0,105))
    axes[1].plot([r['execution_horizon'] for r in ablation],[r['success_only_steps'] for r in ablation],marker='o',color='#1976a3')
    axes[1].set(xlabel='Actions per policy query',ylabel='Mean completion steps (success only)')
    fig.suptitle('Execution length ablation: one checkpoint, same valid20')
    fig.tight_layout();fig.savefig(out/'figures/execution_ablation.png',dpi=180);plt.close(fig)
    fig,ax=plt.subplots(figsize=(7.5,4.2))
    for case in selection:
        trace=trajectory_index[case['job']][case['episode']]
        short={'success':'Success','never_crossed_height_threshold':'No lift (20 demos)',
               'transient_lift_no_hold':'Transient lift','train50_never_crossed_height_threshold':'No lift (50 demos)',
               'ablation_K10_timeout':'K=10 timeout'}.get(case['label'],case['label'])
        ax.plot([r['step']/20 for r in trace],[r['height_above_table_m']*100 for r in trace],label=short+' '+case['initial_state'],linewidth=1.5)
    ax.axhline(4,color='black',linestyle='--',label='4 cm threshold')
    ax.set(xlabel='Control time (s)',ylabel='Cube center above table (cm)',title='Cases from actual local closed-loop evaluation')
    ax.legend(fontsize=8);fig.tight_layout();fig.savefig(out/'figures/case_height_traces.png',dpi=180);plt.close(fig)

    random_result=next(r for r in job_summaries if r['kind']=='random_initial_states')
    rate_diff=mean([r['success_rate_difference_50_minus_20'] for r in paired])
    step_diff=mean([r['common_success_step_difference_50_minus_20'] for r in paired])
    positive_seeds=sum(r['success_rate_difference_50_minus_20']>0 for r in paired)
    negative_seeds=sum(r['success_rate_difference_50_minus_20']<0 for r in paired)
    faster_seeds=sum(r['common_success_step_difference_50_minus_20']<0 for r in paired)
    nmatch=sum(r['status_match'] for r in comparisons);smatch=sum(r['steps_match'] for r in comparisons)
    strict=sum(r['full_action_trace_match'] for r in comparisons)
    ref_group={d:mean([r['reference_success_rate'] for r in reference_results if r['kind']=='data_size' and r['demos']==d]) for d in [20,50]}
    lines=['# Lift 闭环评测与消融：本机复验报告','',
        '日期：2026-11-15。责任范围：任务 4。本报告只将当前电脑实际执行的回合计入本机结果；队友历史实验单独用于复核。','',
        '## 结果摘要','',
        '本机完成 600 回合数据量对比、60 回合执行长度消融和 200 回合随机初态复验，共 860 回合；另有 2 回合验证集接口检查。没有重新训练、重新选择模型或修改成功阈值。','',
        '| 训练示范数 | 训练种子数 | 每种子初态数 | 成功率均值 ± 样本标准差 | 成功回合步数（先种子内平均） |',
        '|---|---:|---:|---:|---:|']
    for r in aggregates:
        lines.append('| %d | %d | 60 | %.2f%% ± %.2f%% | %.2f |'%(r['demos'],r['training_seeds'],r['success_rate_mean']*100,r['success_rate_sample_sd']*100,r['success_only_steps_mean_across_seed_means']))
    lines+=['','20→50 条示范的逐种子、同初态配对成功率差平均为 %.2f 个百分点；共同成功回合的步数差平均为 %.2f 步（50−20）。这些是描述性结果，不宣称统计显著。'%(rate_diff*100,step_diff),'',
        '逐种子看，成功率提高 %d 个种子、下降 %d 个种子、持平 %d 个种子；共同成功回合平均步数更少的有 %d/5 个种子。方向并不一致，不能把跨种子均值写成稳定收益。'%(positive_seeds,negative_seeds,5-positive_seeds-negative_seeds,faster_seeds),'',
        '固定的 50 条 seed33 模型在 random200 上成功 %d/200（%.2f%%），成功回合平均 %.2f 步。该项仅一个模型，不代表五个训练种子。'%(random_result['successes'],random_result['success_rate']*100,random_result['success_only_steps']),'',
        '![数据量复验](figures/data_size.png)','',
        '## 评测协议','',
        'Panda Lift；robosuite 1.5.1、MuJoCo 3.2.7；控制器完整读取数据 env_args，20 Hz，OSC_POSE 世界坐标增量，lite_physics=false。输入为 9 维状态和两路 128×128 RGB；显式 flipud(sim.render)，归一化统计量取自 checkpoint。输出 7 维动作经逆归一化和裁剪后执行，每回合清空策略缓存。','',
        '成功定义：方块中心高度严格高于桌面 4 cm，并在每次动作后连续保持 20 步；最多执行 400 步。完成步数包含保持阶段，只统计成功回合；超时和失败单列，不填为成功步数或零。','',
        '20/50 条模型分别使用种子 11、22、33、44、55；模型与 checkpoint 均来自交接包冻结注册表。每个模型复用相同的 newholdout60，不把 5×60 视为 300 个独立的新初态。原 old_test20、newholdout60、random200 和 valid20 分别处理。','',
        '各训练运行预算均为最多 10,000 次更新；交接包在预设里程碑上依据 valid20 闭环成功数、成功步数和更早训练步的顺序选择 checkpoint。此次固定使用这些已选权重，不用本机测试结果重选；不同种子选中训练步可能不同。','',
        '继承的任务 3 模型使用 torchvision ResNet18 的 ImageNet1K_V1 预训练视觉主干进行训练；本次只加载交接包完整 checkpoint，没有重新下载主干权重或改变训练参数。','',
        '使用验证示范 demo_0 检查在线图像方向：本机渲染与存储图像同向，两路 RGB uint8 的平均像素绝对差约为 0.178/0.134（0-255 量纲），错误地再翻转时误差约为 53.69/66.79；完整像素并不完全相同。该检查不能单独解释与队友闭环结果差异，详见 live_image_alignment/report.json。','',
        '## 执行长度消融','',
        '仅改变每次预测后执行的动作数量，权重固定为 baseline_train50_seed33/step_002000.pt，使用相同 valid20，关闭 temporal ensemble。这是验证集上的开发性消融，不是独立泛化测试；仅一个训练种子，不用于重新选择测试模型。','',
        '| 执行长度 | 成功数/20 | 成功率 | 成功回合平均步数 | 与 K=1 共同成功回合数 | 共同成功步数差 |',
        '|---:|---:|---:|---:|---:|---:|']
    for r in ablation:
        v=lambda x:'—' if x is None else '%.2f'%x
        lines.append('| %d | %d/20 | %.1f%% | %s | %d | %s |'%(r['execution_horizon'],r['successes'],r['success_rate']*100,v(r['success_only_steps']),r['common_success_with_k1'],v(r['step_difference_vs_k1_common_success'])))
    lines+=['','![执行长度消融](figures/execution_ablation.png)','',
        '## 失败案例','',
        '失败分类首先依据高度和保持计数，从未越过阈值与短暂举起但未保持分别统计；这两类不能直接等同于抓偏或夹爪打滑，接触机制需要结合视频观察。完整记录见 failure_cases.csv，包含零计数类别的汇总见 failure_profile.csv。以下案例按数据量、种子和回合顺序确定，不删除不理想回合。','',
        '![高度轨迹](figures/case_height_traces.png)']
    for case in selection:
        title={'success':'成功案例','never_crossed_height_threshold':'未完成有效抬升（20 条）',
               'transient_lift_no_hold':'短暂抬起但未保持','train50_never_crossed_height_threshold':'未完成有效抬升（50 条）',
               'ablation_K10_timeout':'执行长度 K=10 的超时案例'}.get(case['label'],case['label'])
        lines+=['','### %s：%s'%(title,case['initial_state']),
            '模型：%d 条示范，seed %d；状态 %s；执行 %d 步；最大高度 %.2f cm，最长保持 %d 步。'%(case['demos'],case['train_seed'],case['status'],case['steps'],case['max_height_m']*100,case['max_consecutive_success_steps']),
            '[本机闭环视频](%s)'%case['video_file'],'','![案例关键帧](%s)'%case['contact_sheet']]
        if case['demos']==50 and case['train_seed']==33 and case['initial_state']=='demo_186':
            lines+=['','人工视频复核：夹爪接近并短暂带起方块，随后方块落回桌面，策略未重新完成稳定抬升。高度从第 49 步的约 4.26 cm 上升到第 51 步约 5.01 cm，第 52 步降至约 3.30 cm。视频与轨迹共同支持“抬起后掉落”，但本次没有测量接触力，不能把原因直接归为夹爪力度不足。']
        if case['demos']==20 and case['train_seed']==11 and case['initial_state']=='demo_7':
            lines+=['','人工关键帧复核：夹爪移动到方块附近，但方块没有形成持续离桌抬升；回合后段仍未恢复为成功抓取。该案例支持“未完成有效抬升”，仅凭所选相机视角和高度轨迹不进一步断言接触或抓取姿态的唯一原因。']
        if case['label']=='ablation_K10_timeout':
            matched=[]
            for k in [1,5,10]:
                e=next(e for e in ablation_runs[k][1] if e['demo_id']==case['initial_state'])
                matched.append('K=%d：%s，%d 步'%(k,e['status'],e['steps']))
            lines+=['','同一权重、同一初态的对照：'+'；'.join(matched)+'。这是执行长度变化的单回合例子，不能据此概括所有场景；更长执行间隔带来的反馈变化需要结合整个验证集汇总判断。']
    lines+=['','## 独立核验与复现边界','',
        '交接包 1,795 个文件的大小与 SHA256 全部通过核对；队友 20 组、1,900 回合归档的高度轨迹已独立重算，确认成功和保持指标。数据集 train20⊆train50⊆train100，训练、验证、新测试划分互不重叠。10 个待比较 checkpoint 的状态/动作维度、状态顺序、相机和训练 ID 均符合约定，归一化统计量从各自训练子集独立重算后相符（最大允许误差 1e-12）。','',
        '本机所有完成作业也从高度轨迹重算指标。对有队友参考记录的 %d 回合，成功/失败状态一致 %d 回合，执行步数一致 %d 回合，完整动作轨迹在 1e-8 容差内一致 %d 回合；逐回合差异见 reference_comparison.csv。状态一致与严格动作复现分别报告，存在差异时不删改原始结果。'%(len(comparisons),nmatch,smatch,strict),'',
        '队友在同一批冻结模型和初态上的五种子成功率均值：20 条组 %.2f%%，50 条组 %.2f%%；本机对应 %.2f%%、%.2f%%。逐模型对照见 reference_run_comparison.csv。'%(ref_group[20]*100,ref_group[50]*100,aggregates[0]['success_rate_mean']*100,aggregates[1]['success_rate_mean']*100),'',
        '硬件与依赖见 runtime.json。跨环境可能出现数值差异，本次未单独隔离具体原因，不把偏差直接归因于某个驱动或硬件。队友高清演示中的两条超时动作差异属于历史记录，不作为本机新增评测；本报告附的视频直接由本机闭环运行产生。','',
        '首次本机联调在创建仿真时因 MuJoCo 无法读取中文资源路径而中止，执行 0 回合；通过英文路径 junction 启动同一 E 盘环境后恢复。失败尝试与原错误保留在 job_attempts.json 和完整运行日志中，没有计入正式成功率。专家动作连续回放另见 expert_replay_diagnostic.json：只作控制器、夹爪方向和轨迹漂移诊断，不计作 ACT 评测。','',
        '测试结果此前已公开，本次为冻结方案复验，不能声称未见测试集验证；新消融仅在 valid20 上进行。100 条示范与其他四个种子的 random200 未在此次重跑，不混入本机结果。','',
        '## 文件与可复现性','',
        'plan.json 固定作业、模型、参数与原结果引用；run_metrics.csv 为逐作业汇总；episodes.csv 为逐回合记录；paired_20_vs_50.csv 为同初态配对比较；execution_ablation.csv 为新消融；reference_comparison.csv 为复现差异；handoff_audit.json、trajectory_metric_audit.json 与 execution_sources.json 保存核验依据。完整轨迹、运行命令和日志保留在本机原始运行目录，不在轻量交付包内复制 HDF5 与权重。','',
        '## AI 使用、贡献与引用','',
        '本次使用 Codex 辅助环境配置、评测编排、独立指标核验、图表与报告草拟。任务 3 的模型训练、上游适配和历史实验归原交接材料作者；任务 4 新增的是本机闭环复验、固定权重执行长度消融和复验分析。小组成员应理解并能解释关键代码与指标，最终姓名分工由小组核实填写。','',
        '- ACT：Zhao et al., Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware, RSS 2023；https://github.com/tonyzhaozh/act','- robomimic 数据来源：https://huggingface.co/datasets/robomimic/robomimic_datasets ，v1.5/lift/ph/low_dim_v15.hdf5。','- robosuite：https://github.com/ARISE-Initiative/robosuite/tree/v1.5.1 。','- MuJoCo：https://mujoco.org/ 。','']
    (out/'评测报告.md').write_text('\n'.join(lines),encoding='utf-8')
    manifest=[]
    for f in sorted(out.rglob('*')):
        if f.is_file():manifest.append(dict(path=f.relative_to(out).as_posix(),bytes=f.stat().st_size,sha256=sha(f)))
    write_json(out/'deliverable_manifest.json',dict(files=manifest))
    print(json.dumps(dict(report=str(out/'评测报告.md'),formal_episodes=860,smoke_episodes=2,files=len(manifest)),ensure_ascii=False))


if __name__=='__main__':
    main()
