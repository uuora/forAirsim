"""Assemble checked, per-route G4 time budgets and a compact local comparison figure."""
from pathlib import Path
from statistics import median

import numpy as np

from analyze_g4_segments import (DEST, EVENTS, OUT, POLICIES, ZONES, export, provenance,
                                 read_json, require, table, write_json)


def aggregate():
    core=read_json(DEST/'summary.json')
    for f in core['exports']+core['inputs']+[read_json(DEST/'bounds_meta.json')['result']]:
        from plan_g4_ablation import ROOT
        require(provenance(ROOT/f['path'])==f,'Changed file '+f['path'])
    events=[r for r in table(DEST/'events.csv') if r['arm']=='pace' and r['quality']=='True']
    names=[r['route'] for r in events]
    bounds={r['route']:r for r in table(DEST/'bounds.csv')}
    locked={r['route']:r for r in table(DEST/'locked/results.csv')}
    require(set(names)==set(locked) and len(names)==5,'Changed primary cohort')
    flights={(r['route'],r['arm']):r for r in table(DEST/'flights.csv')}
    rows=[]
    for e in events:
        name=e['route']
        g,p=flights[name,'g2'],flights[name,'pace']
        b,c=bounds[name],locked[name]
        record=read_json(DEST/'locked'/(name+'.json'))
        require(all(str(val)==c[k] for k,val in record['row'].items()),'Different solver output')
        require(c['checks_passed']=='True' and b['lock_index']==c['lock_index'],'Unverified clock')
        gain=1000*(float(g['confirm_s'])-float(p['confirm_s']))
        require(abs(gain-sum(float(e[k+'_ms']) for k in EVENTS))<1e-6,'Event identity')
        require(abs(gain-float(e['reference_ms'])-float(e['end_offset_ms']))<1e-6,'Clock identity')
        error=1000*(float(c['g2_model_confirm_s'])-float(c['pace_model_confirm_s']))-gain
        okay=c['candidate_eligible']=='True'
        record_delta=float(c['raw_reference_gain_ms'])
        require(record_delta<=float(b['locked_ceiling_ms'])+1e-6,'Inconsistent bound')
        rows.append(dict(route=name,g2_confirm_s=float(g['confirm_s']),pace_confirm_s=float(p['confirm_s']),
            **{k:float(e[k]) for k in e if k.endswith(('_ms','_pct'))},
            after20_to_first_ms=float(e['to_first_ms'])+float(e['post20_ms'])-float(e['post10_ms']),
            g2_confirm_minus_reference_ms=-1000*float(g['early_confirm_s']),
            pace_confirm_minus_reference_ms=-1000*float(p['early_confirm_s']),
            forecast_time_gain_error_ms=error,model_abs_error_ms=abs(error),
            **{k:float(b[k]) for k in ('g2_ceiling_pct','locked_ceiling_ms','locked_grid_delta_ms')},
            **{k:float(c[k]) for k in ('lock_arc_m','lock_time_s','raw_reference_gain_ms','p95_m','model_gain_ms')},
            accepted=okay,retained_model_gain_ms=max(0.,float(c['model_gain_ms'])) if okay else 0.))
    zones=[r for r in table(DEST/'zones.csv') if r['arm']=='pace' and r['route'] in names]
    stats={key:median(r[key] for r in rows) for key,val in rows[0].items() if isinstance(val,float)}
    stats['zones']={}
    for policy,_,_ in POLICIES:
        group=[r for r in zones if r['policy']==policy]
        stats['zones'][policy]={k:median(float(r[k+'_ms']) for r in group) for k in ZONES}
    stats['median_sample_ms']=median(float(flights[name,k]['median_gap_ms']) for name in names for k in ('g2','pace'))
    stats['n_eligible']=sum(r['accepted'] for r in rows)
    stats['same_quality']=len(rows)
    summary=read_json(OUT/'summary.json')['comparisons']['g2-pace']['quality']
    for key,prior in [('post10_ms','post_launch_saved_ms'),('total_ms','saved_ms'),('gain_pct','confirm_gain_pct')]:
        require(abs(stats[key]-summary[prior])<1e-7,'Acceptance statistic changed')
    export(DEST/'paired_budget.csv',rows)
    write_json(DEST/'paired_summary.json',stats)
    return rows,stats


def plot(rows,stats):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.colors import LinearSegmentedColormap,TwoSlopeNorm
    available={f.name for f in font_manager.fontManager.ttflist}
    families=[s for s in ('Microsoft YaHei','Microsoft YaHei UI','SimHei','Noto Sans CJK SC','SimSun') if s in available]
    require(families,'A Chinese font is required to render this report')
    plt.rcParams.update({'font.family':families[0],'font.size':11,'axes.unicode_minus':False,
                         'text.color':'#183044','axes.labelcolor':'#183044','xtick.color':'#29435B',
                         'ytick.color':'#29435B'})
    fig=plt.figure(figsize=(12,7.05),facecolor='white')
    fig.text(.06,.92,'G4 的时间省在了哪里？',fontsize=20,weight='bold')
    fig.text(.06,.862,'5 条同质量航线    /    G2 耗时减去 G4 pace 耗时    /    单位为毫秒，正数表示 G4 更快',color='#456276')
    labels=['起步至 10 cm','10 cm 至首点','首点至末个中间点','末个中间点至停稳','持续确认','全程','去掉起步']
    keys=['launch_ms','to_first_ms','between_ms','final_ms','hold_ms','total_ms','post10_ms']
    a=np.array([[r[k] for k in keys] for r in rows+[stats]])
    ax=fig.add_axes([.148,.378,.809,.358])
    color=LinearSegmentedColormap.from_list('budget',['#ac452a','#f7fafb','#047569'])
    normal=TwoSlopeNorm(vmin=-32,vcenter=0,vmax=100)
    ax.imshow(a,cmap=color,norm=normal,aspect='auto')
    ax.set_xticks(range(7),labels,fontsize=10)
    ax.set_yticks(range(6),[r['route'].removeprefix('fresh-') for r in rows]+['配对中位数'])
    ax.tick_params(length=0,pad=8)
    ax.xaxis.tick_top()
    for side in ax.spines.values():
        side.set_visible(False)
    for i in range(a.shape[0]):
        for j in range(a.shape[1]):
            v=a[i,j]
            ax.text(j,i,f'{v:+.0f}' if abs(v)>.5 else '0',ha='center',va='center',fontsize=12,
                    color='white' if v>=65 or v<=-21 else '#173348',
                    weight='bold' if i==5 or j==5 else 'normal')
    for x in np.arange(.5,6.,1.):
        ax.axvline(x,color='white',lw=4 if x==4.5 else 1.5)
    for y in np.arange(.5,5.,1.):
        ax.axhline(y,color='white',lw=4 if y==4.5 else 1.5)
    fig.text(.06,.311,'固定起步后，再压缩参考轨迹有多少收益？',fontsize=14,weight='bold')
    notes=[('参考时长乐观上限',stats['locked_ceiling_ms'],'部分物理约束放宽后的上限'),
           ('本轮实际求得的参考压缩量',stats['raw_reference_gain_ms'],'5 个候选均通过动力学检查'),
           ('保留质量门槛后的预测停稳收益',stats['retained_model_gain_ms'],'3 条通过筛选，2 条沿用原方案')]
    for x,(title,val,sub) in zip((.06,.355,.67),notes):
        fig.text(x,.246,title,fontsize=10.5,color='#456276')
        fig.text(x,.174,f'{val:.1f} ms',fontsize=18,weight='bold',color='#086e63')
        fig.text(x,.129,sub,fontsize=9.5,color='#456276')
    fig.text(.06,.048,'各列独立取中位数，不能横向相加。上表为既有 AirSim 日志，下方为离线计算。典型采样间隔约 21 ms。',fontsize=9.5,color='#556F83')
    fig.savefig(DEST/'time_budget.png',dpi=155)
    plt.close(fig)


if __name__=='__main__':
    data,stats=aggregate()
    plot(data,stats)
    write_json(DEST/'report_sources.json',[provenance(p) for p in
        [Path(__file__).resolve(),DEST/'paired_budget.csv',DEST/'paired_summary.json',DEST/'time_budget.png',
         DEST/'locked/results.csv',DEST/'bounds_meta.json',DEST/'summary.json']])
