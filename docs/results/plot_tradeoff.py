"""Parse the ten archived Markdown rows; plot mean vs worst window return.
python docs/results/plot_tradeoff.py
"""
import csv
from decimal import Decimal
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
def read_report(path):
    lines=[x for x in path.read_text(encoding='utf-8').splitlines() if x.startswith('|')]
    header=[x.strip() for x in lines[0].strip('|').split('|')]
    return [dict(zip(header,[v.strip() for v in x.strip('|').split('|')])) for x in lines[2:] if len(x.strip('|').split('|'))==len(header)]
def main():
    rows=read_report(ROOT/'docs/results/legacy-experiments.md')
    assert len(rows)==10
    best_return=max(rows,key=lambda r:Decimal(r['portfolio_return']))
    best_robust=max(rows,key=lambda r:Decimal(r['robust_score']))
    assert best_return['experiment_name']=='precision_gate_only+softmax_top5'
    assert best_robust['experiment_name']=='rank_gate+risk_adjusted_top5'
    with (ROOT/'docs/results/legacy-summary.tsv').open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],delimiter='\t',lineterminator='\n');w.writeheader();w.writerows(rows)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    names={f.name for f in font_manager.fontManager.ttflist}
    font=next(n for n in ('Microsoft YaHei','Noto Sans CJK SC','SimHei') if n in names)
    plt.rcParams.update({'font.family':font,'axes.unicode_minus':False})
    fig,ax=plt.subplots(figsize=(11,6.5),dpi=160,facecolor='white')
    fig.subplots_adjust(left=.12,right=.96,top=.79,bottom=.22)
    fig.text(.07,.92,'最高平均收益与最高综合分来自不同方案',size=24,weight='bold',color='#102B43')
    fig.text(.07,.855,'工程仓历史报告 · 10 组配置 · 每个点是一种完整配置',size=13,color='#476079')
    for r in rows:
        x,y=(float(Decimal(r[k])*100) for k in ('worst_window_score','portfolio_return'))
        color,marker,size=('#AE460E','o',145) if r is best_return else ('#006E70','D',125) if r is best_robust else ('#98ABBA','o',55)
        ax.scatter(x,y,c=color,marker=marker,s=size,zorder=3,edgecolors='white')
        if r is best_return: ax.annotate('平均收益最高\n2.52% / 最差 −6.30%',(x,y),xytext=(15,-28),textcoords='offset points',color=color,fontsize=13)
        if r is best_robust: ax.annotate('综合分最高\n1.78% / 最差 −4.56%',(x,y),xytext=(-10,40),ha='right',textcoords='offset points',color=color,fontsize=13,arrowprops={'arrowstyle':'-','color':color})
    ax.set(xlim=(-6.65,-4.1),ylim=(1.2,2.9),xlabel='最差窗口收益（%） → 损失较小',ylabel='平均窗口收益（%）')
    ax.spines[['top','right']].set_visible(False);ax.grid(alpha=.18)
    fig.text(.07,.10,'橙色：precision_gate_only + softmax_top5    青绿：rank_gate + risk_adjusted_top5',fontsize=11,color='#476079')
    fig.text(.07,.05,'综合分为 robust_score；最差窗口收益不等于最大回撤。缺逐折上游训练截止日期，折外性未确认。',fontsize=11,color='#476079')
    out=ROOT/'docs/figures/validation-tradeoff.png';fig.savefig(out,facecolor='white');plt.close(fig)
    print('PASS 10 configurations; return leader:',best_return['portfolio_return'],'robust leader:',best_robust['robust_score'])
if __name__=='__main__': main()
