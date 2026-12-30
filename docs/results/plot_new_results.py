"""Verify archived New scores and redraw the historical weekly result figure.

Run from any directory. No market data, training, or external source is needed.
"""
import csv
import re
from decimal import Decimal
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    with (HERE / 'new-weekly-scores.tsv').open(encoding='utf-8', newline='') as f:
        rows = list(csv.DictReader(f, delimiter='\t'))
    original = (HERE / 'new-weight-records.txt').read_text(encoding='utf-8').splitlines()
    assert len(rows) == 12
    assert len({(r['test_start'], r['strategy']) for r in rows}) == 12
    for row in rows:
        assert original[int(row['source_line']) - 1].strip() == row['score']
        dates = next(re.findall(r'\d{4}-\d{2}-\d{2}', line) for line in
                     reversed(original[:int(row['source_line'])]) if '训练集日期范围' in line)
        assert dates == [row[k] for k in ('train_start','train_end','test_start','test_end')]
    defaults = sorted((r for r in rows if r['strategy']=='default'), key=lambda r:r['test_start'])
    selected = next(r for r in defaults if r['test_start']=='2026-06-15')
    assert Decimal(selected['score']) == Decimal('0.15065719531615607')

    import matplotlib as mpl
    mpl.use('Agg')
    from matplotlib import pyplot as plt, font_manager
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    cjk = next((f for f in ('Microsoft YaHei','Noto Sans CJK SC','Source Han Sans SC','SimHei') if f in fonts),None)
    assert cjk, 'Install a Chinese font before rendering.'
    mpl.rcParams.update({'font.family':cjk,'axes.unicode_minus':False})
    ink,teal,muted,grid='#102B43','#007C83','#516779','#E2EBF0'
    fig=plt.figure(figsize=(9,9),dpi=180,facecolor='#FAFCFD')
    fig.text(.075,.95,'HS300 / NEW · 历史本地评分',size=19,color=ink,weight='bold')
    fig.text(.075,.855,f"{Decimal(selected['score']):.6f}",size=48,color=teal,weight='bold')
    fig.text(.075,.808,'默认权重 0.4 / 0.3 / 0.2 / 0.1 / 0',size=16,color=ink)
    fig.text(.075,.775,'测试区间 2026-06-15 — 06-19',size=15,color=muted)

    ax=fig.add_axes([.28,.425,.62,.26],facecolor='#FAFCFD')
    order=['default','balanced','aggressive','equal']
    labels=['默认组合','折中组合','激进组合','等权对照']
    week={r['strategy']:r for r in rows if r['test_start']=='2026-06-15'}
    values=[float(week[s]['score']) for s in order]
    ax.barh(range(4),values,height=.55,color=[teal,'#9BAFBD','#9BAFBD','#9BAFBD'],zorder=3)
    for y,v in enumerate(values):ax.text(v+.004,y,f'{v:.6f}',va='center',size=14,color=ink)
    ax.set_yticks(range(4),labels,size=15);ax.invert_yaxis()
    ax.set_xlim(0,.255);ax.set_xticks([0,.1,.2]);ax.tick_params(labelsize=13,length=0,pad=8)
    ax.set_title('同周四种权重方案',loc='left',size=18,color=ink,pad=18)
    ax.set_xlabel('本地得分',size=14,color=muted)
    ax.grid(axis='x',color=grid,zorder=0)
    for spine in ax.spines.values():spine.set_visible(False)

    ax2=fig.add_axes([.13,.125,.77,.17],facecolor='#FAFCFD')
    v=[float(r['score']) for r in defaults]
    ax2.plot(range(3),v,color=teal,lw=2.5,marker='o',ms=8)
    for x,y in enumerate(v):ax2.text(x,y+.015,f'{y:.6f}',ha='center',size=14,color=teal,weight='bold')
    ax2.set_xticks(range(3),['06/01—05','06/08—12','06/15—19'],size=14)
    ax2.set_xlim(-.3,2.3);ax2.set_ylim(0,.21);ax2.set_yticks([0,.1,.2])
    ax2.set_title('默认组合在三个测试周的记录',loc='left',size=18,color=ink,pad=14)
    ax2.tick_params(length=0,pad=8,labelsize=13);ax2.grid(axis='y',color=grid)
    for spine in ax2.spines.values():spine.set_visible(False)
    fig.text(.075,.037,'来源：New / 回测记录.txt · 12 条原始记录\n各周独立评分，不连接为净值；该记录不代表比赛最终成绩。',size=12.5,color=muted)
    output=HERE.parent/'figures/new-weekly-scores.png'
    fig.savefig(output,dpi=180,facecolor=fig.get_facecolor(),metadata={'Source':'new-weekly-scores.tsv; new-weight-records.txt'})
    plt.close(fig)
    print('PASS: 12 values and dates agree with archived source; saved',output.name)


if __name__=='__main__':
    main()
