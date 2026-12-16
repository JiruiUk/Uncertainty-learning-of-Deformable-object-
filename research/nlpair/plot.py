"""Read-only rendering of the audited comparisons."""
import argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter,MaxNLocator
from pathlib import Path
import json


def figure(r):
    ink,muted,grid='#162f42','#455f74','#d7e2e9'
    colors=['#007369','#2066a9','#b84720']
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'text.color':ink,
        'axes.labelcolor':muted,'xtick.color':muted,'ytick.color':muted,'axes.edgecolor':grid,
        'axes.spines.right':False,'axes.spines.left':False,'axes.spines.top':False})
    fig=plt.figure(figsize=(14.6,9.7))
    fig.text(.066,.947,'What limits localization of a buried inclusion?',fontsize=21,weight='bold')
    fig.text(.066,.905,'24 paired backgrounds   /   12 balanced contacts at 5 mm   /   Newton observations   /   frozen inference model',fontsize=12,color=muted)
    ax=[fig.add_axes([l,b,.364,.224]) for b in (.55,.185) for l in (.10,.586)]
    names=['A    Raw response per unit log contrast','B    Measured signal along the predicted direction',
           'C    Raw two-inclusion superposition error','D    Lateral position, 6× contrast at 10 mm']
    for a,title in zip(ax,names):
        a.set_axisbelow(True)
        a.grid(axis='y',color=grid,lw=.8)
        a.tick_params(length=0,pad=6)
        a.set_title(title,loc='left',pad=14,weight='bold',size=12.8)
        a.yaxis.set_major_locator(MaxNLocator(5))
        a.margins(y=.15)
    def series(a,points,x,c,label=None,line='-',fmt='o'):
        m=np.array([v['mean'] for v in points])
        v=np.array([v['ci'] for v in points]).T
        a.errorbar(x,m,yerr=np.abs(v-m),color=c,marker=fmt,ms=6.5,capsize=3,lw=2,
                   elinewidth=1.45,ls=line,label=label)
    for i,z in enumerate(('0','10','20')):
        row=r['contrast'][z]
        for a,k in zip(ax[:2],('unit','alpha')):
            series(a,[row[k+f] for f in ('2','6','18')],np.arange(3)+.066*(i-1),
                   colors[i],z+' mm',fmt=['o','s','^'][i])
            a.set_xticks([0,1,2],['2×','6×','18×'])
            a.set_xlim(-.28,2.28)
            a.set_xlabel('Stiffness relative to local background',labelpad=7)
    ax[0].set_ylabel('Whitened response / log ratio')
    ax[0].set_ylim(bottom=0)
    ax[1].axhline(1,color=ink,ls='--',lw=1)
    ax[1].set_ylabel('Signed gain α')
    fig.legend(*ax[0].get_legend_handles_labels(),loc='upper left',bbox_to_anchor=(.057,.886),
               ncol=3,frameon=False,title=None,handlelength=2.6,columnspacing=2.4)
    fig.text(.385,.86,'Depth of A below the top face',color=muted)
    a=ax[2]
    for i,z in enumerate(('0','10','20')):
        series(a,[r['contrast'][z]['interaction']],[i],colors[i],line='none')
    a.set_xticks(range(3),['0 mm','10 mm','20 mm'])
    a.set_xlabel('Depth below top face, both blocks at 6×',labelpad=7)
    a.axhline(.1,color=ink,lw=1,ls='--')
    a.set_ylim(bottom=0)
    a.set_xlim(-.4,2.4)
    a.set_ylabel('Residual / combined signal')
    a.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
    a=ax[3]
    q=r['spatial']['AB10']
    keys=['full','ols','hr','hc','known','unknown']
    series(a,[q[name+'_acc'] for name in keys],np.arange(6),colors[1])
    a.set_xticks(range(6),['Pixels','OLS','H + R','H + P','Model\ncenter','Unknown\nbackground'],size=10.1)
    a.set_ylim(min(.475,min(q[k+'_acc']['ci'][0] for k in keys)-.05),1.04)
    a.axhline(.5,color=ink,lw=1,ls='--')
    a.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
    a.set_ylabel('Two-choice accuracy')
    a.set_xlim(-.32,5.37)
    fig.text(.066,.083,'A–C    Repeated identical presses varied as much as the weak 2× signal at 10 mm. Raw norms alone cannot establish nonlinear material effects.',size=10.35)
    fig.text(.066,.050,'D    Both candidate locations and contrast are supplied. Accuracy assumes fixed Newton readouts with camera noise only.',size=10.35)
    fig.text(.066,.017,'All intervals use 24 paired backgrounds and 10,000 bootstrap draws. Dashed lines mark unit gain, the 10% raw residual criterion and chance.',size=10.25,color=muted)
    return fig


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('output',type=Path)

    args=parser.parse_args()
    source=Path(__file__).resolve().parents[2]/'results'/'nlpair'/'result.json'
    data=json.loads(source.read_text(encoding='utf8'))
    with args.output.open('xb') as out:
        figure(data['steps']['12']).savefig(out,format='png',dpi=152)
