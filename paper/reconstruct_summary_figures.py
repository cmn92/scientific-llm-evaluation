"""Reconstruct summary figures from the reported verified counts (not raw logs).
The rolling curve is deliberately not generated: use the original plotting script.
"""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
OUT=Path(__file__).resolve().parent/'figures'/'controlled_grpo'; OUT.mkdir(parents=True,exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'savefig.dpi':300})
colors=['#9ca3af','#3973ac','#21867a']; labels=['Base model','Binary GRPO','Graded GRPO']
def save(fig,name):
    fig.tight_layout(); fig.savefig(OUT/(name+'.pdf'),bbox_inches='tight'); plt.close(fig)
fig,ax=plt.subplots(figsize=(6.5,3.1)); x=np.arange(2)
for i,(values,col,lab) in enumerate(zip([[39,17],[41,16],[51,19]],colors,labels)):
    b=ax.bar(x+(i-1)*.24,values,.24,label=lab,color=col,edgecolor='black',linewidth=.4); ax.bar_label(b,fmt='%.0f%%',padding=3,fontsize=9)
ax.set_xticks(x,['Validation\n(familiar templates)','Fresh test\n(unseen templates)']);ax.set_ylim(0,65);ax.yaxis.set_major_formatter(PercentFormatter());ax.set_ylabel('Strict accuracy');ax.legend(loc='upper right',fontsize=8,frameon=False);ax.grid(axis='y',alpha=.15);save(fig,'figure_01_final_accuracy')
fig,ax=plt.subplots(figsize=(6.5,2.4)); left=np.zeros(2)
for vals,c,l in [([63,115],colors[2],'Finite nonzero'),([137,84],'#bfc5cd','Zero'),([0,1],'#a33b3b','Nonfinite')]:
    ax.barh([0,1],vals,left=left,color=c,label=l,edgecolor='white');
    for i,v in enumerate(vals):
        if v>=10:ax.text(left[i]+v/2,i,f'{v} ({v/200:.1%})',ha='center',va='center',fontsize=9,color='white' if l=='Finite nonzero' else 'black')
        elif v:ax.annotate('1',xy=(200,i),xytext=(205,i),va='center',fontsize=9,color=c)
    left+=vals
ax.set_yticks([0,1],labels[1:]);ax.invert_yaxis();ax.set_xlim(0,212);ax.set_xlabel('Recorded training steps');ax.legend(loc='upper center',bbox_to_anchor=(.5,-.23),ncol=3,frameon=False,fontsize=9);save(fig,'figure_02_gradient_availability')
fig,ax=plt.subplots(figsize=(6.5,3.0));x=np.arange(5)
for i,vals in enumerate([[499,0,0,0,301],[176,11,105,220,288]]):
    pct=np.array(vals)/8;b=ax.bar(x+(i-.5)*.34,pct,.34,color=colors[i+1],label=labels[i+1],edgecolor='black',linewidth=.4);ax.bar_label(b,labels=[f'{v:.1f}%' if v else '' for v in pct],padding=3,fontsize=8)
ax.set_xticks(x,['0','0.10','0.25','0.50','1.00']);ax.set_ylim(0,75);ax.yaxis.set_major_formatter(PercentFormatter());ax.set_xlabel('Assigned training reward');ax.set_ylabel('Completions');ax.legend(frameon=False);ax.grid(axis='y',alpha=.15);save(fig,'figure_03_reward_distribution')
topics=['Areal mass density conversion','Background corrected count rate','Hydrostatic pressure','Independent joint probability','Limiting reactant product','Mixed solution concentration','Sample variance measurements','Spring potential energy','Volumetric flow conversion','Weighted measurement mean']
m=np.array([[20,0,20],[0,0,0],[0,0,0],[100,100,100],[0,0,0],[0,0,0],[20,20,30],[0,0,10],[0,10,0],[30,30,30]])
fig,ax=plt.subplots(figsize=(6.5,4.2));im=ax.imshow(m,cmap='Blues',vmin=0,vmax=100,aspect='auto');ax.set_xticks(range(3),labels);ax.set_yticks(range(10),topics,fontsize=9)
for i in range(10):
    for j in range(3):ax.text(j,i,f'{m[i,j]}%',ha='center',va='center',color='white' if m[i,j]>=60 else 'black',fontsize=9)
fig.colorbar(im,ax=ax,shrink=.8,label='Strict accuracy (%)');save(fig,'figure_05_unseen_topic_accuracy')
