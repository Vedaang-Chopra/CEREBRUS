"""Recreate figures from docs/RESULTS.md, Nov 30 2026; not raw-item analysis."""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
P=Path(__file__).parent/'figures'; P.mkdir(exist_ok=True)
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'figure.dpi':140})
def save(fig,name):
    fig.tight_layout();fig.savefig(P/(name+'.pdf'),bbox_inches='tight');plt.close(fig)
r=np.arange(1,6); full=np.array([54,58.2,62.3,61.5,62.1]); fc=np.array([2338,3285,4241,5186,6136]);
fig,ax=plt.subplots(figsize=(5.3,2.1));ax.plot(r,full,'o-');ax.set(xlabel='Recurrent passes R',ylabel='Macro accuracy (%)',xticks=r,ylim=(50,65));ax2=ax.twinx();ax2.plot(r,fc/1000,'s--',color='tab:orange');ax2.set_ylabel('Total TFLOPs/item');ax2.spines['right'].set_visible(True);ax.legend(['Accuracy'],loc='lower right');ax2.legend(['Cost'],loc='upper left');save(fig,'loops')
names=['ScreenSpot','MMStar','MathVista','CLEVR','VSR','GQA','OCRBench','TextVQA','AI2D','DocVQA','ChartQA','POPE'];g=np.array([18,11.7,10.9,9.4,7,5.5,3.1,2.1,1.6,1.2,0,-.8]);lo=np.array([9.4,4.7,3.1,1.6,.8,0,-1.6,-2.3,-3.1,-3.8,-5.5,-3.9]);hi=np.array([26.6,18.8,19.5,17.2,14.1,10.9,7.8,6.9,6.2,7.5,5.5,2.3]);fig,ax=plt.subplots(figsize=(5.3,2.65));y=np.arange(len(g));ax.errorbar(g,y,xerr=[g-lo,hi-g],fmt='o',capsize=2);ax.axvline(0,ls='--',color='.5');ax.set(yticks=y,yticklabels=names,xlabel='R3 minus R1 (percentage points)');ax.invert_yaxis();save(fig,'loop_gains')
methods=['Lowres','DivPrune','ReDiPrune','CRISP-Lite','Uniform','Random','VisionZip','Text mean'];acc=np.array([[44.9,51.6,51.6],[39.4,46.1,51.5],[39.2,46.5,50.1],[36.7,43.2,48.2],[37.8,44,48.3],[37.4,45.2,51.2],[37.4,44.6,48],[34.1,40.7,46.6]]);fig,ax=plt.subplots(figsize=(5.3,2.7));x=np.arange(len(methods));
for j,k in enumerate([25,50,75]):ax.bar(x+(j-1)*.24,acc[:,j],.24,label=f'{k}%')
ax.axhline(54,ls='--',color='.3',label='Full R1');ax.set(xticks=x,xticklabels=methods,ylabel='Macro accuracy (%)',ylim=(0,60));ax.tick_params(axis='x',rotation=28);ax.legend(ncol=4,loc='upper center',bbox_to_anchor=(.5,1.18));save(fig,'compression')
A=np.array([[44.9,46.8,48.2,48.9,49.6],[51.6,54.5,57.6,58.2,57.9],[51.6,57.3,58.6,59.1,60.1],full]);D=np.array([[39.4,42,43.6,43.7,42.7],[46.1,48,49.9,49.4,49.2],[51.5,53.9,56.1,56.6,56.6],full]);C=np.array([[1381.4,2027.6,2681.8,3323.3,3973.4],[1688.7,2434.5,3179.9,3929.7,4683],[2000.4,2844.4,3690.4,4535.5,5386.8],fc]);DC=np.array([[1743.6,2388.2,3031.5,3678.9,4325.7],[1941.9,2686.7,3430.6,4178.3,4930.8],[2138.8,2983.2,3831.6,4678,5530],fc]);fig,axs=plt.subplots(1,2,figsize=(5.3,2.05),layout='constrained');
for ax,m,title in zip(axs,[A,D],['Lowres','DivPrune']):
 im=ax.imshow(m,vmin=38,vmax=63,cmap='Blues',aspect='auto');ax.set(xticks=range(5),xticklabels=r,yticks=range(4),yticklabels=['.25','.50','.75','1.0'],xlabel='R',title=title)
 for i in range(4):
  for j in range(5):ax.text(j,i,f'{m[i,j]:.1f}',ha='center',va='center',fontsize=8,color='white' if m[i,j]>54 else 'black')
axs[0].set_ylabel('Target fraction k');fig.savefig(P/'joint.pdf',bbox_inches='tight');plt.close(fig)
fig,ax=plt.subplots(figsize=(5.3,2.35));
for i,k in enumerate([.25,.5,.75]):ax.plot(C[i]/1000,A[i],'o-',label=f'Lowres {k:g}');ax.plot(DC[i]/1000,D[i],'x--',label=f'DivPrune {k:g}')
ax.plot(fc/1000,full,'ks-',label='Full');ax.scatter([4.241],[62.3],s=80,facecolors='none',edgecolors='black');ax.set(xlabel='Total TFLOPs/item',ylabel='Macro accuracy (%)');ax.legend(ncol=2,fontsize=7,loc='lower right');save(fig,'cost')
fig,ax=plt.subplots(figsize=(5.3,2.1));q=['Lowres','DivPrune','Global only','Random crop','Noun crop','Attention crop','Oracle crop','Local only'];v=[52.9,42.4,38.8,39.4,39.4,45.6,51.2,17.5];ax.barh(np.arange(8),v);ax.set(yticks=range(8),yticklabels=q,xlabel='Mean accuracy (%)',xlim=(0,60));ax.invert_yaxis();save(fig,'qafe')
fig,ax=plt.subplots(figsize=(5.3,1.95));v=[(4,66.1,'Fixed R4'),(1.14,69.6,'Oracle'),(2.36,64.1,'Repeat'),(1.13,61.3,'Entropy'),(1.11,60.9,'Top-1'),(2.09,62.9,'KL')];
for x,y,l in v:ax.scatter(x,y);ax.annotate(l,(x,y),xytext=(4,3 if l!='Top-1' else -9),textcoords='offset points',fontsize=8)
ax.set(xlabel='Mean passes',ylabel='Accuracy (%)',xlim=(.8,4.6),ylim=(59,72));save(fig,'stopping')
