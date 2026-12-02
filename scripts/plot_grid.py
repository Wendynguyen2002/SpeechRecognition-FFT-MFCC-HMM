"""Visualize all GMM-HMM CV results without inventing scores."""
import argparse
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--csv',type=Path,default=Path('results/bt3/grid_search.csv'))
    p.add_argument('--out',type=Path,default=Path('results/bt3/grid_accuracy.png'))
    args=p.parse_args()
    with args.csv.open(newline='',encoding='utf8') as f:rows=list(csv.DictReader(f))
    scores={(int(r['n_mfcc']),int(r['n_states']),int(r['n_mixes'])):float(r['mean_cv_accuracy']) for r in rows}
    matrix=np.array([[scores.get((d,s,m),np.nan) for s in (3,4,5) for m in (1,2,3)] for d in (13,26,39)])
    fig,ax=plt.subplots(figsize=(12,3.6))
    img=ax.imshow(np.ma.masked_invalid(matrix),vmin=0,vmax=1,cmap='YlGnBu',aspect='auto')
    ax.set_yticks(range(3),['13 MFCC','26 MFCC','39 MFCC'])
    ax.set_xticks(range(9),[f'{s} states\n{m} mixes' for s in (3,4,5) for m in (1,2,3)])
    for i in range(3):
        for j in range(9):
            if np.isfinite(matrix[i,j]):ax.text(j,i,f'{matrix[i,j]*100:.1f}%',ha='center',va='center',fontsize=9,color='black' if matrix[i,j]<.72 else 'white')
    ax.set_title(f'BT3: Speaker-disjoint Cross-Validation accuracy ({np.isfinite(matrix).sum()}/27 configs)')
    fig.colorbar(img,ax=ax,label='Validation accuracy',shrink=.85)
    fig.tight_layout();args.out.parent.mkdir(parents=True,exist_ok=True);fig.savefig(args.out,dpi=170);plt.close(fig)
    print(args.out)

if __name__=='__main__':main()
