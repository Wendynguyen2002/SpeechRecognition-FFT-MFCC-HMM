"""Diagnostic figure: waveform, short-time energy, and the active speech interval."""
import argparse
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from speechlab.data import read_wav
from speechlab.features import frame_signal, segment_speech, FRAME, HOP


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--wav',type=Path,required=True)
    p.add_argument('--out',type=Path,default=Path('results/bt1/vad_energy_debug.png'))
    args=p.parse_args()
    y=read_wav(args.wav)
    f=frame_signal(y)
    e=np.mean(f*f,axis=1)
    th=np.percentile(e,10)+.12*(np.max(e)-np.percentile(e,10))
    start,end=segment_speech(y)
    a=start+(end-start)//3
    b=start+2*(end-start)//3
    fig,ax=plt.subplots(2,1,sharex=True,figsize=(10,5))
    ax[0].plot(np.arange(len(y))/16000,y,lw=.7)
    ax[0].set_ylabel('Wave amplitude')
    ax[1].plot((np.arange(len(e))*HOP+FRAME/2)/16000,e,label='STE',lw=1.2)
    ax[1].axhline(th,color='crimson',linestyle='--',label=f'Threshold={th:.3g}')
    ax[1].set(ylabel='Short-time energy',xlabel='Time (seconds)')
    ax[1].legend()
    for aa in ax:
        aa.axvspan(start/16000,end/16000,color='orange',alpha=.12,label='Detected vowel')
        aa.axvspan(a/16000,b/16000,color='green',alpha=.20,label='Stable middle third')
    fig.suptitle(f'VAD diagnostic: {args.wav.parent.name}/{args.wav.name}')
    fig.tight_layout();args.out.parent.mkdir(parents=True,exist_ok=True);fig.savefig(args.out,dpi=170)
    plt.close(fig)
    print(args.out)

if __name__=='__main__':main()
