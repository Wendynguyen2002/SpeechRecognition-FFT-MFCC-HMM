"""Use an existing BT3 model to classify one previously unseen WAV, without training."""
import argparse
import json
from pathlib import Path
import joblib
from speechlab.data import read_wav
from speechlab.features import mfcc_frames
from speechlab.hmm import predict_hmm


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--wav',type=Path,required=True)
    p.add_argument('--model-dir',type=Path,default=Path('results/bt3'))
    args=p.parse_args()
    config=json.loads((args.model_dir/'best_config.json').read_text(encoding='utf8'))
    models=joblib.load(args.model_dir/'hmm_models.joblib')
    x=mfcc_frames(read_wav(args.wav),dims=int(config['n_mfcc']),whole_word=True)
    label,scores=predict_hmm(x,models)
    print(json.dumps({'file':str(args.wav),'prediction':label,'log_likelihoods':scores},ensure_ascii=False,indent=2))

if __name__=='__main__':main()
