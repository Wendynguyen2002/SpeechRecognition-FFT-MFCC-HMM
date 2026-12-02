"""CLI: python run.py --data Dataset_vowels --task all --quick-bt3"""
import argparse
import logging
from pathlib import Path
from speechlab.data import load_manifest
from speechlab.experiments import inspect,run_bt1,run_bt2,run_bt3

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--data',type=Path,required=True,help='Folder containing NguyenAmHuanLuyen-16k and NguyenAmKiemThu-16k')
    p.add_argument('--task',choices=['bt1','bt2','bt3','all'],default='all')
    p.add_argument('--output',type=Path,default=Path('results'))
    p.add_argument('--folds',type=int,default=4)
    p.add_argument('--em-iterations',type=int,default=15)
    p.add_argument('--quick-bt3',action='store_true',help='SMOKE TEST: just 13 MFCC/3 states/1 mix; NOT the full BT3 grid')
    args=p.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(levelname)s %(message)s',handlers=[logging.StreamHandler(),logging.FileHandler(args.output/'run.log',encoding='utf8')])
    tr=load_manifest(args.data/'NguyenAmHuanLuyen-16k');te=load_manifest(args.data/'NguyenAmKiemThu-16k')
    inspect(tr,te,args.output)
    logging.info('Loaded %d train from %d speakers and %d test from %d speakers',len(tr),len({r.speaker for r in tr}),len(te),len({r.speaker for r in te}))
    if args.task in ('all','bt1'):run_bt1(tr,te,args.output/'bt1')
    if args.task in ('all','bt2'):run_bt2(tr,te,args.output/'bt2')
    if args.task in ('all','bt3'):run_bt3(tr,te,args.output/'bt3',args.folds,args.em_iterations,args.quick_bt3)

if __name__=='__main__':main()
