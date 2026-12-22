"""Run the actual detector and segmenter on recorded RGB-D; never connect CAN."""
import argparse
import json
from pathlib import Path
import numpy as np
from multiclass_grasp import MultiClass


def main():
    p=argparse.ArgumentParser();p.add_argument('--frame',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--category',choices=['auto','takeout_bag','bottle','package'],default='auto');p.add_argument('--click',type=int,nargs=2)
    args=p.parse_args();analyzer=MultiClass()
    try:
        with np.load(args.frame,allow_pickle=False) as z:frame={k:z[k].copy() for k in z.files}
        result=analyzer.analyze(frame,args.output,args.category,args.click,offline=True)
        print(json.dumps({k:result[k] for k in ['observation_id','selection','candidate','reasons','run']},ensure_ascii=False,indent=2))
    finally:analyzer.close()


if __name__=='__main__':main()
