"""Independent KV-write fusion confirmation; identical budget and outputs."""
import argparse
from pathlib import Path

from benchmark_ouro_core_gain import arms as gain_arms, finalize
from benchmark_ouro_joint_core import main as core_main


def arms(root):
    choices={s['name']:s for s in gain_arms(root)}
    def kv(base,name):
        return {**base,'name':name,'env':{**base['env'],'LOOPSPEC_OURO_FUSED_ROPE_KV':'1'}}
    return [choices['loopspec_rope'],kv(choices['loopspec_rope'],'loopspec_rope_kv'),
        choices['joint_rope_io'],kv(choices['joint_rope_io'],'joint_rope_kv')]


def main():
    parser=argparse.ArgumentParser(add_help=False)
    parser.add_argument('--root','--output',dest='root',type=Path,required=True)
    args,_=parser.parse_known_args()
    try: core_main(arm_builder=lambda:arms(args.root))
    finally:
        if (args.root/'summary.json').exists(): finalize(args.root)


if __name__=='__main__': main()
