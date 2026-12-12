"""Compare UTF-8 text files and export reports."""
import argparse
import csv
import json
from pathlib import Path
from checker import scan


def export(report, folder):
    folder = Path(folder); folder.mkdir(parents=True,exist_ok=True)
    (folder/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    with (folder/'report.csv').open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(report['results'][0]))
        writer.writeheader()
        for row in report['results']:
            writer.writerow({k: ("'"+v if isinstance(v,str) and v.lstrip().startswith(('=','+','-','@')) else v) for k,v in row.items()})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--query',type=Path,required=True)
    parser.add_argument('--sources',type=Path,nargs='+',required=True)
    parser.add_argument('--threshold',type=float,default=75)
    parser.add_argument('--out',type=Path,default=Path('outputs/custom'))
    args=parser.parse_args()
    try:
        if len({p.name for p in args.sources}) != len(args.sources):
            raise ValueError('Reference filenames must be unique.')
        def read(p):
            if p.stat().st_size>32000: raise ValueError('Input file too large.')
            return p.read_text(encoding='utf-8')
        report=scan(read(args.query),{p.name:read(p) for p in args.sources},args.threshold)
        export(report,args.out)
        print(json.dumps(report,ensure_ascii=False,indent=2))
    except (ValueError,OSError) as exc:
        parser.exit(2,f'Error: {exc}\n')

if __name__=='__main__': main()
