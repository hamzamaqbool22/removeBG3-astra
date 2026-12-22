"""Compare segmentation options; preserve failed attempts and resume completed runs."""
import argparse
import csv
from datetime import datetime
from itertools import product
from pathlib import Path
import subprocess
import sys
import time
from common import ROOT, read_json, write_json

MODELS=('birefnet-general','u2net','u2netp')


def outcome(destination, code, elapsed=None):
    record=dict(exit_code=code,output=str(destination),status='failed',process_wall_seconds=elapsed)
    try:
        report=read_json(destination/'summary.json')
    except (OSError,ValueError) as error:
        record['error']=f'Missing/unreadable summary: {error}'
        return record
    record['reported_status']=report.get('status')
    if isinstance(report.get('wall_seconds'),(int,float)):
        record['wall_seconds']=report['wall_seconds']
    status=report.get('status')
    if code==0 and status=='complete' and 'wall_seconds' in record:
        record['status']='complete'
    else:
        record['error']=report.get('error') or f'Child exit {code}; summary status {status!r}, finalized timing present: {"wall_seconds" in record}'
        if code is not None and code<0:
            record['error']+=f'; child terminated by signal {-code}'
    return record


def persist(folder, source, records, args):
    write_json(folder/'comparison.json',dict(source_run=str(source),runs=records,
        settings=dict(all_pairs=args.all_pairs,include_cpu=args.include_cpu,limit=args.limit),
        note='Flux outputs reused; timings exclude Flux generation. Failed attempts retained. No automatic quality ranking.'))
    combined=[]
    for record in records:
        path=Path(record['output'])/'timings.csv'
        if record['status']!='complete' or not path.exists():
            continue
        with path.open() as f:
            for row in csv.DictReader(f):
                combined.append(dict(configuration=record['configuration'],run_wall_seconds=record.get('wall_seconds',''),**row))
    fields=list(dict.fromkeys(key for row in combined for key in row)) or ['configuration','run_wall_seconds']
    temp=folder/'comparison.csv.tmp'
    with temp.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields)
        writer.writeheader(); writer.writerows(combined)
    temp.replace(folder/'comparison.csv')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--reuse-run',type=Path,required=True)
    p.add_argument('--out',type=Path)
    p.add_argument('--resume',type=Path,help='Existing comparison folder; skip verified completed configurations')
    p.add_argument('--all-pairs',action='store_true')
    p.add_argument('--include-cpu',action='store_true')
    p.add_argument('--limit',type=int,default=1)
    args=p.parse_args()
    if args.limit<0 or (args.out and args.resume): p.error('Use nonnegative --limit and only one of --out/--resume')
    source=args.reuse_run.resolve()
    source_manifest=read_json(source/'manifest.json')
    folder=(args.resume or args.out or ROOT/'outputs/segmentation-comparisons'/datetime.now().strftime('%Y%m%d-%H%M%S-%f')).resolve()
    previous={}
    if args.resume:
        prior=read_json(folder/'comparison.json')
        if Path(prior['source_run']).resolve()!=source: p.error('Resume source run differs')
        settings=prior.get('settings')
        if settings and settings!=dict(all_pairs=args.all_pairs,include_cpu=args.include_cpu,limit=args.limit):
            p.error('Resume requires the same --limit/--all-pairs/--include-cpu settings')
        previous={r['configuration']:r for r in prior['runs']}
    else:
        folder.mkdir(parents=True,exist_ok=False)
    pairs=list(product(MODELS,repeat=2)) if args.all_pairs else [(m,m) for m in MODELS]+[('birefnet-general','u2netp')]
    configs=[('cuda',a,b) for a,b in pairs]
    if args.include_cpu: configs.append(('cpu','birefnet-general','birefnet-general'))
    records=list(previous.values())
    expected=source_manifest['cases'][:args.limit] if args.limit else source_manifest['cases']
    for device,original,generated in configs:
        name=f'{device}-{original}-{generated}'
        old=previous.get(name)
        candidate=Path(old['output']) if old else folder/name
        if args.resume and candidate.exists():
            try:
                manifest=read_json(candidate/'manifest.json')
            except (OSError,ValueError):
                manifest=None
            expected_config=(device,original,generated)
            actual=tuple((manifest or {}).get(k) for k in ('seg_device','original_seg_model','generated_seg_model'))
            if manifest is not None and (actual!=expected_config or [c['folder'] for c in manifest['cases']]!=[c['folder'] for c in expected]):
                p.error(f'Resume configuration/input selection differs for {name}')
            checked=outcome(candidate,old.get('exit_code',0) if old else 0)
            if checked['status']=='complete':
                checked['configuration']=name
                records=[r for r in records if r['configuration']!=name]+[checked]
                print('SKIPPING completed',name,flush=True)
                continue
        destination=folder/name
        attempt=1
        while destination.exists():
            destination=folder/f'{name}-retry-{attempt:02d}'
            attempt+=1
        log_path=folder/(destination.name+'.log')
        command=[sys.executable,str(Path(__file__).with_name('run.py')),'--reuse-run',str(source),
                 '--out',str(destination),'--seg-device',device,'--original-seg-model',original,
                 '--generated-seg-model',generated,'--limit',str(args.limit),'--keep-stages']
        print('COMPARING',name,flush=True)
        tick=time.perf_counter()
        with log_path.open('w') as log:
            code=subprocess.call(command,stdout=log,stderr=subprocess.STDOUT)
        record=outcome(destination,code,time.perf_counter()-tick)
        record.update(configuration=name,log=str(log_path))
        records=[r for r in records if r['configuration']!=name]+[record]
        persist(folder,source,records,args)
        print(name,record['status'],record.get('wall_seconds',record['process_wall_seconds']),'seconds',flush=True)
        if record['status']!='complete':
            print(record['error'],flush=True)
            print('Log tail:\n'+'\n'.join(log_path.read_text(errors='replace').splitlines()[-20:]),flush=True)
    persist(folder,source,records,args)
    print('Comparisons saved:',folder)
    return int(any(r.get('status')!='complete' for r in records))

if __name__=='__main__':
    sys.exit(main())
