"""Locate the original training workflows and check their material requirements."""
import argparse,json,os,runpy,sys
from pathlib import Path

ROOT=Path(__file__).resolve().parent
RESEARCH=ROOT/'training/research'
ENTRY={'direct':'13_*/20261105_selected10k/code/train13.py',
       'dense':'14_*/20261106_selected10k/code/dense14.py',
       'closure':'15B_*/20261108_development/code/trainB.py',
       'local':'15B_*/20261108_development/code/train_localB.py'}


def main(args):
    if not args.project_root:
        for name,pattern in ENTRY.items():
            entry,=RESEARCH.glob(pattern)
            print(name,entry.relative_to(ROOT).as_posix())
        print('Full training requires the complete experimental materials. See training/README.md.')
        return
    project=Path(args.project_root).resolve()
    entries=list(project.glob(ENTRY[args.family]))
    if len(entries)!=1:raise FileNotFoundError(f'Training entry is missing in {project}: {ENTRY[args.family]}')
    required=json.loads((ROOT/'training/required_materials.json').read_text(encoding='utf-8'))
    patterns=required['common']+required[args.family]
    missing=[pattern for pattern in patterns if not any(project.glob(pattern))]
    for item in missing:print('MISSING',item)
    print(f'Checked {len(patterns)} material categories. Missing: {len(missing)}.')
    if missing:raise SystemExit(2)
    if not args.execute:
        print('Input layout check complete. Training was not started.')
        return
    os.environ['PYTHONDONTWRITEBYTECODE']='1'
    sys.dont_write_bytecode=True
    entry=entries[0]
    sys.path.insert(0,str(entry.parent))
    sys.argv=[str(entry)]
    if args.family=='closure':sys.argv+=['full']
    runpy.run_path(str(entry),run_name='__main__')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--family',choices=list(ENTRY),default='direct')
    parser.add_argument('--project-root',help='Working copy of the full experiment directory with code, data and frozen protocol files')
    parser.add_argument('--execute',action='store_true',help='Run the original training entry after checking input categories')
    main(parser.parse_args())
