"""Regenerate figures using a verified source-data archive and isolated style contexts."""
import argparse, hashlib, json, os, sys, tempfile, runpy, warnings
from pathlib import Path
from zipfile import ZipFile
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source_zip',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--font-dir',type=Path)
    parser.add_argument('--part',choices=['all','main','supp'],default='all')
    parser.add_argument('--select',nargs='+',help="Optional panel files, e.g. 3 4 S17 S20")
    args=parser.parse_args()
    source=args.source_zip.resolve()
    output=args.output.resolve()
    output.mkdir(parents=True,exist_ok=True)
    import matplotlib as mpl
    mpl.use('Agg')
    from matplotlib import font_manager as fm, pyplot as plt
    if args.font_dir:
        for file in args.font_dir.glob('*.ttf'):fm.fontManager.addfont(str(file))
    if not any(x.name=='Liberation Sans' for x in fm.fontManager.ttflist):warnings.warn("Install Liberation Sans to match the typeset figures.")
    scripts=Path(__file__).resolve().parent
    origin=Path.cwd()
    fonts=fm.fontManager.ttflist[:]
    default=mpl.rcParamsDefault['text.hinting']
    with tempfile.TemporaryDirectory(prefix='sigorigin-figures-') as tmp, ZipFile(source) as z:
        root=Path(tmp)
        for row in json.loads((scripts/'figure_inputs.json').read_text(encoding='utf-8-sig')):
            target=(root/row['project_path']).resolve()
            if root not in target.parents:raise ValueError("invalid figure path")
            target.parent.mkdir(parents=True,exist_ok=True)
            raw=(scripts/row['code']).read_bytes() if 'code' in row else z.read(row['source_member'])
            if hashlib.sha256(raw).hexdigest()!=row['sha256']:raise ValueError('Input changed: '+row['project_path'])
            target.write_bytes(raw)
        os.environ.update(NEUTIFN_ROOT=str(root),NEUTIFN_DATA=str(root/'data'),NEUTIFN_SUPP_OUT=str(output),SIGORIGIN_SOURCE_DATA=str(source))
        sys.dont_write_bytecode=True
        os.chdir(root)
        allnums=[str(i) for i in range(1,7)]+['S'+str(i) for i in range(1,21)]
        if args.select and set(args.select)-set(allnums):raise ValueError(args.select)
        try:
            for part, normal, ids in [('main',True,['1','3','4']),('main',False,['2','5','6']),('supp',False,['S'+str(i) for i in range(1,20)]),('supp',True,['S20'])]:
                if args.part not in ('all',part):continue
                nums=[n for n in ids if not args.select or n in args.select]
                if not nums:continue
                fm.fontManager.ttflist=[t for t in fonts if normal or t.name!='Arial']
                fm.fontManager._findfont_cached.cache_clear()
                mpl.rcParamsDefault['text.hinting']=default if normal else 'none'
                script=scripts/('make_'+part+'_figures.py')
                sys.argv=[str(script),str(output)]
                m=runpy.run_path(str(script),run_name='revision_draw')
                m['style']()
                if part=='supp' and not normal:
                    # Saved letter anchors in points from the approved layout, not data positions.
                    xy={1:{'a':3.433125},5:{'d':296.7267},12:{'a':12.3535},14:{'a':17.987,'b':140.866311}}
                    original=m['finish']
                    def finish(fig,n):
                        for tag,point in xy.get(n,{}).items():
                            letters=[v for v in fig.texts if getattr(v,'_is_letter',False) and v.get_text()==tag]
                            if not letters:continue
                            a=letters[0]
                            current=a.get_position()[0]*fig.get_figwidth()*72.
                            change=point-current
                            if abs(change)>1:continue
                            a.set_x(point/(fig.get_figwidth()*72.))
                            for ax in fig.axes:
                                v=ax._left_title
                                if v.get_text():
                                    xx=v.get_transform().transform(v.get_position())[0]/fig.dpi*72
                                    if abs(xx-current-13)<.01:v.set_x(v.get_position()[0]+change*fig.dpi/72/ax.bbox.width)
                        return original(fig,n)
                    m['restyle'].__globals__['finish']=finish
                for n in nums:
                    if part=='main':m['finish'](m['make_fig'+n](),'Figure_'+n)
                    else:plt.close(m['FIGS'][int(n[1:])]())
        finally:
            os.chdir(origin)
            fm.fontManager.ttflist=fonts
            mpl.rcParamsDefault['text.hinting']=default
if __name__=='__main__':main()
