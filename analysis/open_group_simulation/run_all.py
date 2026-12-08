import sys, json, os, time
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent))
from open_group import *
from multiprocessing import Pool
MU, f11, fx, des, con = setup()
def work(draw):
    try:
        return run_draw(draw, MU, f11, des)
    except Exception as e:
        return [dict(draw=draw, status='error', reason=repr(e))]
if __name__ == '__main__':
    outp = OUT + 'open_group_runs.jsonl'
    done = set()
    if os.path.exists(outp):
        for l in open(outp):
            done.add(json.loads(l)['draw'])
    draws = [d for d in con.draw.tolist() if d not in done]
    print('to run', len(draws), flush=True)
    t = time.time()
    with Pool(2) as p, open(outp, 'a') as fh:
        for i, rows in enumerate(p.imap_unordered(work, draws)):
            for r in rows:
                fh.write(json.dumps(r) + '\n')
            fh.flush()
            if i % 10 == 0: print(i, time.time() - t, flush=True)
    print('done', time.time() - t)
