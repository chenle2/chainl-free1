from launches import *
if __name__=='__main__':
    p=E/"live/staggered"
    trial=read(p/"trial.json")
    versions=trial["versions"]
    jobs=[(p,g,5)for g in versions]
    with ProcessPoolExecutor(max_workers=8,mp_context=get_context("spawn"))as pool:
        records=list(pool.map(launch_one,jobs))
    combine(records,"staggered",5,list(versions),versions)
