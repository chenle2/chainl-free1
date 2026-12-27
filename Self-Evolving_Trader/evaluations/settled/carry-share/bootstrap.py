from study import *
import csv
def intervals():
    a=list(csv.reader((OUT/"restarts-detail.csv").open(encoding="utf-8-sig")))[1:]
    output=[]
    for name in NAMES:
        sel=[v for v in a if v[0]==name and v[1].startswith("1-") and v[4]=="0"]
        group={label:sorted([v for v in sel if v[5]==label],key=lambda row:row[2]) for label in (CONTROL,"7日线性","7日强弱")}
        ref=group[CONTROL]
        assert all(a[3]==b[2] for a,b in zip(ref,ref[1:])) and len(ref)==59
        for label,sequence in group.items():
            if label==CONTROL:continue
            assert [r[2:4] for r in ref]==[r[2:4] for r in sequence]
            days=np.array([float(v[6]) for v in ref])
            pair=np.array([float(x[7])-float(b[7]) for x,b in zip(sequence,ref)])
            impact=days*pair
            overall=impact.sum()/days.sum()
            removed=(impact.sum()-impact)/(days.sum()-days)
            for block in (1,3,6):
                rng=np.random.default_rng(19260314)
                idx=rng.integers(0,len(ref),(20000,(len(ref)+block-1)//block))
                samples=((idx[:,:,None]+np.arange(block))%len(ref)).reshape(20000,-1)[:,:len(ref)]
                dist=impact[samples].sum(1)/days[samples].sum(1)
                output.append([name,label,block,len(pair),int(sum(pair>0)),float(np.median(pair)),overall,min(removed),max(removed),*np.quantile(dist,[.025,.5,.975]),np.mean(dist>0)])
                if block==3:print("finish",name[-10:],label,*np.round([overall,min(removed),*np.quantile(dist,[.025,.975]),np.mean(dist>0)],4))
    write_csv(OUT/"month-blocks.csv",["模型","方案","重采样区块月数","非重叠月数","优于基准月数","配对每小时增益中位数","按时长加权每小时增益","留一月后最小值","留一月后最大值","区块重采样2.5%分位","中位数","区块重采样97.5%分位","重采样增益为正比例"],output)
if __name__=='__main__':
    intervals()

