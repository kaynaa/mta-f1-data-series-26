import pandas as pd
D='MTA DA Datasets/datasets/'
r=pd.read_csv(D+'races.csv');res=pd.read_csv(D+'results.csv',na_values=r'\N');p=pd.read_csv(D+'prices.csv');c=pd.read_csv(D+'constructors.csv')
print(r[r.year>=2026][['raceId','round','name','date','circuitId']].to_string())
print(r[r.name.str.contains('Vegas')][['raceId','year','date','circuitId']])
x=res.merge(r[['raceId','year','round']],on='raceId')
x26=x[x.year==2026]
print('2026 races with results', x26.raceId.nunique())
t=x26.groupby('driverId').agg(pts=('points','sum'),n=('raceId','count'),avgpos=('positionOrder','mean'),cons=('constructorId','last')).reset_index().merge(p[['driverId','price','surname']],on='driverId',how='left').merge(c[['constructorId','name']],left_on='cons',right_on='constructorId')
t['ppr']=t.pts/t.n; t['ppr_per_usd']=t.ppr/t.price
print(t.sort_values('ppr_per_usd',ascending=False).to_string())
print(res.source.value_counts())
