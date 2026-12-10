"""Prepare disjoint, reproducible stratified Covertype samples for RF experiments."""
from pathlib import Path
import gzip, zipfile, json, hashlib
import numpy as np
ROOT=Path(__file__).resolve().parent
archive=ROOT/'data/raw/covertype.zip'
with zipfile.ZipFile(archive) as z:
 name=next(n for n in z.namelist() if n.endswith('covtype.data.gz'))
 with z.open(name) as packed, gzip.GzipFile(fileobj=packed) as raw:
  data=np.loadtxt(raw,delimiter=',',dtype=np.int32)
assert data.shape==(581012,55), data.shape
assert set(np.unique(data[:,-1]))==set(range(1,8))
rng=np.random.default_rng(20261021)
pools=[]; tests=[]
for label in range(1,8):
 ids=np.flatnonzero(data[:,-1]==label); rng.shuffle(ids)
 n=round(len(ids)*.2); tests.append(ids[:n]); pools.append(ids[n:])
def subset(pools,n):
 assert 0 < n <= sum(len(a) for a in pools), 'Insufficient rows'
 weights=np.array([len(a) for a in pools]); exact=n*weights/weights.sum()
 counts=np.floor(exact).astype(int)
 for i in np.argsort(-(exact-counts))[:n-counts.sum()]: counts[i]+=1
 return np.concatenate([a[:k] for a,k in zip(pools,counts)])
out=ROOT/'data/prepared'; out.mkdir(exist_ok=True)
header=','.join([f'x{i}' for i in range(1,55)]+['label'])
manifest={'source':'https://archive.ics.uci.edu/dataset/31/covertype','credit':'Blackard (1998), UCI Covertype, CC BY 4.0','seed':20261021,'archive_sha256':hashlib.sha256(archive.read_bytes()).hexdigest(),'rows':len(data),'features':54,'classes':7,'files':{}}
sets={'test_5000':subset(tests,5000),'train_1000':subset(pools,1000),'train_5000':subset(pools,5000),'train_10000':subset(pools,10000),'train_50000':subset(pools,50000)}
# Preserve the original test set and existing training samples.
test_ids = sets['test_5000']

# Append unused reserved samples after the original training pool.
expanded_pools = [
 np.concatenate([pool, reserved[~np.isin(reserved, test_ids)]])
 for pool, reserved in zip(pools, tests)
]

sets['train_100000'] = subset(pools, 100000)
sets['train_500000'] = subset(expanded_pools, 500000)

for name, ids in sets.items():
 expected = int(name.rsplit('_', 1)[1])
 assert len(ids) == expected, (name, len(ids), expected)
 assert len(np.unique(ids)) == expected, f'Duplicate rows: {name}'
for name,ids in sets.items():
 if name.startswith('train'): assert not np.intersect1d(ids,test_ids).size
 np.savetxt(out/(name+'.csv'),data[ids],fmt='%d',delimiter=',',header=header,comments='')
 np.savetxt(out/(name+'.row_ids.txt'),ids,fmt='%d')
 manifest['files'][name]={'rows':len(ids),'class_counts':dict(zip(map(str,range(1,8)),map(int,np.bincount(data[ids,-1],minlength=8)[1:])))}
(out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
print(json.dumps(manifest,indent=2))
