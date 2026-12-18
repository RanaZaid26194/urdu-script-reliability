# swaps the broken xnli items listed in data/audit_confirmed.json (tier_a) for new ones
# new item = same label, next row in the same seeded shuffle that build_dataset.py used,
# and it has to pass the same audit checks. writes everything to data/fixed/
import json,re,random,hashlib,collections,statistics
from pathlib import Path
import numpy as np,scipy.sparse as sp,pyarrow.parquet as pq

ROOT=Path(__file__).resolve().parent.parent
DATA=ROOT/'data'; OUT=DATA/'fixed'; OUT.mkdir(exist_ok=True)
SEED=20261212                      # same as build_dataset.py
LABELS=['entailment','neutral','contradiction']
COUNTS={0:334,1:333,2:333}
MIN_URDU_FRAC=0.9

def arabic_frac(t):
    l=[c for c in t if c.isalpha()]
    return 0.0 if not l else sum(1 for c in l if '\u0600'<=c<='\u06FF')/len(l)
def rd(p): return json.load(open(p,encoding='utf-8'))

ur=pq.read_table(DATA/'xnli_ur_test.parquet').to_pydict(); en=pq.read_table(DATA/'xnli_en_test.parquet').to_pydict()
labels=ur['label']
cand=[i for i in range(len(labels)) if arabic_frac(ur['premise'][i])>=MIN_URDU_FRAC and arabic_frac(ur['hypothesis'][i])>=MIN_URDU_FRAC]
rng=random.Random(SEED)
buckets={k:[] for k in COUNTS}
for p,i in enumerate(cand): buckets[labels[i]].append(p)
orders={}
for k in COUNTS:
    pool=buckets[k][:]; rng.shuffle(pool); orders[k]=[cand[p] for p in pool]

items=[json.loads(l) for l in open(DATA/'items.jsonl',encoding='utf-8') if l.strip()]
byid={x['id']:x for x in items}
nli_ids={int(x['id'].split('-')[1]) for x in items if x['task']=='nli'}
assert sorted(nli_ids)==sorted(i for k in COUNTS for i in orders[k][:COUNTS[k]]), 'sampler does not reproduce items.jsonl'
conf=rd(DATA/'audit_confirmed.json')
bad=sorted(i for grp in conf['tier_a'].values() for i in grp)
need=collections.defaultdict(list)
for b in bad: need[byid[b]['gold']].append(b)

# ---- audit machinery (same checks as audit_items.py, applied to candidates)
D=str.maketrans('۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩','01234567890123456789')
pool_c=[]
for k in COUNTS:
    unused=[i for i in orders[k] if i not in nli_ids]
    pool_c+=unused[:len(need[k])*5+8]
badset=set(bad); fields=[]
for x in items:
    if x['task']!='nli' or x['id'] in badset: continue
    for f in ('premise','hypothesis'): fields.append(dict(id=x['id'],f=f,en=x['en'][f],ur=x['ur'][f],cand=False))
for i in pool_c:
    for f in ('premise','hypothesis'): fields.append(dict(id=f'nli-{i:04d}',f=f,en=en[f][i],ur=ur[f][i],cand=True))
entok=lambda t:re.findall(r"[a-z0-9']+",t.lower()); urtok=lambda t:re.findall(r'[\u0600-\u06FF0-9]+',t.translate(D))
N=len(fields); E=[entok(x['en']) for x in fields]; U=[urtok(x['ur']) for x in fields]
def vocab(S):
    v={}
    for s in S:
        for w in s: v.setdefault(w,len(v)+1)
    return v
ev,uv=vocab(E),vocab(U); NE,NU=len(ev)+1,len(uv)+1
Ei=[[0]+[ev[w] for w in s] for s in E]; Ui=[[0]+[uv[w] for w in s] for s in U]
ftype=np.array([0 if x['f']=='premise' else 1 for x in fields]); tr=[i for i in range(N) if not fields[i]['cand']]
def train(src,tgt,Ns,Nt,idx):
    t_i=[];s_i=[];sent=[]
    for n,s in enumerate(idx):
        for w in tgt[s][1:]:
            for e in src[s]: t_i.append(w);s_i.append(e);sent.append(n)
    t_i,s_i,sent=map(np.array,(t_i,s_i,sent))
    uniq,inv=np.unique(t_i*Ns+s_i,return_inverse=True)
    t=np.full(len(uniq),1.0/Nt); _,sinv=np.unique(sent*Nt+t_i,return_inverse=True)
    for _ in range(8):
        c=t[inv]/np.bincount(sinv,weights=t[inv])[sinv]; cnt=np.bincount(inv,weights=c); ss=uniq%Ns
        t=cnt/np.bincount(ss,weights=cnt,minlength=Ns)[ss]
    return uniq,t
def logp(src,Ns,Nt,uniq,t):
    r=[];c=[];v=[]
    for j,s in enumerate(src):
        for e in s: r.append(e);c.append(j);v.append(1.0/len(s))
    M=sp.csr_matrix((v,(r,c)),shape=(Ns,N)); T=sp.csr_matrix((t,(uniq//Ns,uniq%Ns)),shape=(Nt,Ns))
    return np.log(np.maximum((T@M).toarray(),1e-7))
Pf=logp(Ei,NE,NU,*train(Ei,Ui,NE,NU,tr)); Pr=logp(Ui,NU,NE,*train(Ui,Ei,NU,NE,tr))
rank=np.zeros(N); good=set(tr)
for i in range(N):
    if not fields[i]['cand']: continue
    comp=[j for j in range(N) if ftype[j]==ftype[i] and (j in good or j==i)]
    a=Pf[Ui[i][1:],:].mean(axis=0) if len(Ui[i])>1 else np.zeros(N)
    b=Pr[Ei[i][1:],:].mean(axis=0) if len(Ei[i])>1 else np.zeros(N)
    rank[i]=max((a[comp]>=a[i]).sum()/len(comp),(b[comp]>=b[i]).sum()/len(comp))
rat=[len(f['ur'].replace(' ',''))/max(1,len(f['en'].replace(' ',''))) for f in fields if not f['cand'] and len(f['en'])>=8]
med=statistics.median(rat); mad=statistics.median([abs(r-med) for r in rat])*1.4826
FOREIGN=re.compile('[ټډړښځڼګڅڇږۍېٻڀٽڦڄڃڍڌڏڊڳڱڻ]|[\u0900-\u097F\u4e00-\u9fff\u0400-\u04FF]'); HEH=re.compile('\u0647')
PFW=set('د په چې دا هغه کې سره لکه خلک شوي دي يې له ته نه'.split())
FW=set('ہے ہیں کی کے کا کو میں سے نے پر اور یہ وہ تھا تھی تھے ہو ہوں گا گی گے بھی نہیں ایک جو کہ لیے لئے کر کیا تو اس ان ہم آپ'.split())
NUMW=set('صفر ایک دو تین چار پانچ چھ سات آٹھ نو دس گیارہ بارہ تیرہ چودہ پندرہ سولہ سترہ اٹھارہ انیس بیس تیس چالیس پچاس ساٹھ ستر اسی نوے سو ہزار لاکھ کروڑ آدھا نصف تہائی چوتھائی دگنا ڈیڑھ ڈھائی'.split())
def nnum(x): return str(float(x)).rstrip('0').rstrip('.') if '.' in x else (x.lstrip('0') or '0')
def nums(t):
    t=t.translate(D); t=re.sub(r'(?<=\d)[,،٬](?=\d{3})','',t); return collections.Counter(nnum(x) for x in re.findall(r'\d+(?:\.\d+)?',t))
def reject(i):
    f=fields[i]; u,e=f['ur'],f['en']; ut=urtok(u); why=[]
    if FOREIGN.search(u): why.append('foreign letters')
    if sum(1 for w in re.findall(r'[\u0600-\u06FF]+',u) if w in PFW)>=2 or len(HEH.findall(u))>=2: why.append('pashto words')
    if len(ut)>=6 and not any(w in FW for w in ut): why.append('no urdu function words')
    if re.search(r' {4,}',u): why.append('whitespace run')
    big=collections.Counter(zip(ut,ut[1:]))
    if big and max(big.values())>=3 and len(ut)>=8: why.append('repeated bigram')
    if len(e)>=8 and abs((len(u.replace(' ',''))/len(e.replace(' ',''))-med)/mad)>3.0: why.append('length outlier')
    miss=nums(e)-nums(u)
    if miss and sum(1 for w in ut if w in NUMW)<sum(miss.values()): why.append('numbers missing')
    if rank[i]>=0.05: why.append(f'alignment {rank[i]:.2f}')
    if len(ut)<2: why.append('too short')
    return why
by_cand=collections.defaultdict(dict)
for i,f in enumerate(fields):
    if f['cand']: by_cand[f['id']][f['f']]=i
chosen={}; rejected=[]
for k in COUNTS:
    queue=[i for i in pool_c if labels[i]==k]; qi=0
    for b in need[k]:
        while True:
            c=queue[qi]; qi+=1; cid=f'nli-{c:04d}'
            why=[f'{f}:{w}' for f,i in by_cand[cid].items() for w in reject(i)]
            if why: rejected.append(dict(id=cid,label=LABELS[k],reasons=why)); continue
            chosen[b]=cid; break

# ---- build new files
old_human=rd(DATA/'human_sample.json'); human_ids_old={x['id'] for x in old_human}
def new_item(i,human):
    meta={'orig_index':i,'label_name':LABELS[labels[i]],'script_purity':round(min(arabic_frac(ur['premise'][i]),arabic_frac(ur['hypothesis'][i])),3)}
    if human: meta['human_validation']=True
    return {'id':f'nli-{i:04d}','task':'nli','source':'xnli','gold':labels[i],
            'en':{'premise':en['premise'][i],'hypothesis':en['hypothesis'][i]},
            'ur':{'premise':ur['premise'][i],'hypothesis':ur['hypothesis'][i]},
            'roman':{'premise':'','hypothesis':''},'meta':meta}
new=[]
for b,cid in chosen.items(): new.append(new_item(int(cid.split('-')[1]),b in human_ids_old))
keep=[x for x in items if x['id'] not in badset]
nli_all=sorted([x for x in keep if x['task']=='nli']+new,key=lambda x:x['meta']['orig_index'])
math_all=[x for x in keep if x['task']=='math']
final=nli_all+math_all
assert len(final)==1250 and sum(1 for x in final if x['task']=='nli')==1000
assert collections.Counter(x['gold'] for x in final if x['task']=='nli')=={0:334,1:333,2:333}
with open(OUT/'items.jsonl','w',encoding='utf-8') as f:
    for x in final: f.write(json.dumps(x,ensure_ascii=False)+'\n')
def remap(ids): return sorted(chosen.get(i,i) for i in ids)
cot=remap(rd(DATA/'cot_ids.json')); tmp=remap(rd(DATA/'temp_ids.json'))
assert len(cot)==450 and len(tmp)==200
json.dump(cot,open(OUT/'cot_ids.json','w'),indent=0); json.dump(tmp,open(OUT/'temp_ids.json','w'),indent=0)
fid={x['id']:x for x in final}
hum=[]
for x in old_human:
    i=chosen.get(x['id'],x['id']); y=fid[i]
    hum.append({k:y[k] for k in ('id','task','en','ur','meta')}|{'roman_human':dict.fromkeys(y['ur'],'')})
assert len(hum)==150
json.dump(hum,open(OUT/'human_sample.json','w',encoding='utf-8'),ensure_ascii=False,indent=1)
json.dump([x['id'] for x in hum],open(OUT/'human_ids.json','w'),indent=0)
# roman cache from the roman text already in items.jsonl, so old items keep their exact roman text
cache={}; clash=0
for x in final:
    for f,t in x['ur'].items():
        r=x['roman'].get(f,'')
        if not r: continue
        h=hashlib.sha1(t.encode('utf-8')).hexdigest()
        if h in cache and cache[h][1]!=r: clash+=1
        cache.setdefault(h,(t,r))
with open(OUT/'roman_cache_qwen35.jsonl','w',encoding='utf-8') as f:
    for h,(s,d) in cache.items(): f.write(json.dumps({'h':h,'src':s,'dst':d},ensure_ascii=False)+'\n')
cotset,tmpset,humset=set(rd(DATA/'cot_ids.json')),set(rd(DATA/'temp_ids.json')),human_ids_old
log=[dict(old=b,new=c,label=LABELS[byid[b]['gold']],reason=next(k for k,v in conf['tier_a'].items() if b in v),
          in_cot=b in cotset,in_temp=b in tmpset,in_human=b in humset) for b,c in sorted(chosen.items())]
json.dump(dict(rule='same label, next row of the seeded shuffle used by build_dataset.py, must pass audit checks',
               replacements=log,rejected_candidates=rejected,cache_rows=len(cache),cache_clashes=clash),
          open(OUT/'replacement_log.json','w',encoding='utf-8'),ensure_ascii=False,indent=1)
print('replaced',len(chosen),'| rejected candidates',len(rejected),'| cache rows',len(cache),'clashes',clash)
