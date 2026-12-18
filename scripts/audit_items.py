# deep audit of items.jsonl, run from the research folder: python scripts/audit_items.py
# writes data/audit_flags.json (every automatic signal) and prints a summary
import json,re,collections,statistics
from pathlib import Path
import numpy as np
import scipy.sparse as sp

ROOT=Path(__file__).resolve().parent.parent
items=[json.loads(l) for l in open(ROOT/'data'/'items.jsonl',encoding='utf-8') if l.strip()]

AR=re.compile('[\u0600-\u06FF\u0750-\u077F]')
D=str.maketrans('۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩','01234567890123456789')
PASHTO_LET=re.compile('[ټډړښځڼګڅڇږۍې]')       # urdu never uses these
SINDHI_LET=re.compile('[ٻڀٽڦڄڃڍڌڏڊڳڱڻ]')
OTHER=re.compile('[\u0900-\u097F\u4e00-\u9fff\u3040-\u30ff\u0400-\u04FF]')
HEH=re.compile('\u0647')                      # arabic heh, urdu writes ہ or ھ
PASHTO_FW=set('د په چې دا هغه کې سره لکه خلک شوي دي يې له ته نه'.split())
FW=set('ہے ہیں کی کے کا کو میں سے نے پر اور یہ وہ تھا تھی تھے ہو ہوں گا گی گے بھی نہیں ایک جو کہ لیے لئے کر کیا تو اس ان ہم آپ'.split())
NUMW=set('صفر ایک دو تین چار پانچ چھ چھے سات آٹھ نو دس گیارہ بارہ تیرہ چودہ پندرہ سولہ سترہ اٹھارہ انیس بیس اکیس بائیس تئیس چوبیس پچیس چھبیس ستائیس اٹھائیس انتیس تیس چالیس پچاس ساٹھ ستر اسی نوے سو ہزار لاکھ کروڑ آدھا آدھی آدھے نصف تہائی چوتھائی دگنا دگنی تگنا ڈیڑھ ڈھائی پون سوا'.split())

def urtok(t): return re.findall(r'[\u0600-\u06FF0-9]+',t.translate(D))
def entok(t): return re.findall(r"[a-z0-9']+",t.lower())
def nnum(x): return str(float(x)).rstrip('0').rstrip('.') if '.' in x else (x.lstrip('0') or '0')
def nums(t):
    t=t.translate(D); t=re.sub(r'(?<=\d)[,،٬](?=\d{3})','',t)
    return collections.Counter(nnum(x) for x in re.findall(r'\d+(?:\.\d+)?',t))

fields=[]
for i in items:
    if i['task']=='nli':
        for f in ('premise','hypothesis'): fields.append(dict(id=i['id'],task='nli',f=f,en=i['en'][f],ur=i['ur'][f],ro=i['roman'].get(f,'')))
    else:
        fields.append(dict(id=i['id'],task='math',f='question',en=i['en']['question'],ur=i['ur']['question'],ro=i['roman'].get('question','')))

sig=collections.defaultdict(list)
def add(x,sev,txt): sig[x['id']+'|'+x['f']].append([sev,txt])

rat=[len(x['ur'].replace(' ',''))/max(1,len(x['en'].replace(' ',''))) for x in fields if len(x['en'])>=8]
med=statistics.median(rat); mad=statistics.median([abs(r-med) for r in rat])*1.4826

for x in fields:
    en,ur,ro=x['en'],x['ur'],x['ro']; ut=urtok(ur)
    if PASHTO_LET.search(ur) or SINDHI_LET.search(ur): add(x,3,'pashto or sindhi letters')
    pw=sum(1 for w in re.findall(r'[\u0600-\u06FF]+',ur) if w in PASHTO_FW); hh=len(HEH.findall(ur))
    if pw>=3 or (pw>=2 and hh>=2) or hh>=4: add(x,3,f'pashto function words {pw}, arabic heh {hh}')
    if OTHER.search(ur): add(x,3,'other script in ur')
    if len(ut)>=4 and not any(w in FW for w in ut): add(x,1,'no urdu function words')
    if re.search(r' {4,}',ur): add(x,1,'whitespace run')
    if x['task']=='nli':
        big=collections.Counter(zip(ut,ut[1:]))
        if big and max(big.values())>=3 and len(ut)>=8: add(x,2,'repeated bigram')
    if len(en)>=8:
        z=(len(ur.replace(' ',''))/max(1,len(en.replace(' ','')))-med)/mad
        if abs(z)>3.5: add(x,2,f'length z {z:.1f}')
    ne,nu=nums(en),nums(ur); miss=ne-nu
    if miss and sum(1 for w in ut if w in NUMW)<sum(miss.values()): add(x,3 if x['task']=='math' else 2,f'EN numbers missing in UR {dict(miss)}')
    if ro.strip():
        if AR.search(ro): add(x,2,'roman has arabic script')
        rw,uw=len(ro.split()),len(ur.split())
        if uw>=4 and (rw/uw>1.45 or rw/uw<0.7): add(x,2,f'roman/ur word ratio {rw/uw:.2f}')
        if nu and nums(ro)!=nu: add(x,2,'roman digits differ from ur')
    else: add(x,3,'roman empty')

# same english field with different urdu translations
g=collections.defaultdict(list)
for x in fields:
    if x['task']=='nli': g[(x['f'],x['en'].strip())].append(x)
for v in g.values():
    if len(v)>1 and len({y['ur'].strip() for y in v})>1:
        for y in v: add(y,1,'same EN field has different UR translations')

# --- alignment: model 1 both directions, held out in 5 folds
nli=[x for x in fields if x['task']=='nli']; N=len(nli)
E=[entok(x['en']) for x in nli]; U=[urtok(x['ur']) for x in nli]
def vocab(S):
    v={}
    for s in S:
        for w in s: v.setdefault(w,len(v)+1)
    return v
ev,uv=vocab(E),vocab(U); NE,NU=len(ev)+1,len(uv)+1
Ei=[[0]+[ev[w] for w in s] for s in E]; Ui=[[0]+[uv[w] for w in s] for s in U]
ftype=np.array([0 if x['f']=='premise' else 1 for x in nli])
fold=np.random.RandomState(7).randint(0,5,N)
def train(src,tgt,Ns,Nt,idx):
    t_i=[];s_i=[];sent=[]
    for n,s in enumerate(idx):
        for w in tgt[s][1:]:
            for e in src[s]: t_i.append(w);s_i.append(e);sent.append(n)
    t_i,s_i,sent=map(np.array,(t_i,s_i,sent))
    uniq,inv=np.unique(t_i*Ns+s_i,return_inverse=True)
    t=np.full(len(uniq),1.0/Nt)
    _,sinv=np.unique(sent*Nt+t_i,return_inverse=True)
    for _ in range(8):
        c=t[inv]/np.bincount(sinv,weights=t[inv])[sinv]
        cnt=np.bincount(inv,weights=c); ss=uniq%Ns
        t=cnt/np.bincount(ss,weights=cnt,minlength=Ns)[ss]
    return uniq,t
def logp(src,Ns,Nt,uniq,t):
    r=[];c=[];v=[]
    for j,s in enumerate(src):
        for e in s: r.append(e);c.append(j);v.append(1.0/len(s))
    M=sp.csr_matrix((v,(r,c)),shape=(Ns,N))
    T=sp.csr_matrix((t,(uniq//Ns,uniq%Ns)),shape=(Nt,Ns))
    return np.log(np.maximum((T@M).toarray(),1e-7))
def ranks(ur_of=None):
    rf=np.zeros(N); rr=np.zeros(N)
    for fo in range(5):
        tr=[i for i in range(N) if fold[i]!=fo]; te=[i for i in range(N) if fold[i]==fo]
        Pf=logp(Ei,NE,NU,*train(Ei,Ui,NE,NU,tr))
        Pr=logp(Ui,NU,NE,*train(Ui,Ei,NU,NE,tr))
        for i in te:
            j=i if not ur_of or i not in ur_of else ur_of[i]
            cand=np.where(ftype==ftype[i])[0]
            if len(Ui[j])>1:
                sc=Pf[Ui[j][1:],:].mean(axis=0); rf[i]=(sc[cand]>=sc[i]).sum()/len(cand)
            if len(Ei[i])>1:
                sc=Pr[Ei[i][1:],:].mean(axis=0); rr[i]=(sc[cand]>=sc[j]).sum()/len(cand)
    return rf,rr
rf,rr=ranks(); comb=np.maximum(rf,rr)
for i,x in enumerate(nli):
    if comb[i]>=0.05: add(x,3 if comb[i]>=0.3 else 2,f'alignment rank {comb[i]:.2f}')

# how good is the alignment check? give 200 random fields the urdu of another field and see if it gets caught
r=np.random.RandomState(3); pick=r.choice(N,200,replace=False); ov={}
for i in pick: ov[i]=int(r.choice([j for j in range(N) if ftype[j]==ftype[i] and j!=i]))
sf,sr=ranks(ov)
caught=np.mean([max(sf[i],sr[i])>=0.05 or abs((len(nli[ov[i]]['ur'].replace(' ',''))/max(1,len(nli[i]['en'].replace(' ',''))) - med)/mad)>3.5 for i in pick])

json.dump(dict(sig),open(ROOT/'data'/'audit_flags.json','w',encoding='utf-8'),ensure_ascii=False,indent=1)
sev=collections.Counter(max(s for s,_ in v) for v in sig.values())
print('fields audited',len(fields),'| fields with any signal',len(sig),'| by max severity',dict(sev))
print('alignment check caught',round(caught,3),'of 200 simulated mismatches')
