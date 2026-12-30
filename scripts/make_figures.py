# makes the paper figures from outputs/summary.json and outputs/tokenizer_stats.json
# run from the research folder: python scripts/make_figures.py   -> paper/figures/*.pdf
import json,math,logging,sys,textwrap
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
logging.getLogger('matplotlib.font_manager').setLevel(logging.ERROR)

ROOT=Path(__file__).resolve().parent.parent
OUT=ROOT/'paper'/'figures'; OUT.mkdir(parents=True,exist_ok=True)
S=json.load(open(ROOT/'outputs'/'summary.json',encoding='utf-8'))
plt.rcParams.update({'font.family':'serif','font.serif':['Times New Roman','Liberation Serif','DejaVu Serif'],'mathtext.fontset':'stix',
                     'font.size':8,'axes.linewidth':0.6,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,
                     'xtick.major.width':0.6,'ytick.major.width':0.6,'xtick.major.size':2.5,'ytick.major.size':2.5})
COL={'en':'#4d4d4d','ur':'#3a6ea5','roman':'#c8702a'}
MK={'en':'o','ur':'s','roman':'^'}
NAME={'en':'EN','ur':'UR','roman':'RM'}
CONFIGS=[('Qwen/Qwen2.5-3B-Instruct',4,'Qwen2.5-3B 4-bit'),('Qwen/Qwen2.5-3B-Instruct',16,'Qwen2.5-3B 16-bit'),
         ('Qwen/Qwen2.5-7B-Instruct',4,'Qwen2.5-7B 4-bit'),('unsloth/Llama-3.2-3B-Instruct',16,'Llama-3.2-3B 16-bit'),
         ('NousResearch/Meta-Llama-3.1-8B-Instruct',4,'Llama-3.1-8B 4-bit')]
def g(m,b,task,prompt,script): return S['groups'][f'{m}|{b}|greedy|{task}|{prompt}|{script}']
def c(m,b,task,prompt): return S['contrasts'][f'{m}|{b}|greedy|{task}|{prompt}|roman-vs-ur']
def wilson(k,n,z=1.96):
    p=k/n; den=1+z*z/n; ctr=(p+z*z/(2*n))/den; h=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return ctr-h,ctr+h
def save(fig,name):
    fig.savefig(OUT/f'{name}.pdf',bbox_inches='tight'); fig.savefig(OUT/f'{name}.png',dpi=220,bbox_inches='tight'); plt.close(fig); print('wrote',name)
def tidy(ax,grid='y'):
    ax.set_axisbelow(True); ax.grid(axis=grid,lw=0.3,color='#d9d9d9')
def panel(ax,txt): ax.text(-0.02,1.04,txt,transform=ax.transAxes,fontsize=8.5,fontweight='bold',va='bottom',ha='right')
def short(lbl): return lbl.replace(' 4-bit','\n4-bit').replace(' 16-bit','\n16-bit')

def acc_dots(ax,task,prompt):
    off={'en':-0.22,'ur':0,'roman':0.22}
    for sc in ('en','ur','roman'):
        for i,(m,b,_) in enumerate(CONFIGS):
            gg=g(m,b,task,prompt,sc); lo,hi=gg['ci']
            ax.errorbar(i+off[sc],100*gg['acc'],yerr=[[100*(gg['acc']-lo)],[100*(hi-gg['acc'])]],fmt=MK[sc],color=COL[sc],ms=4.2,lw=0.9,capsize=1.6,capthick=0.7,mec=COL[sc])
    ax.set_xticks(range(len(CONFIGS))); ax.set_xticklabels([short(x[2]) for x in CONFIGS],fontsize=6.6)
    ax.set_xlim(-0.6,len(CONFIGS)-0.4); ax.set_ylabel('Accuracy (%)'); tidy(ax)
def legend(ax,loc='upper right'):
    h=[Line2D([],[],marker=MK[s],color=COL[s],ls='',ms=4.2,label=NAME[s]) for s in ('en','ur','roman')]
    ax.legend(handles=h,ncol=3,fontsize=6.8,frameon=False,loc=loc,handletextpad=0.2,columnspacing=1.0)

# ---- NLI direct
fig,(a,b2)=plt.subplots(1,2,figsize=(6.3,1.95),gridspec_kw={'width_ratios':[1.5,1]})
acc_dots(a,'nli','direct'); a.set_ylim(20,95); a.axhline(100/3,color='#999999',lw=0.5,ls=':'); legend(a,'upper right'); panel(a,'(a)')
for i,(m,bt,_) in enumerate(CONFIGS):
    cc=c(m,bt,'nli','direct'); n=cc['n']; k=cc['flips_a_right_b_wrong']+cc['flips_a_wrong_b_right']; lo,hi=wilson(k,n); p=k/n
    b2.errorbar(i,100*p,yerr=[[100*(p-lo)],[100*(hi-p)]],fmt='D',color='#7a4f9a',ms=3.8,lw=0.9,capsize=1.6,capthick=0.7)
    b2.text(i+0.12,100*p,f'{100*p:.1f}',fontsize=6.4,va='center',ha='left')
b2.set_xticks(range(len(CONFIGS))); b2.set_xticklabels([x[2] for x in CONFIGS],fontsize=6,rotation=30,ha='right',rotation_mode='anchor')
b2.set_xlim(-0.5,len(CONFIGS)-0.2); b2.set_ylim(0,50); b2.set_ylabel('UR vs RM flip rate (%)'); tidy(b2); panel(b2,'(b)')
fig.tight_layout(w_pad=1.0); save(fig,'fig_nli_direct')

# ---- math CoT
fig,(a,b2)=plt.subplots(1,2,figsize=(6.3,1.95),gridspec_kw={'width_ratios':[1.5,1]})
acc_dots(a,'math','cot'); a.set_ylim(0,105); panel(a,'(a)')
h=[Line2D([],[],marker=MK[k],color=COL[k],ls='',ms=4.2,label=NAME[k]) for k in ('en','ur','roman')]
a.legend(handles=h,ncol=3,fontsize=6.8,frameon=False,loc='lower right',bbox_to_anchor=(1.0,1.0),handletextpad=0.2,columnspacing=1.0)
for i,(m,bt,_) in enumerate(CONFIGS):
    r=g(m,bt,'math','cot','roman')['acc']/g(m,bt,'math','cot','ur')['acc']
    b2.plot(i,r,'^',color=COL['roman'],ms=4.4); b2.text(i+0.12,r,f'{r:.2f}',fontsize=6.4,va='center',ha='left')
b2.axhline(1.0,color='#999999',lw=0.6,ls='--'); b2.set_ylim(0,1.1); b2.set_xlim(-0.5,len(CONFIGS)-0.2)
b2.set_xticks(range(len(CONFIGS))); b2.set_xticklabels([x[2] for x in CONFIGS],fontsize=6,rotation=30,ha='right',rotation_mode='anchor')
b2.set_ylabel('RM accuracy / UR accuracy'); tidy(b2); panel(b2,'(b)')
fig.tight_layout(w_pad=1.0); save(fig,'fig_math_cot')

# ---- flip direction (appendix), dumbbell
fig,axs=plt.subplots(1,2,figsize=(6.3,2.1),sharey=True)
for ax,(task,prompt) in zip(axs,(('nli','direct'),('math','cot'))):
    for i,(m,bt,lab) in enumerate(CONFIGS):
        cc=c(m,bt,task,prompt); n=cc['n']; urf=cc['a']=='ur'
        u2r=100*(cc['flips_a_right_b_wrong'] if urf else cc['flips_a_wrong_b_right'])/n
        r2u=100*(cc['flips_a_wrong_b_right'] if urf else cc['flips_a_right_b_wrong'])/n
        ax.plot([r2u,u2r],[i,i],color='#bbbbbb',lw=1.0,zorder=1)
        ax.plot(u2r,i,'s',color=COL['ur'],ms=4.2,zorder=2); ax.plot(r2u,i,'^',color=COL['roman'],ms=4.4,zorder=2)
    ax.set_yticks(range(len(CONFIGS))); ax.set_yticklabels([x[2] for x in CONFIGS],fontsize=6.6); ax.set_xlabel('% of items'); tidy(ax,'x')
axs[0].invert_yaxis(); axs[0].set_xlim(0,None); axs[1].set_xlim(0,None); panel(axs[0],'(a)'); panel(axs[1],'(b)')
h=[Line2D([],[],marker='s',color=COL['ur'],ls='',ms=4.2,label='UR right, RM wrong'),Line2D([],[],marker='^',color=COL['roman'],ls='',ms=4.4,label='RM right, UR wrong')]
fig.legend(handles=h,ncol=2,fontsize=6.8,frameon=False,loc='lower center',bbox_to_anchor=(0.5,-0.1)); fig.tight_layout(w_pad=1.0); save(fig,'fig_flip_direction')

# ---- tokenizer cost
tsp=ROOT/'outputs'/'tokenizer_stats.json'
if tsp.exists():
    T=json.load(open(tsp,encoding='utf-8'))
    groups={'Qwen2.5 (3B, 7B)':[v for k,v in T.items() if isinstance(v,dict) and 'qwen' in k.lower()],'Llama (3.1, 3.2)':[v for k,v in T.items() if isinstance(v,dict) and 'llama' in k.lower()]}
    fig,ax=plt.subplots(figsize=(3.1,2.0)); w=0.25; names=list(groups); fill={'en':'#8c8c8c','ur':'#3a6ea5','roman':'#c8702a'}
    for j,sc in enumerate(('en','ur','roman')):
        vals=[sum(m[f'{t}|{sc}']['tokens_per_word'] for m in groups[f] for t in ('nli','math'))/(2*len(groups[f])) for f in names]
        ax.bar([i+(j-1)*w for i in range(len(names))],vals,w,color=fill[sc],lw=0,label=NAME[sc])
        for i,v in enumerate(vals): ax.text(i+(j-1)*w,v+0.05,f'{v:.2f}',ha='center',fontsize=6)
    ax.set_xticks(range(len(names))); ax.set_xticklabels(names,fontsize=7); ax.set_ylabel('Tokens per word'); ax.set_ylim(0,3.7); tidy(ax)
    ax.legend(ncol=3,fontsize=6.8,frameon=False,loc='upper left',handlelength=1.0,handletextpad=0.4,columnspacing=1.0); fig.tight_layout(); save(fig,'fig_tokenizer')

# ---- hand written roman urdu subset (150 items, direct prompting)
sys.path.insert(0, str(ROOT / 'scripts'))
try:
    import human_analysis
    HUM = human_analysis.compute(ROOT)
except Exception as e:
    HUM = None
    print('skipping the human figure:', e)
if HUM:
    fig,axs=plt.subplots(1,2,figsize=(6.3,1.95))
    shorts=[sh for _,sh in human_analysis.MODELS]
    series=(('acc_ur',COL['ur'],'s',-0.24,'UR'),('acc_rma',COL['roman'],'^',0,'RM auto'),('acc_rmh','#7a4f9a','D',0.24,'RM hand'))
    for ax,task,lab in ((axs[0],'nli','(a)'),(axs[1],'math','(b)')):
        for key,col,mk,dx,name in series:
            for i,sh in enumerate(shorts):
                v=HUM['cells'][f'{sh}|{task}']; lo,hi=v['ci_'+key[4:]]; y=v[key]
                ax.errorbar(i+dx,y,yerr=[[y-100*lo],[100*hi-y]],fmt=mk,color=col,ms=3.8,lw=0.8,capsize=1.4,capthick=0.6)
        ax.set_xticks(range(len(shorts))); ax.set_xticklabels([x[2] for x in CONFIGS],fontsize=5.8,rotation=30,ha='right',rotation_mode='anchor')
        ax.set_xlim(-0.6,len(shorts)-0.4); ax.set_ylim(0,100); ax.set_ylabel('Accuracy (%)' if task=='nli' else ''); tidy(ax); panel(ax,lab)
    hh=[Line2D([],[],marker=mk,color=col,ls='',ms=4,label=name) for _,col,mk,_,name in series]
    fig.tight_layout(w_pad=1.0)
    fig.legend(handles=hh,ncol=3,fontsize=6.8,frameon=False,loc='lower center',bbox_to_anchor=(0.5,0.98),handletextpad=0.2,columnspacing=1.2)
    save(fig,'fig_human')

# ---- overview schematic, kept plain
EN_TXT='The girl that can help me is all the way across town.'
UR_TXT='جو لڑکی میری مدد کر سکتی ہے وہ شہر بھر میں ہے۔'     # display text, letters normalised to the urdu forms
RM_TXT='jo larki meri madad kr skti he wo shehar bhar me he.'
URFONT=['Noto Nastaliq Urdu','Noto Naskh Arabic','Arial','Tahoma','FreeSerif']
def pred(sc,default):
    try:
        for l in open(ROOT/'outputs'/'Qwen2-5-3B-Instruct__4bit'/f'nli__{sc}__direct.jsonl',encoding='utf-8'):
            r=json.loads(l)
            if r['id']=='nli-0033': return r['output'],bool(r['correct'])
    except FileNotFoundError: pass
    return default
res=[pred('en',('entailment',True)),pred('ur',('entailment',True)),pred('roman',('neutral',False))]
if [r[1] for r in res]!=[True,True,False]: print('WARNING: nli-0033 no longer shows EN right, UR right, RM wrong, pick another example for the overview')
fig,ax=plt.subplots(figsize=(6.3,1.75)); ax.set_xlim(-1,108); ax.set_ylim(0,30); ax.axis('off')
ys=[22,14,6]; lab=[('EN',EN_TXT),('UR',None),('RM',RM_TXT)]
ax.text(0,28.5,'input',fontsize=7,style='italic',color='#555'); ax.text(60,28.5,'model',fontsize=7,style='italic',color='#555'); ax.text(81,28.5,'prediction',fontsize=7,style='italic',color='#555')
for (tag,txt),y in zip(lab,ys):
    ax.add_patch(plt.Rectangle((0,y-3.2),52,6.4,fc='white',ec='#333',lw=0.6))
    ax.text(1.4,y,tag,fontsize=7.5,fontweight='bold',va='center',color=COL[{'EN':'en','UR':'ur','RM':'roman'}[tag]])
    if tag=='UR': ax.text(50.6,y,UR_TXT,fontsize=7.6,ha='right',va='center',family=URFONT)
    else: ax.text(8,y,txt,fontsize=6.3,va='center')
    ax.annotate('',xy=(60,y),xytext=(52.6,y),arrowprops=dict(arrowstyle='-|>',lw=0.6,color='#333',mutation_scale=6))
ax.add_patch(plt.Rectangle((60,3),15,22,fc='#f4f4f4',ec='#333',lw=0.6)); ax.text(67.5,15.2,'LLM',fontsize=8,ha='center',va='center',fontweight='bold')
ax.text(67.5,10.2,'same English\ninstruction',fontsize=5.6,ha='center',va='center',color='#555')
for (lab_,ok),y in zip(res,ys):
    ax.annotate('',xy=(82,y),xytext=(75.6,14),arrowprops=dict(arrowstyle='-|>',lw=0.6,color='#333',mutation_scale=6,shrinkA=0,shrinkB=0))
    ax.text(83,y,lab_,fontsize=7.2,va='center',ha='left'); ax.text(102,y,'correct' if ok else 'wrong',fontsize=6.8,va='center',ha='right',color='#2a7a3b' if ok else '#b3261e',fontweight='bold')
ax.plot([103.5,104.7,104.7,103.5],[14,14,6,6],color='#b3261e',lw=0.7); ax.text(105.6,10,'flip',color='#b3261e',fontsize=7,rotation=90,va='center',ha='left')
save(fig,'fig_overview')
