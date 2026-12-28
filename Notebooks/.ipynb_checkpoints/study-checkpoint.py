from pathlib import Path
import numpy as np
import pandas as pd
import hashlib, json, csv, io, gzip, re, sys, shutil, math
from datetime import datetime
from collections import Counter, defaultdict

ROOT = Path('..') if Path.cwd().name.lower() == 'notebooks' else Path('.')
DATA, R, P = (ROOT / k for k in ['Data','Results','Models'])
for path in (DATA,R,P): path.mkdir(exist_ok=True)
META=['sample_id','group','label','split','origin','source_id']
def read(path,**kw): return pd.read_csv(path,sep='\t',**kw)
def save(frame,path): frame.to_csv(path,index=False,sep='\t')
def require(ok,msg):
    if not ok: raise ValueError(msg)
check=require
def xy(name,keys):
    t=read(DATA/name,usecols=META+keys,low_memory=False)
    return t,t[keys].to_numpy(float),t.label.to_numpy(int)
def features():
    return json.loads((P/'nodes.json').read_text())[0]
def topology():
    with np.load(P/'masks.npz') as z:return [z['arr_'+str(i)] for i in range(3)]
def scaler_values():
    with np.load(P/'scaler.npz') as z:return z['mean'],z['scale']
def model_name(mode,kind):return kind+('-OS' if mode=='SMOTE' else '')
def metrics(y,p,logits=None):
    from sklearn.metrics import roc_auc_score,average_precision_score,confusion_matrix,brier_score_loss
    y=np.asarray(y,dtype=int)
    p=np.asarray(p,dtype=float)
    require(np.isfinite(p).all() and len(np.unique(y))==2,'Invalid prediction or missing class')
    tn,fp,fn,tp=confusion_matrix(y,p>=.5,labels=[0,1]).ravel()
    se=tp/(tp+fn);sp=tn/(tn+fp)
    precision=tp/(tp+fp) if tp+fp else 0.
    q=np.clip(p,1e-15,1-1e-15)
    loss=-np.mean(y*np.log(q)+(1-y)*np.log1p(-q))
    if logits is not None:
        margin=np.asarray(logits,dtype=float)
        loss=np.logaddexp(0,(1-2*y)*margin).mean()
    return dict(n=len(y),loss=loss,ROC_AUC=roc_auc_score(y,p),AP=average_precision_score(y,p),
                accuracy=(tp+tn)/len(y),precision=precision,recall=se,F1=2*tp/(2*tp+fp+fn),
                sensitivity=se,specificity=sp,balanced_accuracy=(se+sp)/2,
                Brier=brier_score_loss(y,p),TP=tp,TN=tn,FP=fp,FN=fn)
def build(masks,sparse):
    import torch
    from torch import nn
    class Link(nn.Module):
        def __init__(self,mask):
            super().__init__()
            self.register_buffer('mask',torch.tensor(mask if sparse else np.ones_like(mask)))
            self.linear=nn.Linear(mask.shape[1],mask.shape[0])
            with torch.no_grad():
                self.linear.weight.mul_(self.mask)
                self.linear.weight.mul_((mask.shape[1]/self.mask.sum(1,keepdim=True)).sqrt())
                self.linear.bias.zero_()
        def forward(self,x):
            return nn.functional.linear(x,self.linear.weight*self.mask,self.linear.bias)
    parts=[]
    for mask,drop in zip(masks,[.8,.5,.2]):
        parts.extend([Link(mask),nn.ReLU(),nn.BatchNorm1d(mask.shape[0],momentum=.5),nn.Dropout(drop)])
    return nn.Sequential(*parts,nn.Linear(masks[-1].shape[0],2),nn.BatchNorm1d(2,momentum=.5))


def pretrained(kind):
    import torch
    ms=topology()
    if kind.startswith('Random'):
        with np.load(P/(kind+'.npz')) as f:ms=[f['arr_'+str(i)] for i in range(3)]
    net=build(ms,kind!='FCN')
    net.load_state_dict(torch.load(P/('SMOTE_'+kind+'.pt'),map_location='cpu',weights_only=True))
    return net.eval()
import matplotlib as mpl
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from IPython.display import display, Image
INK='#203347'
GRAY='#60768C'
GRID='#DCE6F0'
RED='#E74B40'
BLUE='#247EBB'
TEAL='#078984'
PALE='#FCEBE8'
MUTED='#9FAEBD'
CM=LinearSegmentedColormap.from_list('enrichment',['#28B1BF','#4561B7','#823EAD','#D4206C'])
STYLE={'font.family':'sans-serif','font.sans-serif':['DejaVu Sans','Helvetica'],'font.size':11,
       'text.color':INK,'axes.labelcolor':INK,'axes.edgecolor':GRAY,'axes.linewidth':.85,
       'axes.spines.top':False,'axes.spines.right':False,'xtick.color':GRAY,'ytick.color':GRAY,
       'axes.unicode_minus':False,'pdf.use14corefonts':True,'pdf.fonttype':42,
       'text.usetex':False,'figure.facecolor':'white','axes.facecolor':'white'}
def canvas(size,rect,heading):
    fig=Figure(figsize=size)
    FigureCanvasAgg(fig)
    ax=fig.add_axes(rect)
    fig.text(.055,.965,heading,color=GRAY,va='top',fontsize=11)
    ax.tick_params(length=0,pad=7,labelsize=10)
    ax.set_axisbelow(True)
    ax.grid(color=GRID,linewidth=.65)
    return fig,ax


GRID_COLOR=GRID
def publish(fig,key=None,source=None):
    buf=io.BytesIO()
    fig.savefig(buf,format='png',dpi=145,bbox_inches='tight',pad_inches=.15)
    display(Image(data=buf.getvalue(),width=round(fig.get_figwidth()*96)))
    fig.clear()
def legend(ax,items):
    handles=[Line2D([],[],marker='o',ls='',color=c,ms=8,label=t) for c,t in items]
    ax.legend(handles=handles,loc='lower left',bbox_to_anchor=(0,1.025,1,.14),
              ncol=len(items),mode='expand',borderaxespad=0,frameon=False,fontsize=10,handlelength=1)

def external(tag):
    keys=features()
    t=read(DATA/(tag+'.tsv'),float_precision='round_trip',dtype={'sample_id':str})
    mu,sd=scaler_values()
    x=t[keys].fillna(pd.Series(mu,index=keys)).to_numpy(float)
    return x,t.label.to_numpy(int),t.sample_id.to_numpy()
def splits(y):
    for rep in range(10):
        rng=np.random.RandomState(8600+rep)
        pools=[rng.permutation(np.flatnonzero(y==k)) for k in (0,1)]
        fixed=np.concatenate([a[len(a)*7//10:] for a in pools])
        for step in range(1,8):
            tr=np.concatenate([a[:len(a)*step//10] for a in pools])
            require(not set(tr)&set(fixed),'Holdout overlap')
            yield rep,10*step,tr,fixed
STEPS=100
def tune(features,head,train,y):
    import torch,copy

    h=copy.deepcopy(head).train()
    opt=torch.optim.Adam(h.parameters(),lr=.01)
    x=features[train]
    labels=torch.tensor(y[train],dtype=torch.long)
    for _ in range(STEPS):
        opt.zero_grad()
        loss=torch.nn.functional.cross_entropy(h(x),labels)
        loss.backward()
        opt.step()
    with torch.no_grad():
        z=h.eval()(features)
        p=z.softmax(1)[:,1].numpy()
    require(np.isfinite(p).all(),'Nonfinite transfer predictions')
    return p,(z[:,1]-z[:,0]).numpy()
