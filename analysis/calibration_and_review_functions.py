"""Selected computational functions from Additional file 2, statistical_source/analysis_core.py.
Source SHA-256: 59f75048d7ac44730f595d9cda800130c158d3951cf56dc51de6940808a1d8fa.
Clinical input loading, exclusions, bootstrap and full analysis orchestration are omitted.
"""

import numpy as np

GRID=np.round(np.arange(.5,.951,.05),2)

def div(a,b):return float(a/b) if b else np.nan

def threshold(raw,y):
 if len(raw)==0 or len(np.unique(y))!=2:return np.nan
 order=np.argsort(raw,kind='stable');x=raw[order];z=y[order];ends=np.r_[np.where(np.diff(x)!=0)[0],len(x)-1];tp=np.cumsum(z)[ends];fp=ends+1-tp;ok=tp/z.sum()>=.9
 if not np.any(ok):return np.nan
 inds=np.flatnonzero(ok);best=inds[np.lexsort((x[ends[inds]],fp[inds]))[0]]
 return float(x[ends[best]])

def fit(a):
 pars=[]
 for g in range(2):
  q=(a['cohort']==g)&a['valid'];c=q&a['ref']&np.isfinite(a['y']);d=c&(a['y']==0)&a['distvalid']&np.isfinite(a['rd'])
  t=threshold(a['raw'][c],a['y'][c]);offset=float(np.median(a['raw'][d]-a['rd'][d])) if d.any() else np.nan
  margins=np.abs(a['raw'][q]-t);w2=margins/np.where(a['raw'][q]>t,2.,1.)
  qs=np.quantile(margins,np.round(1-GRID,2),method='linear') if len(margins) and np.isfinite(t) else np.full(len(GRID),np.nan)
  ws=np.quantile(w2,np.round(1-GRID,2),method='linear') if len(w2) and np.isfinite(t) else np.full(len(GRID),np.nan)
  pars.append(dict(offset=offset,threshold=t,q=qs,wq=ws,source_units=int((a['cohort']==g).sum()),source_valid=int(q.sum()),source_contact=int(c.sum()),source_distance=int(d.sum())))
 return pars

def apply(a,pars):
 src=1-a['cohort'];t=np.array([p['threshold'] for p in pars])[src];o=np.array([p['offset'] for p in pars])[src];v=a['valid']&np.isfinite(t);pred=a['raw']<=t
 return {**a,'threshold':t,'offset':o,'cal':np.maximum(0,a['raw']-o),'class':v&a['ref']&np.isfinite(a['y']),'available':v,'pred':pred,'margin':np.abs(a['raw']-t),'zero':np.abs(a['raw']-o),'w2':np.abs(a['raw']-t)/np.where(pred,1.,2.),'error':v&a['ref']&(pred!=a['y']),'fn':v&a['ref']&(a['y']==1)&~pred,'mandatory':~v,'pars':pars}

def route(a,j,policy='MARGIN'):
 q=np.array([p['q'][j] for p in a['pars']])[1-a['cohort']];margin=a['available']&(a['margin']<=q)
 if policy=='NONE':return a['mandatory'].copy()
 if policy=='MARGIN':return a['mandatory']|~np.isfinite(q)|margin
 if policy=='W2_TRANSFER':
  wq=np.array([p['wq'][j] for p in a['pars']])[1-a['cohort']];return a['mandatory']|~np.isfinite(wq)|(a['available']&(a['w2']<=wq))
 rev=a['mandatory'].copy();score=a['zero'] if policy=='ZERO' else a['w2']
 for g in range(2):
  ix=np.flatnonzero((a['cohort']==g)&a['available']);k=int((margin&(a['cohort']==g)).sum());order=np.lexsort((a['pid'][ix],a['order'][ix],score[ix]));rev[ix[order[:k]]]=True
 return rev

def exam_route(a,j,policy):
 mr=route(a,j);pid=a['pid'];n=int(pid.max())+1;sc=a['margin'] if policy=='MARGIN' else a['zero'] if policy=='ZERO' else a['w2'];score=np.full(n,np.inf);np.minimum.at(score,pid,np.where(a['available'],sc,np.inf));orders=np.full(n,10**9);np.minimum.at(orders,pid,a['order']);forced=np.bincount(pid,weights=a['mandatory'],minlength=n)>0;triggered=np.bincount(pid,weights=mr,minlength=n)>0;chosen=forced.copy()
 for g in range(2):
  ids=np.unique(pid[a['cohort']==g]);remaining=ids[~forced[ids]];K=int(triggered[ids].sum()-forced[ids].sum());order=np.lexsort((remaining,orders[remaining],score[remaining]));chosen[remaining[order[:K]]]=True
 return chosen[pid]

def routing_metrics(a,rev,mask):
 acc=mask&~rev;ev=acc&a['class'];nr=int((mask&rev).sum());ne=len(np.unique(a['pid'][mask&rev]));en=int((ev&a['error']).sum());fn=int((ev&a['fn']).sum());evn=int(ev.sum());allerr=int((mask&a['error']).sum());allfn=int((mask&a['fn']).sum());rerr=allerr-en;rfn=allfn-fn;pos=int((mask&a['ref']&(a['y']==1)).sum());negpred=int((ev&~a['pred']).sum())
 return dict(eligible_teeth=int(mask.sum()),eligible_patients=len(np.unique(a['pid'][mask])),reference_available=int((mask&a['ref']).sum()),measurement_available=int((mask&a['valid']).sum()),classifiable=int((mask&a['class']).sum()),distance_n=int((mask&a['valid']&a['ref']&(a['y']==0)&a['distvalid']).sum()),mandatory_teeth=int((mask&a['mandatory']).sum()),boundary_teeth=int((mask&rev&~a['mandatory']).sum()),review_teeth=nr,review_exams=ne,review_evaluable=int((mask&rev&a['class']).sum()),accepted_outputs=int(acc.sum()),accepted_evaluable=evn,accepted_TP=int((ev&(a['y']==1)&a['pred']).sum()),accepted_FN=fn,accepted_TN=int((ev&(a['y']==0)&~a['pred']).sum()),accepted_FP=int((ev&(a['y']==0)&a['pred']).sum()),accepted_errors=en,accepted_risk=div(en,evn),accepted_predicted_no=negpred,one_minus_NPV=div(fn,negpred),all_clinical_positives=pos,residual_FN_burden=div(fn,pos),all_classifiable_errors=allerr,all_classifiable_FN=allfn,routed_errors=rerr,routed_FN=rfn,error_capture=div(rerr,allerr),FN_capture=div(rfn,allfn),clinical_positive_unavailable=int((mask&a['mandatory']&a['ref']&(a['y']==1)).sum()),review_yield=div(rerr,nr),exam_review_yield=div(rerr,ne),coverage=div(acc.sum(),mask.sum()),exam_review_rate=div(ne,len(np.unique(a['pid'][mask]))))
