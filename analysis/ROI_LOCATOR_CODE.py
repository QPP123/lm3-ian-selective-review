"""S3_ANATOMIC_ROI_C_V1. Inputs contain predictions, physical grid and policy ONLY."""
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
S26=np.ones((3,3,3),bool)
S6=ndi.generate_binary_structure(3,1)
def physical(ijk,a):return np.asarray(ijk)@a[:3,:3].T+a[:3,3]
def surface(m):return m & ~ndi.binary_erosion(m,structure=S6,border_value=0)
def semantic_ids(mapping):
    result={'jaw':mapping['Lower Jawbone'],'canal':[mapping['Left Inferior Alveolar Canal'],mapping['Right Inferior Alveolar Canal']]}
    for tid,side in [(38,'Left'),(48,'Right')]:
        result[tid]={'target':mapping[f'Lower {side} Third Molar (Wisdom Tooth)'],'anchors':[mapping[f'Lower {side} {n}'] for n in ['First Premolar','Second Premolar','First Molar','Second Molar']]}
    return result
def components(pred,label):
    # Bounding a complete class, not clipping anatomy. C-order IDs match full ndi.label.
    pts=np.argwhere(pred==label)
    if not len(pts):return []
    lo=pts.min(0);hi=pts.max(0)+1;del pts
    sl=tuple(slice(int(x),int(y)) for x,y in zip(lo,hi))
    labs,n=ndi.label(pred[sl]==label,structure=S26);out=[]
    for i,s in enumerate(ndi.find_objects(labs),1):
        if s is None:continue
        m=labs[s]==i;offset=lo+np.array([t.start for t in s]);p=np.argwhere(m)+offset
        out.append(dict(label=int(label),component_id=i,points=p,lo=p.min(0),hi=p.max(0)+1))
    return out
def natural_points(component):
    lo=component['lo'];shape=component['hi']-lo;m=np.zeros(shape,bool)
    m[tuple((component['points']-lo).T)]=True
    return np.argwhere(surface(m))+lo
class ScanContext:
    def __init__(self,pred,affine,semantic_map,policy):
        self.pred=pred;self.a=np.asarray(affine);self.p=policy;self.ids=semantic_ids(semantic_map)
        self.spacing=np.linalg.norm(self.a[:3,:3],axis=0);self.vv=abs(np.linalg.det(self.a[:3,:3]));self.cache={}
        self.orthogonal=np.allclose((self.a[:3,:3]/self.spacing).T@(self.a[:3,:3]/self.spacing),np.eye(3),atol=1e-6)
        jaws=self.get(self.ids['jaw']);self.jaw_status='MANDIBLE_SUPPORT_UNAVAILABLE';self.divider=None
        if not jaws:return
        sizes=np.array([len(c['points']) for c in jaws]);best=np.flatnonzero(sizes==sizes.max())
        if len(best)!=1:self.jaw_status='MANDIBLE_SUPPORT_AMBIGUOUS';return
        self.jaw=jaws[int(best[0])];jp=self.jaw['points'];self.divider=float(np.median(physical(jp,self.a)[:,0]));self.jaw_status='MANDIBLE_SUPPORT_AVAILABLE'
        # Only <=8mm membership is needed. Outside this padded box is provably farther.
        if self.orthogonal:
            pad=np.ceil(policy['mandible_distance_mm']/self.spacing).astype(int)+1
            self.dlo=np.maximum(self.jaw['lo']-pad,0);self.dhi=np.minimum(self.jaw['hi']+pad,pred.shape)
            j=np.zeros(self.dhi-self.dlo,bool);j[tuple((jp-self.dlo).T)]=True
            self.dist=ndi.distance_transform_edt(~j,sampling=self.spacing)
        else:self.jtree=cKDTree(physical(jp,self.a))
        self.cache.pop(self.ids['jaw'],None)
    def get(self,label):
        if label not in self.cache:self.cache[label]=components(self.pred,label)
        return self.cache[label]
    def proximity_fraction(self,c):
        pts=c['points']
        if self.orthogonal:
            inside=np.all((pts>=self.dlo)&(pts<self.dhi),axis=1);sub=pts[inside]-self.dlo
            near=np.count_nonzero(self.dist[tuple(sub.T)]<=self.p['mandible_distance_mm'])
        else:near=np.count_nonzero(self.jtree.query(physical(pts,self.a),workers=1)[0]<=self.p['mandible_distance_mm'])
        return float(near/len(pts))
    def evidence(self,c,tid,role):
        centroid=physical(c['points'].mean(0),self.a);volume=len(c['points'])*self.vv
        near=self.proximity_fraction(c);tol=self.p['side_tolerance_mm']
        side=bool(centroid[0]<=self.divider+tol) if tid==38 else bool(centroid[0]>=self.divider-tol)
        return dict(role=role,label=c['label'],component_id=c['component_id'],voxels=len(c['points']),volume_mm3=volume,centroid_ras=centroid.tolist(),fraction_within_mandible_distance=near,side_plausible=side,basic_eligible=bool(volume>=self.p['minimum_component_volume_mm3'] and near>=self.p['minimum_fraction_near_mandible'] and side),selected=False)
    def localize(self,tid):
        ids=self.ids[tid];rawtarget=self.get(ids['target'])
        row=dict(execution_status='COMPLETE',raw_target_label_nonempty=bool(rawtarget),raw_canal_labels_nonempty=bool(np.any((self.pred==self.ids['canal'][0])|(self.pred==self.ids['canal'][1]))),mandible_support_status=self.jaw_status,posterior_anchor_status='NOT_EVALUATED',target_selection_status='NOT_EVALUATED',roi_available=False,measurement_available=False,policy_abstention_reason='',identity_reference_verified=False,identity_qc_status='NOT_INDEPENDENTLY_ADJUDICATED',selected_target_voxels=0,retained_canal_voxels=0,raw_distance_mm=None,diagnostic_minimum_mm=None,mandatory_review_required=True,divider_ras_x_mm=self.divider,roi_bounds=None,selected_target_component_id=None)
        evidence=[]
        if self.jaw_status!='MANDIBLE_SUPPORT_AVAILABLE':row['policy_abstention_reason']=self.jaw_status;return row,evidence,None
        anchors=[]
        for label in ids['anchors']:
            for c in self.get(label):
                e=self.evidence(c,tid,'ANCHOR');evidence.append(e)
                if e['basic_eligible']:anchors.append((c,e))
        groups=[];unseen=set(range(len(anchors)))
        while unseen:
            seed=min(unseen);unseen.remove(seed);g=[seed];stack=[seed]
            while stack:
                i=stack.pop();ci,ei=anchors[i]
                for j in sorted(unseen.copy()):
                    cj,ej=anchors[j]
                    if ci['label']!=cj['label'] and np.linalg.norm(np.array(ei['centroid_ras'])-ej['centroid_ras'])<=self.p['anchor_graph_max_centroid_distance_mm']:
                        unseen.remove(j);g.append(j);stack.append(j)
            distinct=len({anchors[i][0]['label'] for i in g})
            if distinct>=self.p['anchor_graph_min_distinct_classes']:groups.append((distinct,g))
        if not groups:row['posterior_anchor_status']='POSTERIOR_ANCHOR_UNAVAILABLE'
        else:
            best=max(n for n,g in groups);top=[g for n,g in groups if n==best]
            row['posterior_anchor_status']='POSTERIOR_ANCHOR_SELECTED' if len(top)==1 else 'POSTERIOR_ANCHOR_AMBIGUOUS'
        if row['posterior_anchor_status']!='POSTERIOR_ANCHOR_SELECTED':
            row['policy_abstention_reason']=row['posterior_anchor_status'];return row,evidence,None
        group=[anchors[i][0] for i in top[0]]
        for i in top[0]:anchors[i][1]['selected']=True
        row['anchor_components']=[[c['label'],c['component_id']] for c in group]
        aps=np.concatenate([natural_points(c) for c in group]);atree=cKDTree(physical(aps,self.a));eligible=[]
        for c in rawtarget:
            e=self.evidence(c,tid,'TARGET');e['anchor_surface_distance_mm']=None;e['eligible']=False;evidence.append(e)
            if e['basic_eligible']:
                distance=float(atree.query(physical(natural_points(c),self.a),workers=1)[0].min());e['anchor_surface_distance_mm']=distance
                e['eligible']=distance<=self.p['target_to_anchor_max_surface_distance_mm']
                if e['eligible']:eligible.append((c,e))
        selected=None
        if len(eligible)==1:
            selected,e=eligible[0];e['selected']=True;row['target_selection_status']='TARGET_COMPONENT_SELECTED'
            row['selected_target_component_id']=selected['component_id'];row['selected_target_voxels']=len(selected['points']);bounds=[selected]
        else:
            row['target_selection_status']='TARGET_COMPONENT_UNRESOLVED' if not eligible else 'TARGET_COMPONENT_AMBIGUOUS'
            row['policy_abstention_reason']=row['target_selection_status'];bounds=group
        row['eligible_target_components']=len(eligible)
        lo=np.min([c['lo'] for c in bounds],0);hi=np.max([c['hi'] for c in bounds],0);pad=np.ceil(self.p['roi_margin_mm']/self.spacing).astype(int)
        blo=np.maximum(lo-pad,0);bhi=np.minimum(hi+pad,self.pred.shape)
        row.update(roi_available=True,roi_status='TARGET_ROI' if selected is not None else 'ROI_ONLY_TARGET_UNRESOLVED',roi_bounds=[blo.tolist(),bhi.tolist()],roi_clipped_low=(lo-pad<0).tolist(),roi_clipped_high=(hi+pad>self.pred.shape).tolist(),target_bbox=[lo.tolist(),hi.tolist()] if selected is not None else None)
        if selected is not None:self.measure(row,selected)
        else:
            sl=tuple(slice(int(x),int(y)) for x,y in zip(blo,bhi));r=self.pred[sl]
            row['retained_canal_voxels']=int(np.count_nonzero((r==self.ids['canal'][0])|(r==self.ids['canal'][1])))
        return row,evidence,selected
    def canal_natural(self):
        if hasattr(self,'canal_pts'):return self.canal_pts,self.canal_ids
        # Label both-canal union to retain original union component identities.
        m=(self.pred==self.ids['canal'][0])|(self.pred==self.ids['canal'][1]);p=np.argwhere(m)
        self.raw_canal_voxels=len(p)
        if not len(p):self.canal_pts=np.empty((0,3),int);self.canal_ids=np.empty(0,int);return self.canal_pts,self.canal_ids
        lo=p.min(0);hi=p.max(0)+1;sl=tuple(slice(int(x),int(y)) for x,y in zip(lo,hi));cm=m[sl]
        lab,n=ndi.label(cm,structure=S26);s=surface(cm);pts=np.argwhere(s)
        self.canal_pts=pts+lo;self.canal_ids=lab[tuple(pts.T)];self.canal_component_count=n
        return self.canal_pts,self.canal_ids
    def measure(self,row,target):
        lo,hi=np.asarray(row['roi_bounds']);tp=natural_points(target);cp,cids=self.canal_natural();keep=np.all((cp>=lo)&(cp<hi),1);cp=cp[keep];cids=cids[keep]
        sl=tuple(slice(int(x),int(y)) for x,y in zip(lo,hi));r=self.pred[sl]
        row.update(retained_canal_voxels=int(np.count_nonzero((r==self.ids['canal'][0])|(r==self.ids['canal'][1]))),raw_canal_voxels=self.raw_canal_voxels,eligible_tooth_surface_points=len(tp),eligible_canal_natural_surface_points=len(cp),raw_canal_natural_surface_points=len(self.canal_pts),removed_canal_natural_surface_points=len(self.canal_pts)-len(cp),original_canal_components=getattr(self,'canal_component_count',0),retained_canal_component_ids=np.unique(cids).tolist())
        if not len(tp) or not len(cp):row['policy_abstention_reason']='NO_ELIGIBLE_NATURAL_SURFACE';return
        tw=physical(tp,self.a);cw=physical(cp,self.a);dist,idx=cKDTree(cw).query(tw,workers=1);i=int(np.argmin(dist));j=int(idx[i]);d=float(dist[i]);near=np.stack([tp[i],cp[j]])
        # Physical acquisition/ROI faces are half a voxel beyond outer voxel centres.
        roi_face=float(np.min(np.minimum(near-(lo-.5),(hi-.5)-near)*self.spacing))
        scan_face=float(np.min(np.minimum(near+.5,(np.asarray(self.pred.shape)-.5)-near)*self.spacing))
        touches=bool(np.any(target['lo']==0)|np.any(target['hi']==self.pred.shape))
        limited=touches or roi_face<=self.p['boundary_guard_mm'] or scan_face<=self.p['boundary_guard_mm']
        row.update(diagnostic_minimum_mm=d,nearest_tooth_ras=tw[i].tolist(),nearest_canal_ras=cw[j].tolist(),nearest_tooth_ijk=tp[i].tolist(),nearest_canal_ijk=cp[j].tolist(),nearest_tooth_component=target['component_id'],nearest_canal_component=int(cids[j]),nearest_roi_face_distance_mm=roi_face,nearest_acquired_face_distance_mm=scan_face,selected_target_touches_acquired_boundary=touches,measurement_available=not limited,mandatory_review_required=limited,raw_distance_mm=None if limited else d,policy_abstention_reason='BOUNDARY_LIMITED_MEASUREMENT' if limited else '')
def localize(prediction,affine,target_side,semantic_map,roi_policy):
    return ScanContext(prediction,affine,semantic_map,roi_policy).localize(int(target_side))
