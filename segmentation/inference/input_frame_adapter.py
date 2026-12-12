"""Signed-axis operations from the corrected inference frame adapter.

Study-specific binding files and their loading and export routines are omitted.
"""

import numpy as np

POSITIVE_RAS={'Left':np.array([-1.,0.,0.]),'Superior':np.array([0.,0.,1.]),'Anterior':np.array([0.,1.,0.])}

OPPOSITE={'Left':'Right','Superior':'Inferior','Anterior':'Posterior'}

def derive_transform(scan,training):
    if training['status']!='PASS':raise ValueError('TRAINING_FRAME_NOT_BOUND')
    affine=np.asarray(scan['source_affine_ijk_to_ras'],dtype=float)
    if affine.shape!=(4,4) or not np.isfinite(affine).all():raise ValueError('SHARED_SOURCE_AFFINE_INVALID')
    frame={a['anatomical_positive']:a for a in training['axes']}
    if set(frame)!=set(POSITIVE_RAS):raise ValueError('SHARED_TRAINING_FRAME_AXIS_INVALID')
    flips=[False]*3;local_names=['']*3;training_names=['']*3
    for name,entry in frame.items():
        axis=int(entry['raw_zyx_axis']);sign=int(entry['sign'])
        if axis not in (0,1,2) or sign not in (-1,1):raise ValueError('SHARED_TRAINING_FRAME_SIGN_INVALID')
        direction=POSITIVE_RAS[name]
        components=direction @ affine[:3,:3]
        local_xyz=int(np.argmax(np.abs(components)))
        normalized=affine[:3,local_xyz]/np.linalg.norm(affine[:3,local_xyz])
        if not np.allclose(np.abs(normalized),np.abs(direction),atol=1e-6,rtol=0):raise ValueError('SHARED_NONCARDINAL_SOURCE_FRAME')
        local_raw=2-local_xyz
        if local_raw!=axis:raise ValueError('UNEXPECTED_AXIS_PERMUTATION_REVIEW')
        local_sign=1 if components[local_xyz]>0 else -1
        flips[axis]=local_sign!=sign
        local_names[axis]=name if local_sign>0 else OPPOSITE[name]
        training_names[axis]=name if sign>0 else OPPOSITE[name]
    if not all(local_names) or len({int(a['raw_zyx_axis']) for a in frame.values()})!=3:raise ValueError('SHARED_FRAME_NOT_ONE_TO_ONE')
    shape=list(reversed(scan['source_shape_ijk']))
    index=np.eye(4,dtype=np.int64)
    for i,flip in enumerate(flips):
        if flip:index[i,i]=-1;index[i,3]=shape[i]-1
    return dict(scan_key=scan['scan_key'],source_shape_xyz=scan['source_shape_ijk'],source_affine_ijk_to_ras=scan['source_affine_ijk_to_ras'],flip_raw_zyx=flips,index_forward_zyx_4x4=index.tolist(),local_increasing_raw_zyx=local_names,training_increasing_raw_zyx=training_names,source_identity=scan['source_sha256_recorded'])

def forward_raw(data,flips):
    if data.ndim!=4 or len(flips)!=3:raise ValueError('SHARED_EXPECTED_CZYX_INPUT')
    return np.ascontiguousarray(np.flip(data,axis=tuple(i+1 for i,f in enumerate(flips) if f)))

def inverse_segmentation(segmentation,flips):
    if segmentation.ndim!=3 or len(flips)!=3:raise ValueError('SHARED_EXPECTED_ZYX_SEGMENTATION')
    return np.ascontiguousarray(np.flip(segmentation,axis=tuple(i for i,f in enumerate(flips) if f)))

class FrameApplication:
    """One per inference case; prevents accidental second forward or inverse call."""
    def __init__(self,flips):
        self.flips=tuple(bool(v) for v in flips);self.forward_calls=0;self.inverse_calls=0
    def forward(self,data):
        if self.forward_calls or self.inverse_calls:raise RuntimeError('SHARED_ADAPTER_DOUBLE_FORWARD')
        result=forward_raw(data,self.flips)
        if not result.flags.c_contiguous or any(v<0 for v in result.strides):raise RuntimeError('SHARED_ADAPTER_STRIDE_CONFLICT')
        self.forward_calls=1
        return result
    def inverse(self,segmentation):
        if self.forward_calls!=1 or self.inverse_calls:raise RuntimeError('SHARED_ADAPTER_DOUBLE_OR_PREMATURE_INVERSE')
        result=inverse_segmentation(segmentation,self.flips);self.inverse_calls=1
        return result
    def trace(self):return dict(forward_calls=self.forward_calls,inverse_calls=self.inverse_calls,flip_raw_zyx=list(self.flips))
