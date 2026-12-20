"""Audit nominal and tetrahedral volume and centroid."""
import numpy as np
from .col_design import NUM as N

def voxel_centers():
    """Reference cell centers in mm, ordered as the flattened stiffness field."""
    return np.indices((6,6,6)).reshape(3,-1).T*10. + [-25.,-25.,5.]


def geometry(fields,q,vol,cell):
    """Compare nominal centers and volumes with the undeformed FE discretization."""
    if (q.shape!=(10368,3) or vol.shape!=(len(q),) or cell.shape!=(len(q),)
            or cell.dtype.kind not in 'iu' or not np.all(np.isfinite(q))
            or not np.all(np.isfinite(vol)) or not np.all(vol>0)
            or not np.isclose(vol.sum(),216.,rtol=1e-5)
            or not np.array_equal(np.unique(cell),np.arange(216))):
        raise ValueError('Invalid tetrahedral geometry or units')
    ijk=np.floor((q-[-30.,-30.,0.])/10.).astype(int)
    if not np.array_equal(np.ravel_multi_index(ijk.T,(6,6,6)),cell):
        raise ValueError('Mismatch between mesh centers and field cells')
    coords=voxel_centers()
    rows=[]
    shifts=[]
    for i in range(N):
        u,v=divmod(int(fields['center'][i]),2)
        top=int(fields['top'][i])
        target=np.array([10*u-5.,10*v-5.,55.-top])
        masks=fields['x'][i,fields['slots'][i]]>fields['b'][i]
        np.testing.assert_array_equal(masks[:4],masks[4:])
        np.testing.assert_array_equal(masks[:2],masks[2:4])
        centers=[]
        for j,mask in enumerate(masks[:4]):
            nominal=5+4*(j%2)
            if mask.sum()!=nominal or not np.array_equal(coords[mask].mean(0),target):
                raise ValueError('Incorrect nominal inclusion or center')
            use=mask[cell]
            actual=float(vol[use].sum())
            c=np.average(q[use],weights=vol[use],axis=0)
            centers.append(c)
            row=dict(block=i,corner=j,top_mm=top,center=int(fields['center'][i]),
                     multiplier=2 if j<2 else 4,nominal_volume_cm3=nominal,
                     mesh_volume_cm3=actual,volume_error_cm3=actual-nominal,
                     centroid_error_mm=float(np.linalg.norm(c-target)))
            for axis,h,t in zip('xyz',c,target):
                row[f'nominal_{axis}_mm']=float(t)
                row[f'mesh_{axis}_mm']=float(h)
                row[f'error_{axis}_mm']=float(h-t)
            rows.append(row)
        shifts.append(float(np.linalg.norm(centers[1]-centers[0])))
    summary=dict(tets=len(vol),total_volume_cm3=float(vol.sum()),rows=len(rows),
                 max_pair_centroid_shift_mm=max(shifts),
                 max_centroid_error_mm=max(r['centroid_error_mm'] for r in rows),
                 max_abs_volume_error_cm3=max(abs(r['volume_error_cm3']) for r in rows))
    for top in [0,20]:
        for n in [5,9]:
            a=[r['mesh_volume_cm3'] for r in rows if r['top_mm']==top and r['nominal_volume_cm3']==n]
            summary[f'volume_{n}cm3_top{top}_range_cm3']=[min(a),max(a)]
    return rows,summary
