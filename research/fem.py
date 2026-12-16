"""Fixed-base tangent FEM, two cameras and the 16-channel readout basis.

Only assembly and the stiffness matrix of the original ElasticModel are
needed to differentiate the equilibrium under an active contact footprint.
"""
from itertools import permutations, product
from types import SimpleNamespace

import numpy as np
from scipy.linalg import solve_triangular
from scipy.sparse import coo_matrix, csc_matrix
from scipy.sparse.linalg import splu

PITCH = .003
PIXEL_SD = .35
K = 16


def lattice(shape):
    if len(shape) != 3 or any(int(n) != n or n < 1 for n in shape):
        raise ValueError('Invalid property lattice')
    return np.array(list(product(*[np.linspace(0, 1, n) if n > 1 else [.5] for n in shape])))


def interpolation(points, low, high, shape):
    """Trilinear basis in observed exterior coordinates (no hidden labels)."""
    lattice(shape)
    fraction = ((np.asarray(points)-low)/(np.asarray(high)-low)).clip(0, 1)
    result = np.ones((len(points), 1))
    for axis, size in enumerate(shape):
        if size == 1:
            weights = np.ones((len(points), 1))
        else:
            coordinate = fraction[:, axis]*(size-1)
            weights = np.maximum(1-np.abs(coordinate[:, None]-np.arange(size)), 0)
        result = (result[:, :, None]*weights[:, None]).reshape(len(points), -1)
    return result


def mechanical_mesh(low,high,nodes):
    p=np.asarray(low)+(np.asarray(high)-low)*lattice((nodes,)*3);tets=[]
    for cell in product(range(nodes-1),repeat=3):
        for order in permutations(range(3)):
            offsets=np.zeros((4,3),int);offsets[1,order[0]]=1;offsets[2]=offsets[1];offsets[2,order[1]]=1;offsets[3]=1
            grid=np.array(cell)+offsets;tets.append(np.ravel_multi_index(grid.T,(nodes,)*3))
    return p,np.array(tets)


class ElasticModel:
    def __init__(self,surface,actions,nodes=7):
        self.surface=surface;self.actions=actions;lo=surface.vertices.min(0);hi=surface.vertices.max(0)
        self.points,self.tets=mechanical_mesh(lo,hi,nodes);p=self.points;tets=self.tets;nu=.43;mu=1/(2*(1+nu));lam=nu/((1+nu)*(1-2*nu));D=np.zeros((6,6));D[:3,:3]=lam;np.fill_diagonal(D[:3,:3],lam+2*mu);D[3:,3:]=np.eye(3)*mu
        elements=[];dofs=[]
        for tet in tets:
            X=p[tet];gradient=np.linalg.inv(np.c_[np.ones(4),X])[1:].T;volume=abs(np.linalg.det(X[1:]-X[0]))/6;B=np.zeros((6,12))
            for i,(x,y,z) in enumerate(gradient):
                j=3*i;B[0,j]=x;B[1,j+1]=y;B[2,j+2]=z;B[3,j]=y;B[3,j+1]=x;B[4,j+1]=z;B[4,j+2]=y;B[5,j]=z;B[5,j+2]=x
            elements.append(10000.*volume*(B.T@D@B));dofs.append((tet[:,None]*3+np.arange(3)).ravel())
        self.elements=np.array(elements);self.dofs=np.array(dofs);self.nd=3*len(p);self.free=np.repeat(~np.isclose(p[:,2],lo[2]),3)
        self.rows=np.repeat(self.dofs,12,axis=1).ravel();self.cols=np.tile(self.dofs,(1,12)).ravel()
        centers=p[tets].mean(1);ids=np.minimum(((centers-lo)/(hi-lo)*6).astype(int),5);self.region=np.ravel_multi_index(ids.T,(6,6,6))

    def matrix(self,multiplier):
        return coo_matrix((np.repeat(multiplier,144)*self.elements.ravel(),(self.rows,self.cols)),shape=(self.nd,self.nd)).tocsc()


def cameras():
    eyes = np.array([[.10, -.13, .13], [-.11, -.07, .11]])
    matrices = []
    for eye in eyes:
        forward = np.array([0., 0., .03])-eye
        forward /= np.linalg.norm(forward)
        right = np.cross(forward, [0., 0., 1.])
        right /= np.linalg.norm(right)
        down = np.cross(forward, right)
        R = np.stack((right, down, forward))
        K = np.array([[280., 0., 160.], [0., 280., 160.], [0., 0., 1.]])
        matrices.append(K@np.c_[R, -R@eye])
    return np.array(matrices), eyes


def project(points, matrices):
    hom = np.concatenate((points, np.ones((*points.shape[:-1], 1))), axis=-1)
    q = np.einsum('cij,...nj->...cni', matrices, hom)
    return q[..., :2]/q[..., 2:3].clip(1e-6)


def visible_grid(low, high):
    rows, normals = [], []
    for axis, sign in ((0,1), (0,-1), (1,1), (1,-1), (2,1)):
        axes = [j for j in range(3) if j != axis]
        grid = [lo + (np.arange(12) + .5) * (hi - lo) / 12 for lo, hi in zip(low[axes], high[axes])]
        points = np.empty((144, 3))
        points[:, axes] = list(product(*grid))
        points[:, axis] = high[axis] if sign == 1 else low[axis]
        normal = np.eye(3)[axis] * sign
        rows.extend(points)
        normals.extend([normal] * len(points))
    return np.array(rows), np.array(normals)


def camera_map(points, normals, action):
    P, eyes = cameras()
    pixels = project(points, P)
    q = np.einsum('cij,nj->cni', P, np.c_[points, np.ones(len(points))])
    J = (P[:, None, :2, :3] * q[:, :, 2, None, None]
         - q[:, :, :2, None] * P[:, None, 2:3, :3]) / q[:, :, 2, None, None] ** 2
    pose = action['pose']
    point, normal, direction = (np.array(pose[x]) for x in ('point', 'normal', 'loading_direction'))
    visible = np.einsum('ni,cni->cn', normals, eyes[:, None] - points) > 0
    for depth in np.linspace(-.014, pose['depth_m'] + .002, 17):
        center = point + normal * .009 - direction * depth
        radius = 1.2 * 280 * .009 / np.linalg.norm(eyes - center, axis=1)
        visible &= np.linalg.norm(pixels - project(center[None], P), axis=-1) > radius[:, None]
    visible &= ((pixels > 1) & (pixels < 319)).all(-1)
    cam, node = np.where(visible)
    chosen = pixels[cam, node]
    deriv = J[cam, node]
    proj = np.einsum('nij,j->ni', deriv, -direction)
    proj /= np.maximum(np.square(proj).sum(-1, keepdims=True), 1e-12)
    summaries = np.zeros((8, len(node), 2))
    for c in range(2):
        selected = cam == c
        lo, hi = np.quantile(chosen[selected], [.25, .75], axis=0)
        for j, center in enumerate(product(*zip(lo, hi))):
            w = np.exp(-.5 * np.square((chosen[selected] - center) / np.maximum(hi-lo, 12)).sum(1))
            summaries[c*4+j, selected] = (w / w.sum())[:, None] * proj[selected] / pose['depth_m']
    q0 = project(points, P)[cam, node]
    q1 = project(points + np.array([1e-7, -2e-7, 3e-7]), P)[cam, node]
    np.testing.assert_allclose(q1-q0, deriv @ np.array([1e-7, -2e-7, 3e-7]), atol=2e-8)
    dist2 = np.square(points[node, None] - points[None, node]).sum(2)
    covariance = PIXEL_SD**2 * (.8*np.eye(len(node)) + .2*np.exp(-dist2/(2*.01**2))*(cam[:,None]==cam))
    return node, deriv, summaries.reshape(8, -1), np.kron(np.linalg.cholesky(covariance), np.eye(2))


def tactile_grid(action, low, high):
    pose = action['pose']
    point, normal, direction = (np.array(pose[x]) for x in ('point','normal','loading_direction'))
    guide = np.eye(3)[np.argmin(abs(normal))]
    u = np.cross(normal, guide)
    v = np.cross(normal, u)
    xy = np.array(list(product(PITCH*np.arange(-3,4), repeat=2)))
    radial = np.square(xy).sum(1)
    depth = pose['depth_m']
    radius2 = 2*.009*depth-depth**2
    select = radial < radius2
    xy, radial = xy[select], radial[select]
    displaced = point - depth*(direction-(direction@normal)*normal)
    points = displaced + xy[:, :1]*u + xy[:, 1:]*v
    compression = (np.sqrt(.009**2-radial)-(.009-depth))*(direction@normal)
    W = interpolation(points, low, high, (7,7,7))
    B = (-W[:, :, None]*direction).reshape(len(W), -1)
    return B, compression, float(direction@normal)


def linear_contact(model, K, action, low, high):
    B, target, normal_projection = tactile_grid(action, low, high)
    B = B[:, model.free]
    stiffness = 75.
    while True:
        solver = splu(K + csc_matrix(stiffness * (B.T @ B)))
        u = solver.solve(stiffness * B.T @ target)
        force = stiffness * (target - B @ u)
        if (force > 1e-5).all():
            break
        keep = force > 1e-5
        B, target = B[keep], target[keep]
        if not len(B):
            raise ValueError('No active contact taxels')
    derivative_load = np.zeros((model.nd, 216))
    state = np.zeros(model.nd)
    state[model.free] = u
    element_force = np.einsum('tij,tj->ti', model.elements, state[model.dofs])
    np.add.at(derivative_load, (model.dofs.ravel(), np.repeat(model.region, 12)), element_force.ravel())
    DU_free = -solver.solve(derivative_load[model.free])
    DU = np.zeros_like(derivative_load)
    DU[model.free] = DU_free
    dforce = -stiffness * (B @ DU_free)
    np.testing.assert_allclose(K @ u, B.T @ force, atol=1e-10)
    pressure = force * normal_projection / PITCH**2
    np.testing.assert_allclose(pressure.sum()*PITCH**2, force.sum()*normal_projection, atol=1e-12)
    pressure_sd = np.sqrt((.08*pressure)**2 + 300.**2)
    return DU.reshape(len(model.points),3,216), dforce.sum(0)/force.sum()/.04, dforce*normal_projection/PITCH**2/pressure_sd[:,None], pressure, force.sum()


def build(actions):
    """Build the matched observation operator for any nonempty list of cube actions."""
    low, high = (np.asarray(actions[0]['pose'][key], dtype=float)
                 for key in ('bounds_low', 'bounds_high'))
    surface = SimpleNamespace(vertices=np.stack([low, high]))
    body = ElasticModel(surface, actions)
    K = body.matrix(np.ones(len(body.tets)))[body.free][:, body.free]
    points, normals = visible_grid(low, high)
    W = interpolation(points, low, high, (7,7,7))
    rows, audits = [], []
    for action in actions:
        DU, force, pressure, raw_pressure, total_force = linear_contact(body, K, action, low, high)
        node, camera, summary, noise = camera_map(points, normals, action)
        dpoint = (W[node] @ DU.reshape(len(body.points),-1)).reshape(len(node),3,216)
        pixel = (camera @ dpoint).reshape(-1,216)
        G = solve_triangular(noise, pixel, lower=True)
        A = summary @ noise
        S = solve_triangular(np.linalg.cholesky(A @ A.T), A, lower=True)
        rows.append((force, G, pressure, S))
        audits.append(dict(pixels=len(node)*2,taxels=len(pressure),pressure_kpa=[float(raw_pressure.min()/1000),float(raw_pressure.max()/1000)],
                           baseline_force_n=float(total_force)))
    return rows, audits, low, high


def nominal_indices(points,normals,action):
    P,eyes=cameras()
    pixels=project(points,P)
    pose=action['pose']
    point,normal,direction=(np.array(pose[k]) for k in ('point','normal','loading_direction'))
    valid=np.einsum('ni,cni->cn',normals,eyes[:,None]-points[None])>0
    for depth in np.linspace(-.014,pose['depth_m']+.002,17):
        center=point+normal*.009-direction*depth
        radius=1.2*280*.009/np.linalg.norm(eyes-center,axis=1)
        valid&=np.linalg.norm(pixels-project(center[None],P),axis=-1)>radius[:,None]
    valid&=((pixels>1)&(pixels<319)).all(-1)
    return np.where(valid)


class Operators:
    def __init__(self, actions):
        rows, _, lo, hi = build(actions)
        points, normals = visible_grid(lo, hi)
        self.actions = actions
        self.out=[]
        for idx,(action,row) in enumerate(zip(self.actions,rows)):
            cam,node=nominal_indices(points,normals,action)
            G=row[1]
            assert len(G)==2*len(node)
            _,V=np.linalg.eigh(G.T@G)
            U,_=np.linalg.qr(G@V[:,-K:])
            dist2=np.square(points[node,None]-points[None,node]).sum(2)
            R=.35**2*(.8*np.eye(len(node))+.2*np.exp(-dist2/(2*.01**2))*(cam[:,None]==cam))
            L=np.kron(np.linalg.cholesky(R),np.eye(2))
            basis=L@U
            self.out.append(dict(id=idx,index=cam*720+node,basis=basis,design=U.T@G,
                                 mean_noise=L,ideal=G.T@G))

    def observed(self, action, record):
        item=self.out[action]
        valid=record['visible'].ravel()[item['index']].repeat(2)
        y=record['displacement'].reshape(-1,2)[item['index']].ravel()
        if valid.mean()<.85:
            raise RuntimeError(f'Insufficient persistently visible tracks for action {action}')
        D=item['basis'][valid]
        inv=np.linalg.solve(D.T@D,D.T)
        clean=inv@y[valid]
        sensor=inv@item['mean_noise'][valid]
        return clean,sensor,valid,y
