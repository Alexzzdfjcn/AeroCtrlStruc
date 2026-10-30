"""SI material moments and strain-energy equivalence; no fitted material moduli."""

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import nnls

from Nastran.beam_plate_geometry import require
from Nastran.skinless_model import element_mass


@dataclass
class Moments:
    mass: float = 0.
    first: np.ndarray = field(default_factory=lambda: np.zeros(3))
    second: np.ndarray = field(default_factory=lambda: np.zeros((3, 3)))

    def add(self, mass, center, inertia, weight=1.):
        mass, inertia = mass*weight, np.asarray(inertia)*weight
        center = np.asarray(center)
        self.mass += mass
        self.first += mass*center
        self.second += .5*np.trace(inertia)*np.eye(3)-inertia+mass*np.outer(center, center)

    def merge(self, other):
        self.mass += other.mass
        self.first += other.first
        self.second += other.second

    def properties(self):
        require(self.mass > 0, 'Empty structural mass group.')
        center = self.first/self.mass
        covariance = self.second/self.mass-np.outer(center, center)
        inertia = self.mass*(np.trace(covariance)*np.eye(3)-covariance)
        return dict(mass_kg=float(self.mass), cg_m=center.tolist(),
                    inertia_cg_kg_m2=((inertia+inertia.T)/2).tolist())


def source_moments(model, ids=None):
    result = Moments()
    for eid in (model.elements if ids is None else ids):
        result.add(*element_mass(model, model.elements[eid]))
    return result


def covariance(mass, inertia):
    return (.5*np.trace(inertia)*np.eye(3)-inertia)/mass


def span_fragment(model, element, mass_data, lo, hi):
    """Integrate the actual part of a wall/beam between two Y planes."""
    mass, center, inertia = mass_data
    p = np.array([model.nodes[n].xyz for n in element.node_ids])
    if element.type == 'CBEAM':
        p = p+np.array([element.wa, element.wb])
        dy = p[1, 1]-p[0, 1]
        fractions = sorted(((lo-p[0, 1])/dy, (hi-p[0, 1])/dy))
        a, b = max(0., fractions[0]), min(1., fractions[1])
        if b <= a:
            return None
        vector = p[1]-p[0]; weight = b-a
        c = p[0]+(a+b)/2*vector
        cov = covariance(mass, inertia)+(weight**2-1)*np.outer(vector, vector)/12
        return mass*weight, c, mass*weight*(np.trace(cov)*np.eye(3)-cov)
    polygon = list(p)
    for bound, sign in ((lo, 1), (hi, -1)):
        if not np.isfinite(bound):
            continue
        out = []
        for a, b in zip(polygon, polygon[1:]+polygon[:1]):
            da, db = sign*(a[1]-bound), sign*(b[1]-bound)
            if da >= 0:
                out.append(a)
            if da*db < 0:
                out.append(a+(b-a)*da/(da-db))
        polygon = out
        if len(polygon) < 3:
            return None
    normal = np.cross(p[1]-p[0], p[2]-p[0]); area = np.linalg.norm(normal)/2
    normal /= 2*area
    t = model.properties[element.pid].t
    result = Moments()
    for a, b in zip(polygon[1:-1], polygon[2:]):
        tri = np.array([polygon[0], a, b]); c = tri.mean(0)
        weight = np.linalg.norm(np.cross(a-tri[0], b-tri[0]))/(2*area)
        if weight <= 1e-14:
            continue
        delta = tri-c
        cov = delta.T@delta/12+t*t*np.outer(normal, normal)/12
        result.add(mass*weight, c, mass*weight*(np.trace(cov)*np.eye(3)-cov))
    if result.mass <= 0:
        return None
    value = result.properties()
    return result.mass, np.array(value['cg_m']), np.array(value['inertia_cg_kg_m2'])


def plane_stress(E, nu):
    return E/(1-nu*nu)*np.array([[1., nu, 0.], [nu, 1., 0.], [0., 0., (1-nu)/2]])


def strain_projection(a, b, z):
    """Engineering [ex,ey,gxy,kx,ky,kxy,gxz,gyz] to a wall plane."""
    def normal(v):
        x, y, n = v
        v0 = np.array([x*x, y*y, x*y])
        return np.r_[v0, -z*v0, x*n, y*n]
    x, y, n = a; u, v, w = b
    xy = np.array([2*x*u, 2*y*v, x*v+y*u])
    shear = np.r_[xy, -z*xy, x*w+n*u, y*w+n*v]
    return np.vstack((normal(a), normal(b), shear))


def material_energy(model, element, frame, origin, mass_data=None):
    """Integrate physical walls/stringers, including their finite section moments.

    Near-vertical thin walls have free thickness-normal Poisson contraction.
    Curved face walls retain their plane-stress stiffness in the actual tangent.
    Closed-section warping is checked separately using the shear-flow solution.
    """
    mass, center, inertia = mass_data or element_mass(model, element)
    prop = model.properties[element.pid]
    material = model.materials[prop.mid1 if element.type == 'CTRIA3' else prop.mid]
    rho = material.rho
    require(rho > 0, 'Source material has no physical density.')
    z = float((center-origin)@frame[:, 2])
    varz = float(frame[:, 2]@covariance(mass, inertia)@frame[:, 2])
    if element.type == 'CTRIA3':
        p = np.array([model.nodes[n].xyz for n in element.node_ids])
        a = p[1]-p[0]; a /= np.linalg.norm(a)
        normal = np.cross(p[1]-p[0], p[2]-p[0]); normal /= np.linalg.norm(normal)
        b = np.cross(normal, a)
        a, b = a@frame, b@frame
        Q = plane_stress(material.e, material.nu)
        if abs(normal@frame[:, 2]) < .2:
            free = np.array([a[2]**2, b[2]**2, 2*a[2]*b[2]])
            denom = float(free@Q@free)
            if denom > 0:
                Q = Q-np.outer(Q@free, Q@free)/denom
        P = strain_projection(a, b, z)
        derivative = strain_projection(a, b, 1.)-strain_projection(a, b, 0.)
        return mass/rho*(P.T@Q@P+varz*derivative.T@Q@derivative)
    require(element.type == 'CBEAM', 'Unsupported source stiffness member.')
    p = np.array([model.nodes[n].xyz for n in element.node_ids])
    direction = p[1]+element.wb-p[0]-element.wa
    direction /= np.linalg.norm(direction)
    a = direction@frame
    P = strain_projection(a, a, z)[0]
    derivative = strain_projection(a, a, 1.)[0]-strain_projection(a, a, 0.)[0]
    return material.e*mass/rho*(np.outer(P, P)+varz*np.outer(derivative, derivative))


def check_constitutive(A, B, D, S, length):
    H = np.block([[A, B/length], [B.T/length, D/length**2]])
    require(np.isfinite(H).all() and np.isfinite(S).all(), 'Nonfinite generalized stiffness.')
    asymmetry = np.linalg.norm(H-H.T)/max(np.linalg.norm(H), 1e-30)
    eig = np.linalg.eigvalsh((H+H.T)/2)
    seig = np.linalg.eigvalsh((S+S.T)/2)
    require(asymmetry < 1e-10 and eig.min() > 0 and seig.min() > 0,
            'The normalized ABD or transverse shear stiffness is not positive definite.')
    return dict(symmetry_residual=float(asymmetry), scaled_min_eigenvalue=float(eig.min()),
                scaled_condition=float(eig.max()/eig.min()), shear_min_eigenvalue=float(seig.min()))


def add_generalized_shell(model, pid, area, H, h):
    """MSC: A=t*G1, B=t^2*G4, D=t^3*G2/12, S=ts*G3.

    All densities and NSM are zero: known physical material mass is transferred
    independently, including its real centre and rotational tensor.
    """
    require(area > 0 and h > 0, 'Invalid generalized-shell normalization.')
    H = (H+H.T)/(2*area)
    A, source_B, D, S = H[:3, :3], H[:3, 3:6], H[3:6, 3:6], H[6:, 6:]
    check_constitutive(A, source_B, D, S, max(np.sqrt(area), h))
    # MSC 2024.1 QRG PSHELL remark 9: MID4's MAT2 G33 must be zero.
    # Preserve the source B66 as an explicit representation limitation, rather
    # than putting an unsupported coefficient on a native material card.
    B = source_B.copy(); B[2, 2] = 0.
    metrics = check_constitutive(A, B, D, S, max(np.sqrt(area), h))
    mid = 100000+4*pid
    def mat2(mid, matrix):
        model.add_mat2(mid, matrix[0, 0], matrix[0, 1], matrix[0, 2],
                       matrix[1, 1], matrix[1, 2], matrix[2, 2], rho=0.)
    mat2(mid, A/h); mat2(mid+1, 12*D/h**3)
    shear = np.zeros((3, 3)); shear[:2, :2] = S/h
    mat2(mid+2, shear)
    coupling = None
    if np.linalg.norm(B) > 1e-14*max(np.linalg.norm(A)*h, 1.):
        coupling = mid+3
        mat2(coupling, B/h**2)
    model.add_pshell(pid, mid, h, mid2=mid+1, mid3=mid+2, mid4=coupling,
                     twelveIt3=1., tst=1., nsm=0., z1=-h/2, z2=h/2)
    scale = np.diag([1., 1., 1., 1/h, 1/h, 1/h, 1., 1.])
    ignored = scale@H@scale
    omitted = np.zeros((8, 8)); omitted[:6, 6:] = ignored[:6, 6:]
    omitted[6:, :6] = ignored[6:, :6]
    metrics['unrepresented_shear_coupling_relative'] = float(np.linalg.norm(omitted)/max(np.linalg.norm(ignored), 1e-30))
    abd = np.block([[A, source_B/h], [source_B.T/h, D/h**2]])
    metrics['unrepresented_mid4_B66_relative'] = float(np.sqrt(2)*abs(source_B[2, 2])/h/max(np.linalg.norm(abd), 1e-30))
    metrics['mid4_representation_status'] = ('B66_NOT_REPRESENTED_BY_APPROVED_PSHELL_MAT2'
        if metrics['unrepresented_mid4_B66_relative'] > 1e-10 else 'PASS')
    return dict(A_N_per_m=A.tolist(), B_source_N=source_B.tolist(), B_N=B.tolist(), D_Nm=D.tolist(), S_N_per_m=S.tolist(),
                normalization_thickness_m=float(h), **metrics)


def add_mass_tensor(model, eid, nid, mass, inertia, offset=None):
    """Principal-axis CONM2 avoids signed-product and near-PSD reader defects."""
    values, axes = np.linalg.eigh((inertia+inertia.T)/2)
    require(values.min() >= -1e-8*max(values.max(), 1.), 'Indefinite physical mass tensor.')
    values = np.maximum(values, 0.)
    origin = np.asarray(model.nodes[nid].xyz)
    if offset is not None:
        # Keep offset in BASIC on a separate mass GRID, rather than mixing it
        # with the principal-axis tensor coordinate system.
        require(np.linalg.norm(offset) == 0, 'Use the physical CG as the mass GRID.')
    cid = 4000000+nid
    x, y = axes[:, 0], axes[:, 1]
    z = np.cross(x, y)
    model.add_cord2r(cid, origin, origin+z, origin+x)
    model.add_conm2(eid, nid, float(mass), cid=cid,
        I=[values[0], 0., values[1], 0., 0., values[2]], comment='Transferred SOURCE STRUCTURAL material mass; no payload')


def section_flexibility(L, loads):
    """Six-column Timoshenko segment compliance design, in its local axes."""
    design = []
    for force, moment in loads:
        fx, fy, fz = force; mx, my, mz = moment
        block = np.zeros((6, 6))  # 1/EA,1/EIy,1/EIz,1/GJ,1/GAy,1/GAz
        block[0, 0] = fx*L
        block[1, 2] = fy*L**3/3+mz*L**2/2
        block[5, 2] = fy*L**2/2+mz*L
        block[2, 1] = fz*L**3/3-my*L**2/2
        block[4, 1] = -fz*L**2/2+my*L
        block[3, 3] = mx*L
        block[1, 4] = fy*L; block[2, 5] = fz*L
        block[:3] /= L
        design.append(block)
    return np.vstack(design)


def identify_segment(L, loads, responses, known=None):
    design = section_flexibility(L, loads)
    values = np.array(responses, dtype=float).copy(); values[:, :3] /= L
    target = values.ravel()
    scale = np.linalg.norm(design, axis=0)
    require(np.all(scale > 0), 'Incomplete six-load body identification.')
    if known is None:
        coeff, _ = nnls(design/scale, target)
        coeff /= scale
    else:
        coeff = np.zeros(6)
        coeff[:3] = [1/known[k] for k in ('EA_N', 'EI_y_Nm2', 'EI_z_Nm2')]
        remainder = target-design[:, :3]@coeff[:3]
        fitted, _ = nnls(design[:, 3:]/scale[3:], remainder)
        coeff[3:] = fitted/scale[3:]
    require(np.all(coeff[:4] > 0), 'Nonpositive axial/bending/torsional compliance in body identification: '+str(coeff.tolist()))
    residual = float(np.linalg.norm(design@coeff-target)/max(np.linalg.norm(target), 1e-30))
    names = ('EA_N', 'EI_y_Nm2', 'EI_z_Nm2', 'GJ_Nm2', 'GA_y_N', 'GA_z_N')
    result = {k: float(1/v) if v > 1e-20 else None for k, v in zip(names, coeff)}
    return dict(**result, identification_relative_residual=residual,
                status='PASS' if residual <= .1 else 'BEAM_REPRESENTATION_LIMITATION')
