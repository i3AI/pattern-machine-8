"""Short-window input adaptation for a calibrated quadratic Unit."""
import numpy as np
from .unit import quant, ridge, bias, taps, features, H, W

STEP = 64


class Tracker:
    """Predict using the previous chunk's choice. Update only after emission."""
    def __init__(self, unit, adapt, switch_margin=1.):
        self.switch_margin = switch_margin
        self.pick = unit.pick
        self.adapt = adapt
        mu, p = unit.f
        n = unit.x.shape[1] + unit.ports.shape[2]
        self.eye = self.rotation = np.eye(n)
        self.linear = p[:n]
        self.offset = mu @ p
        self.i, self.j = np.triu_indices(n,1)
        # Symmetric form of the same quadratic projection as unit.features.
        i,j = np.triu_indices(n)
        self.quad = np.zeros((n,n,2))
        self.quad[i,j] = self.quad[j,i] = p[n:] / np.where(i==j,1.,np.sqrt(2.))[:,None]
        z = self.project(unit.data(unit.x,unit.ports))
        self.radius = np.median(np.linalg.norm(z,axis=1))
        self.spread = max(.04,np.median(abs(np.linalg.norm(z,axis=1)-self.radius)))

    def project(self, x):
        n = x.shape[-1]
        terms = (x @ self.quad.reshape(n,-1)).reshape(*x.shape,2)
        return x @ self.linear + np.einsum('...jk,...j->...k',terms,x) - self.offset

    def emit(self, core, candidates):
        extra = candidates[:,self.pick] if self.pick >= 0 else np.zeros_like(candidates[:,0])
        return quant(self.project(np.column_stack((core,extra)) @ self.rotation))

    def update(self, core, candidates):
        x = np.concatenate((np.broadcast_to(core,(3,*core.shape)),candidates.transpose(1,0,2)),axis=2)
        if self.adapt:
            x = np.concatenate((x @ self.rotation,x))
        z = self.project(x)
        length = np.linalg.norm(z,axis=-1)
        loss = np.median(abs(length-self.radius),axis=1)
        if self.adapt:
            loss[3:] *= 1.35  # require evidence to reset the input frame
        best = int(loss.argmin())
        if self.switch_margin > 1 and self.pick >= 0:
            hold = self.pick + 3*int(np.argmin(loss[self.pick::3]))
            if self.switch_margin*loss[best] >= loss[hold]:
                best = hold
        self.pick = best % 3
        if not self.adapt:
            return
        if best >= 3:
            self.rotation = self.eye
        if loss[best] > .35*self.radius:
            return
        # Derivative of code length with respect to pairwise input rotations.
        u = x[best]
        unit = z[best] / np.maximum(length[best,:,None],1e-8)
        grad = unit @ self.linear.T + 2*np.einsum('bjk,bk->bj',(u @ self.quad.reshape(u.shape[1],-1)).reshape(*u.shape,2),unit)
        i,j = self.i,self.j
        jac = u[:,i]*grad[:,j] - u[:,j]*grad[:,i]
        error = np.clip(self.radius-length[best],-.25,.25)
        normal = jac.T @ jac
        normal.flat[::len(i)+1] += 16.
        delta = np.linalg.solve(normal,jac.T @ error)
        delta *= min(.55,.06/max(np.linalg.norm(delta),1e-8))
        skew = np.zeros_like(self.eye)
        skew[i,j],skew[j,i] = delta/2,-delta/2
        # Cayley update, keeping the input transform orthogonal.
        self.rotation = self.rotation @ np.linalg.solve(self.eye-skew,self.eye+skew)


def design(z):
    return bias(taps(z,np.arange(5,len(z))))


def fit_history(history):
    """Past emitted codes only, never future samples from the current block."""
    z = history[-W:]
    return ridge(design(z)[:-H], z[5+H:])


def fit_down(history):
    left, right, z = (a[-W:] for a in history)
    prior = ridge(design(z)[:-1],z[6:])
    decoders = [ridge(bias(features(np.column_stack((z,other)))),target)
                for other,target in ((right,left),(left,right))]
    return prior,decoders


def feedback(children, prior, decoders, units):
    out = []
    for k,obs in enumerate(children):
        design_x = features(np.column_stack((prior,children[1-k])))
        proposal = bias(design_x) @ decoders[k]
        dev = abs(np.linalg.norm(obs,axis=1)-units[k].radius)
        ratio = np.maximum(0.,dev/(3*units[k].spread)-1)
        weight = .8 * ratio/(1+ratio)
        out.append(quant(obs + weight[:,None]*(proposal-obs)))
    return out
