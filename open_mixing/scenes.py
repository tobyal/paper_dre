"""Deterministic inputs. Paths form ordered endpoint pairs in world coordinates."""
import numpy as np
from scipy.stats import qmc

SCENES = {
    'single': (52, 1, 0), 'curve': (53, 64, 1), 'sparse': (54, 1024, 2),
    'dense': (55, 256, 2), 'comb': (56, 192, 1),
    'heldout_curve': (601, 96, 0), 'heldout_sparse': (602, 900, 2),
    'heldout_dense': (603, 300, 1),
}
VIEWS = {'overview': (-1., 1., -1., 1.), 'crop': (-.37, .41, -.29, .32)}


def scene(name):
    seed, count, texture = SCENES[name]
    rng = np.random.default_rng(seed)
    kind = name.removeprefix('heldout_')
    if kind == 'single':
        a, b, r = [[-.72,.04]], [[.71,-.03]], [.052]
    elif kind == 'curve':
        t = np.linspace(0, 2*np.pi, count+1) + rng.uniform(-1, 1)
        path = np.c_[.69*np.sin(2*t), .59*np.cos(3*t)]
        a, b, r = path[:-1], path[1:], .017+.009*np.sin(t[:-1])**2
    elif kind == 'comb':
        t = np.linspace(-.8, .8, count//3)
        a = np.vstack([np.c_[t, -.76+.04*np.sin(8*t)], np.c_[.76+.04*np.cos(6*t),t], np.c_[t,.74+.06*np.cos(6*t)]])
        b = np.vstack([np.c_[t+.04, .76+.04*np.sin(8*t)], np.c_[-.76+.04*np.cos(6*t),t+.07], np.c_[t-.18,-.67+.06*np.cos(6*t)]])
        r = np.tile([.009, .011, .007], count//3)
    else:
        extent = .3 if kind == 'dense' else 1.45
        a = rng.uniform(-extent, extent, (count, 2))
        b = a+rng.uniform(-.26, .26, (count, 2))
        r = rng.uniform(.008,.033,count) if kind == 'dense' else rng.uniform(.003,.013,count)
    strokes = np.zeros((count,8),'f4')
    strokes[:,:4] = np.column_stack((a,b))
    strokes[:,4] = r
    return strokes, texture


def offsets(n):
    return qmc.Sobol(2, scramble=True, seed=202612112).random_base2(int(np.ceil(np.log2(n))))[:n].astype('f4')


def source_image(n=128):
    y,x = np.mgrid[:n,:n]/n
    return np.stack([.13+.77*((np.floor(x*12)+np.floor(y*12))%2),
                     .12+.74*(np.sin(43*x+19*y)>.25),
                     .18+.65*(np.sin(31*y-12*x)>0)],axis=-1).astype('f4')
