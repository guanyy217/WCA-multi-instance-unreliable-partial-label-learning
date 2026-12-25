"""Original paired one-RMS selection rule from the archived experiment."""
import numpy as np


def pick(u,names):
    # The reduced grid lists graphs in ascending k, T, depth order and then encoders.
    # Prefer short paths before small k inside one paired RMS of the largest gain.
    s=u.sum(1)
    leader=int(s.argmax())
    delta=u[leader][None]-u
    in_band=delta.sum(1)<=np.sqrt(np.square(delta).sum(1))+1.e-10
    def cost(i):
        nm=names[i]
        if nm.startswith('graph_'):
            return (0,int(nm.split('_D')[-1]),i)
        return (1,0,i)
    winner=next(j for j in sorted(range(len(names)),key=cost) if in_band[j])
    return winner,leader,s,in_band
