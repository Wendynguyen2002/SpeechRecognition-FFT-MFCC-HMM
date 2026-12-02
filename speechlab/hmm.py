"""Diagonal Gaussian-mixture HMM, EM/Baum-Welch with independent utterances.

No hmmlearn dependency. A separate left-to-right GMM-HMM is fit per vowel.
Sequences are never concatenated across speaker boundaries in forward/backward.
"""
import numpy as np
from scipy.special import logsumexp
from sklearn.cluster import KMeans

class GMMHMM:
    def __init__(self,n_states=3,n_mixes=1,n_iter=15,tol=1e-2,random_state=42,min_covar=1e-3):
        self.n_states=n_states;self.n_mixes=n_mixes;self.n_iter=n_iter
        self.tol=tol;self.random_state=random_state;self.min_covar=min_covar
        self.history=[]

    def _init(self,seqs):
        s,m=self.n_states,self.n_mixes
        x=np.vstack(seqs)
        d=x.shape[1]
        self.means=np.zeros((s,m,d));self.vars=np.ones((s,m,d))
        self.mixweights=np.full((s,m),1/m)
        # distribute examples in temporal order; avoids initialization collapse.
        split=[[] for _ in range(s)]
        for seq in seqs:
            for i,t in enumerate(np.array_split(seq,s)):
                if len(t):split[i].append(t)
        gv=np.maximum(np.var(x,axis=0),self.min_covar)
        for i in range(s):
            data=np.vstack(split[i]) if split[i] else x
            if m==1 or len(data)<m:
                self.means[i]=np.mean(data,axis=0)
            else:
                km=KMeans(n_clusters=m,random_state=self.random_state,n_init=3).fit(data)
                self.means[i]=km.cluster_centers_
            self.vars[i]=gv
        self.logtrans=np.full((s,s),-np.inf)
        for i in range(s):
            self.logtrans[i,i]=np.log(.65 if i<s-1 else 1.0)
            if i<s-1:self.logtrans[i,i+1]=np.log(.35)

    def _log_components(self,x):
        # (time, state, mixture); Gaussian diag log density
        diff=x[:,None,None,:]-self.means[None,:,:,:]
        logg=-.5*(np.sum(np.log(2*np.pi*self.vars)[None,:,:,:]+diff**2/self.vars[None,:,:,:],axis=3))
        return logg + np.log(np.maximum(self.mixweights,1e-15))[None,:,:]

    def _fb(self,log_emit):
        t,s=log_emit.shape
        alpha=np.full((t,s),-np.inf)
        alpha[0,0]=log_emit[0,0]
        for i in range(1,t):
            alpha[i]=log_emit[i]+logsumexp(alpha[i-1,:,None]+self.logtrans,axis=0)
        ll=logsumexp(alpha[-1])
        beta=np.zeros((t,s))
        for i in range(t-2,-1,-1):
            beta[i]=logsumexp(self.logtrans+log_emit[i+1][None,:]+beta[i+1][None,:],axis=1)
        gamma=np.exp(np.clip(alpha+beta-ll,-740,0))
        xi=np.zeros((s,s))
        for i in range(t-1):
            xi+=np.exp(np.clip(alpha[i,:,None]+self.logtrans+log_emit[i+1][None,:]+beta[i+1][None,:]-ll,-740,0))
        return ll,gamma,xi

    def fit(self,seqs):
        seqs=[np.asarray(z,dtype=np.float64) for z in seqs]
        if not seqs or any(z.ndim!=2 or len(z)<self.n_states for z in seqs):
            raise ValueError('Each utterance must be a 2D sequence with enough frames')
        self._init(seqs)
        s,m,d=self.means.shape
        self.history=[]
        for it in range(self.n_iter):
            trans=np.zeros((s,s));weights=np.zeros((s,m))
            means_num=np.zeros((s,m,d));sq_num=np.zeros((s,m,d))
            total_ll=0.
            for x in seqs:
                comps=self._log_components(x)
                e=logsumexp(comps,axis=2)
                ll,gamma,xi=self._fb(e)
                total_ll+=ll
                trans+=xi
                resp=gamma[:,:,None]*np.exp(np.clip(comps-e[:,:,None],-740,0))
                weights+=np.sum(resp,axis=0)
                means_num+=np.einsum('tsm,td->smd',resp,x)
                sq_num+=np.einsum('tsm,td->smd',resp,x*x)
            self.history.append(float(total_ll))
            oldmeans=self.means.copy();oldvars=self.vars.copy()
            safe=np.maximum(weights,1e-9)
            self.means=means_num/safe[:,:,None]
            self.vars=np.maximum(sq_num/safe[:,:,None]-self.means**2,self.min_covar)
            # Retain old components if a Gaussian receives no mass.
            dead=weights<1e-6
            self.means[dead]=oldmeans[dead]
            self.vars[dead]=oldvars[dead]
            self.mixweights=np.maximum(weights,1e-8)
            self.mixweights/=self.mixweights.sum(axis=1,keepdims=True)
            for i in range(s):
                allowed=[i]+([i+1] if i<s-1 else [])
                z=trans[i,allowed]+1e-3
                z=z/z.sum()
                self.logtrans[i,allowed]=np.log(z)
            if it>0 and abs(self.history[-1]-self.history[-2])<self.tol:
                break
        return self

    def score(self,x):
        comps=self._log_components(np.asarray(x,dtype=float))
        ll,_,_=self._fb(logsumexp(comps,axis=2))
        return float(ll)


def predict_hmm(features,models):
    scores={label:model.score(features) for label,model in models.items()}
    return max(scores,key=scores.get),scores
