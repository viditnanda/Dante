"""Independent chain-level verification of the labelled ownership resolution (Theorem 5.3).

Written as an independent check during review; it shares no code with Dante.

Run: python verify_ownership_chain.py [maximum degree, default 4]
No third-party dependencies. All ranks are computed over Q by exact integer
column elimination, not by Euler characteristic or reduction modulo a prime.
Enumerates the arrangement cells, computes the local kernel of d in degree k
from the equations equating the two assignments incident to each mixed form,
restricts the resulting closed decorations to cellular faces, checks closure
and boundary squared = 0, and computes the ranks of all boundary maps.
"""
import itertools as it
from collections import defaultdict
from functools import lru_cache
import math, sys

@lru_cache(None)
def cells(k):
    out=[]
    for p in range(k+1):
        for xs in it.product(range(p+2),repeat=k):
            if set(range(1,p+1))<=set(xs): out.append((p,xs))
    return out

def valid(cell,mask):
    for c,(p,xs) in enumerate(cell):
        ys=[xs[a] for a,b in enumerate(mask) if b&(1<<c)]
        if any(y==0 or y==p+1 for y in ys) or len(ys)!=len(set(ys)): return False
    return True

def closed(cell,k):
    ass=[m for m in it.product((1,2),repeat=k) if valid(cell,m)]
    adj=defaultdict(list)
    for m in ass:
        for a in range(k):
            mm=m[:a]+(3,)+m[a+1:]
            if not valid(cell,mm):continue
            other=m[:a]+(3-m[a],)+m[a+1:]
            # d of dx is -dxdy; d of dy is +dxdy. Both have same Leibniz sign.
            # hence coefficients agree in label-factor orientation.
            adj[m].append(other)
    seen=set(); bs=[]
    for m in ass:
        if m in seen:continue
        stack=[m];seen.add(m);comp=[]
        while stack:
            z=stack.pop();comp.append(z)
            for w in adj[z]:
                if w not in seen:seen.add(w);stack.append(w)
        bs.append(tuple(sorted(comp)))
    return bs

def faces(cell):
    p0=cell[0][0]
    for c,(p,xs) in enumerate(cell):
        if not p:continue
        for h in range(p+1):
            # h=0 lower endpoint, h=p upper endpoint, else merge levels h,h+1.
            ys=tuple(x-(x>h) for x in xs) # h=p: upper old p+1 -> p, old p -> p (new endpoint)
            target=cell[:c]+((p-1,ys),)+cell[c+1:]
            # lower -1; tie h sign (-1)^(h-1); upper likewise.
            sign=(-1)**(h+1+(p0 if c else 0))
            yield target,sign

def rank(cols):
    # Exact integer column elimination; divide out content at each step.
    piv={}
    for c in cols:
        c={i:v for i,v in c.items() if v}
        while c:
            i=min(c); a=c[i]
            if i not in piv:
                g=math.gcd(*c.values())
                piv[i]={j:v//g for j,v in c.items()}
                break
            p=piv[i]; b=p[i]
            g=math.gcd(a,b); a//=g; b//=g
            c={j:b*v for j,v in c.items()}
            for j,v in p.items():
                q=c.get(j,0)-a*v
                if q:c[j]=q
                else:c.pop(j,None)
            if c:
                g=math.gcd(*c.values())
                if g>1:c={j:v//g for j,v in c.items()}
    return len(piv)

def run(k):
    groups=[[] for _ in range(k+1)]; index=[{} for _ in groups]
    for cell in it.product(cells(k),repeat=2):
        j=sum(z[0] for z in cell)-k
        if j<0:continue
        for b in closed(cell,k):
            ii=len(groups[j]);groups[j].append((cell,b))
            for m in b:index[j][(cell,m)]=ii
    mats=[[] for _ in groups]
    for j in range(1,k+1):
        for cell,b in groups[j]:
            full=defaultdict(int)
            for target,sign in faces(cell):
                for m in b:
                    if valid(target,m):full[(target,m)]+=sign
            col={}
            for (target,m),v in full.items():
                if not v:continue
                i=index[j-1][(target,m)]
                if i in col:assert col[i]==v
                col[i]=v
            for i,v in col.items():
                cell2,b2=groups[j-1][i]
                assert all(full[(cell2,m)]==v for m in b2)
            mats[j].append(col)
    for j in range(2,k+1):
        for c in mats[j]:
            d=defaultdict(int)
            for i,a in c.items():
                for l,b in mats[j-1][i].items():d[l]+=a*b
            assert not any(d.values())
    ranks=[0]+[rank(mats[j]) for j in range(1,k+1)]+[0]
    dim=[len(g) for g in groups]
    h=[dim[j]-ranks[j]-ranks[j+1] for j in range(k+1)]
    expect=math.factorial(k)*sum(math.factorial(c)*math.comb(k+c+1,2*c+1) for c in range(k+1))
    print(k, 'dims',dim,'ranks',ranks[1:-1],'homology',h,'expected',expect,flush=True)
    assert h==[expect]+[0]*k
if __name__ == "__main__":
    maximum = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    for k in range(1, maximum + 1):
        run(k)
