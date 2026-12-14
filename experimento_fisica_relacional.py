#!/usr/bin/env python3
"""Pruebas relacionales de física en video: en píxeles (estilo Principia) frente a elevadas a 3D.

Reproduce la ronda final del experimento: renderiza videos sintéticos de dos bolas idénticas en caída libre,
mide centroide y momentos de la silueta de cada bola, y compara las pruebas en píxeles con la prueba 3D
studentizada, con umbrales conformales (alfa = 0.05).

Uso:
    python experimento_fisica_relacional.py --escala 1.0     # 3.000 videos, unos 8 minutos en 2 núcleos
    python experimento_fisica_relacional.py --escala 0.05    # prueba rápida
Requiere gcc, numpy, scipy, pandas y opencv-python. Los resultados quedan junto a este archivo.
"""
import argparse, ctypes, pathlib, subprocess, tempfile, time
import numpy as np, pandas as pd, cv2
from scipy.stats import mannwhitneyu

C_SRC = '\n#include <math.h>\n#include <stdint.h>\n#include <stddef.h>\nstatic inline double clamp01(double x){ return x<0?0:(x>1?1:x); }\nstatic inline double fract(double x){ return x - floor(x); }\nstatic inline uint32_t hsh(int x, int y, uint32_t s){ uint32_t h=(uint32_t)x*374761393u+(uint32_t)y*668265263u+s*2246822519u; h=(h^(h>>13))*1274126177u; return h^(h>>16); }\nstatic inline double vnoise(double x,double y,uint32_t s){ int xi=(int)floor(x), yi=(int)floor(y); double xf=x-xi, yf=y-yi;\n  double u=xf*xf*(3-2*xf), v=yf*yf*(3-2*yf);\n  double a=(hsh(xi,yi,s)&0xffff)/65535.0, b=(hsh(xi+1,yi,s)&0xffff)/65535.0, c=(hsh(xi,yi+1,s)&0xffff)/65535.0, d=(hsh(xi+1,yi+1,s)&0xffff)/65535.0;\n  return a+(b-a)*u+(c-a)*v+(a-b-c+d)*u*v; }\nstatic double fbm(double x,double y,uint32_t s){ double r=0,amp=0.5,fr=1; for(int o=0;o<4;o++){ r+=amp*vnoise(x*fr,y*fr,s+o*101u); amp*=0.5; fr*=2.0;} return r; }\n/* p: 0 f,1 cx,2 cy,3 pitch,4 hcam,5 halfw,6 Dwall,7 Hroom,8-10 light,11 Lint,12 amb,13 tile,14-16 floorA,17-19 floorB,\n      20-22 backwall,23-25 sidewall,26-28 ceiling,29 seed,30 nb, 31+4i: R,r,g,b */\nstatic int hit_spheres(const double* o,const double* d,const double* C,const double* p,int nb,double tmax,int skip,double* tbest){\n  int id=-1; double best=tmax;\n  for(int i=0;i<nb;i++){ if(i==skip) continue; double R=p[31+4*i];\n    double ox=o[0]-C[3*i],oy=o[1]-C[3*i+1],oz=o[2]-C[3*i+2];\n    double b=ox*d[0]+oy*d[1]+oz*d[2]; double c=ox*ox+oy*oy+oz*oz-R*R; double disc=b*b-c;\n    if(disc>0){ double t=-b-sqrt(disc); if(t>1e-6 && t<best){best=t; id=i;} } }\n  *tbest=best; return id; }\nvoid render_video(const double* p,const double* centers,int T,int H,int W,uint8_t* rgb,uint8_t* ids){\n  double f=p[0],cx=p[1],cy=p[2],th=p[3],hc=p[4],hw=p[5],D=p[6],Hr=p[7];\n  double Lp[3]={p[8],p[9],p[10]}; double Li=p[11],amb=p[12],tile=p[13]; uint32_t seed=(uint32_t)p[29]; int nb=(int)p[30];\n  double ct=cos(th), st=sin(th);\n  double pcx[3],pcy[3],pw[3],ph[3],pc[3][3];\n  for(int k=0;k<3;k++){ pcx[k]=-2.2+2.2*k+0.6*(vnoise(k*3.1,1.7,seed+7)-0.5); pcy[k]=hc-1.55+0.5*(vnoise(k*2.3,4.1,seed+9)-0.5);\n    pw[k]=0.55+0.45*vnoise(k*5.7,2.2,seed+11); ph[k]=0.45+0.35*vnoise(k*1.9,7.3,seed+13);\n    for(int j=0;j<3;j++) pc[k][j]=0.15+0.8*vnoise(k*4.3+j*1.1,j*2.9,seed+17); }\n  for(int t=0;t<T;t++){ const double* C=centers+(size_t)t*nb*3;\n   for(int v=0;v<H;v++) for(int u=0;u<W;u++){\n    double dc0=(u+0.5-cx)/f, dc1=(v+0.5-cy)/f, dc2=1.0; double n0=sqrt(dc0*dc0+dc1*dc1+dc2*dc2); dc0/=n0; dc1/=n0; dc2/=n0;\n    double d[3]={dc0, ct*dc1+st*dc2, -st*dc1+ct*dc2}; double o[3]={0,0,0};\n    double tbest=1e30; int surf=-1;\n    if(d[1]>1e-9){ double tt=hc/d[1]; if(tt<tbest){tbest=tt;surf=0;} }\n    if(d[1]<-1e-9){ double tt=(hc-Hr)/d[1]; if(tt<tbest){tbest=tt;surf=1;} }\n    if(d[2]>1e-9){ double tt=D/d[2]; if(tt<tbest){tbest=tt;surf=2;} }\n    if(d[0]>1e-9){ double tt=hw/d[0]; if(tt<tbest){tbest=tt;surf=3;} }\n    if(d[0]<-1e-9){ double tt=-hw/d[0]; if(tt<tbest){tbest=tt;surf=4;} }\n    double ts; int sid=hit_spheres(o,d,C,p,nb,tbest,-1,&ts);\n    double P[3],N[3],alb[3]; int obj=0;\n    if(sid>=0){ tbest=ts; obj=sid+1; for(int k=0;k<3;k++) P[k]=o[k]+ts*d[k];\n      double R=p[31+4*sid]; for(int k=0;k<3;k++){ N[k]=(P[k]-C[3*sid+k])/R; alb[k]=p[32+4*sid+k]; } }\n    else { for(int k=0;k<3;k++) P[k]=o[k]+tbest*d[k];\n      if(surf==0){ N[0]=0;N[1]=-1;N[2]=0; double a=P[0]/tile, b=P[2]/tile; int par=((int)floor(a)+(int)floor(b))&1;\n        double ex=fmin(fract(a),1-fract(a))*tile, ez=fmin(fract(b),1-fract(b))*tile; double grout=clamp01(fmin(ex,ez)/0.008);\n        double grain=0.82+0.36*fbm(P[0]*3.0,P[2]*14.0,seed+3);\n        for(int k=0;k<3;k++) alb[k]=(par?p[14+k]:p[17+k])*grain*(0.55+0.45*grout); }\n      else if(surf==1){ N[0]=0;N[1]=1;N[2]=0; for(int k=0;k<3;k++) alb[k]=p[26+k]; }\n      else if(surf==2){ N[0]=0;N[1]=0;N[2]=-1; double nz=0.9+0.2*fbm(P[0]*2.0,P[1]*2.0,seed+5);\n        for(int k=0;k<3;k++) alb[k]=p[20+k]*nz;\n        if(P[1]>hc-0.12) for(int k=0;k<3;k++) alb[k]=0.25*(k==0?1.0:(k==1?0.7:0.45));\n        for(int q=0;q<3;q++){ if(fabs(P[0]-pcx[q])<pw[q]*0.5 && fabs(P[1]-pcy[q])<ph[q]*0.5){\n          double fr=(fabs(P[0]-pcx[q])>pw[q]*0.5-0.03||fabs(P[1]-pcy[q])>ph[q]*0.5-0.03);\n          double pat=fbm(P[0]*5.0+q,P[1]*5.0,seed+31+q);\n          for(int k=0;k<3;k++) alb[k]=fr?0.08:pc[q][k]*(0.5+pat); } } }\n      else { N[0]=(surf==3)?-1:1; N[1]=0; N[2]=0; double nz=0.92+0.16*fbm(P[2]*2.0,P[1]*2.0,seed+19);\n        for(int k=0;k<3;k++) alb[k]=p[23+k]*nz; } }\n    double L[3]={Lp[0]-P[0],Lp[1]-P[1],Lp[2]-P[2]}; double dist=sqrt(L[0]*L[0]+L[1]*L[1]+L[2]*L[2]); for(int k=0;k<3;k++) L[k]/=dist;\n    double diff=N[0]*L[0]+N[1]*L[1]+N[2]*L[2]; if(diff<0) diff=0;\n    double tsh; double off[3]={P[0]+1e-4*N[0],P[1]+1e-4*N[1],P[2]+1e-4*N[2]};\n    int bl=hit_spheres(off,L,C,p,nb,dist,(sid>=0?sid:-1),&tsh); double sh=(bl>=0)?0.2:1.0;\n    double I=Li/(1.0+0.035*dist*dist); double spec=0;\n    if(sid>=0){ double Hh[3]={L[0]-d[0],L[1]-d[1],L[2]-d[2]}; double hn=sqrt(Hh[0]*Hh[0]+Hh[1]*Hh[1]+Hh[2]*Hh[2]);\n      double nh=(N[0]*Hh[0]+N[1]*Hh[1]+N[2]*Hh[2])/hn; if(nh>0) spec=0.35*I*pow(nh,50.0)*sh; }\n    size_t idx=((size_t)t*H+v)*W+u; ids[idx]=(uint8_t)obj;\n    for(int k=0;k<3;k++){ double c=alb[k]*(amb+I*diff*sh)+spec; c=1.0-exp(-1.5*c); c=pow(clamp01(c),1.0/2.2);\n      double nz=((hsh(u+k*977,v+t*131,seed+23)&255)/255.0-0.5)*3.0/255.0; c=clamp01(c+nz); rgb[idx*3+k]=(uint8_t)(c*255.0+0.5); } } } }\n'

W, H, T, G = 320, 240, 16, 9.81
KAPPAS = [0.6, 0.75, 0.9, 1.1, 1.33, 1.67]

def build_renderer():
    d = pathlib.Path(tempfile.mkdtemp()); (d / "render.c").write_text(C_SRC)
    subprocess.run(["gcc", "-O3", "-march=native", "-ffast-math", "-shared", "-fPIC", str(d / "render.c"),
                    "-o", str(d / "librender.so"), "-lm"], check=True)
    lib = ctypes.CDLL(str(d / "librender.so")); P = ctypes.POINTER
    lib.render_video.argtypes = [P(ctypes.c_double), P(ctypes.c_double), ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                 P(ctypes.c_uint8), P(ctypes.c_uint8)]
    def render(p, centers):
        p = np.ascontiguousarray(p, dtype=np.float64); centers = np.ascontiguousarray(centers, dtype=np.float64)
        rgb = np.zeros((centers.shape[0], H, W, 3), np.uint8); ids = np.zeros((centers.shape[0], H, W), np.uint8)
        lib.render_video(p.ctypes.data_as(P(ctypes.c_double)), centers.ctypes.data_as(P(ctypes.c_double)), centers.shape[0], H, W,
                         rgb.ctypes.data_as(P(ctypes.c_uint8)), ids.ctypes.data_as(P(ctypes.c_uint8)))
        return rgb, ids
    return render

def Rx(th):
    c, s = np.cos(th), np.sin(th)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])

def sample_scene2(rng, regime, kappa=None):
    for attempt in range(20000):
        f = rng.uniform(240, 380); cx = W/2 + rng.uniform(-4,4); cy = H/2 + rng.uniform(-4,4)
        pitch = rng.uniform(-0.35, 0.35) if regime == "wild" else 0.0
        hcam = rng.uniform(1.15, 1.5); halfw = rng.uniform(2.6, 3.4); D = rng.uniform(6.0, 8.0); Hroom = rng.uniform(2.7, 3.2)
        light = [rng.uniform(-1.2,1.2), hcam-Hroom+0.25, rng.uniform(1.8, 4.0)]
        Lint = rng.uniform(2.8, 4.2); amb = rng.uniform(0.16, 0.28); tile = rng.uniform(0.3, 0.5)
        floorA = rng.uniform(0.35,0.7,3)*np.array([1.0,0.8,0.6]); floorB = floorA*rng.uniform(0.55,0.8)
        back = rng.uniform(0.55,0.85,3); side = back*rng.uniform(0.85,1.0,3); ceil = np.full(3, rng.uniform(0.75,0.9))
        seed = int(rng.integers(1, 10**6))
        R = np.full(2, rng.uniform(0.07, 0.13))                       # identical balls (Principia protocol)
        cols = [np.array([0.85,0.12,0.08])*rng.uniform(0.8,1.0), np.array([0.1,0.3,0.85])*rng.uniform(0.8,1.0)]
        fps = rng.uniform(25, 50); tt = np.arange(T)/fps
        acc = np.array([[0,G,0],[0,G,0]], float); viol = None; thrown = False
        if regime == "ctrl":
            Zc = rng.uniform(2.2, 3.6); Z0 = Zc*(1+rng.uniform(-0.02,0.02,2))
            X0 = np.array([rng.uniform(-0.9,-0.35), rng.uniform(0.35,0.9)])*Zc/3
            Y0 = hcam - rng.uniform(1.15, 1.9, 2); v0 = np.zeros((2,3))
            if kappa is not None: viol = int(rng.integers(0,2)); acc[viol] *= kappa
        elif regime == "wild":
            Z0 = rng.uniform(1.8, 5.0, 2); X0 = rng.uniform(-1.0, 1.0, 2)*Z0/3
            Y0 = hcam - rng.uniform(0.9, 2.1, 2); v0 = np.zeros((2,3))
            if rng.random() < 0.5:
                thrown = True
                v0 = np.column_stack([rng.uniform(-0.8,0.8,2), rng.uniform(-1.2,0.4,2), rng.uniform(-1.2,1.2,2)])
            if kappa is not None: viol = int(rng.integers(0,2)); acc[viol] *= kappa
        else:  # camo: violating object sits kappa times farther (or closer), so pixel accelerations match
            Z1 = rng.uniform(1.8, 2.6) if kappa > 1 else rng.uniform(2.8, 4.5)
            Z0 = np.array([Z1, kappa*Z1]); X0 = rng.uniform(-1.0, 1.0, 2)*Z0/3
            Y0 = hcam - rng.uniform(0.9, 2.1, 2); v0 = np.zeros((2,3)); viol = 1; acc[1] *= kappa
        P0 = np.column_stack([X0, Y0, Z0])
        centers = P0[None] + v0[None]*tt[:,None,None] + 0.5*acc[None]*tt[:,None,None]**2
        Pc = centers @ Rx(pitch).T
        if np.any(Pc[...,2] < 0.8): continue
        if np.any(centers[...,1] + R[None] > hcam - 0.03): continue
        if np.any(centers[...,1] - R[None] < hcam - Hroom + 0.05): continue
        if np.any(np.abs(centers[...,0]) + R[None] > halfw - 0.05): continue
        if np.any(centers[...,2] + R[None] > D - 0.05): continue
        x = f*Pc[...,0]/Pc[...,2] + cx; y = f*Pc[...,1]/Pc[...,2] + cy; rpix = f*R[None]/Pc[...,2]
        if np.any(rpix < 5): continue
        if np.any(x-rpix<4) or np.any(x+rpix>W-4) or np.any(y-rpix<4) or np.any(y+rpix>H-4): continue
        if np.any(np.hypot(x[:,0]-x[:,1], y[:,0]-y[:,1]) < rpix[:,0]+rpix[:,1]+6): continue
        if np.any(np.abs(y[-1]-y[0]) < 8): continue
        p = np.concatenate([[f,cx,cy,pitch,hcam,halfw,D,Hroom], light, [Lint,amb,tile], floorA, floorB, back, side, ceil, [seed,2],
                            [R[0],*cols[0],R[1],*cols[1]]])
        meta = dict(f=f,cx=cx,cy=cy,pitch=pitch,fps=fps,R=R[0],kappa=(1.0 if kappa is None else kappa),
                    viol=(-1 if viol is None else viol),thrown=thrown)
        return p, centers, Pc, x, y, meta
    raise RuntimeError("no valid scene")

def measure(ids):
    m = np.zeros((T, 2, 6))
    for k in range(T):
        for i in range(2):
            M = cv2.moments((ids[k] == i + 1).astype(np.uint8), binaryImage=True)
            m[k, i] = (M["m10"]/M["m00"], M["m01"]/M["m00"], M["m00"], M["mu20"]/M["m00"], M["mu02"]/M["m00"], M["mu11"]/M["m00"])
    return m

kk = np.arange(T, dtype=float); A = np.vstack([np.ones(T), kk, kk**2]).T
Pinv = np.linalg.pinv(A); WACC = 2 * Pinv[2]; HAT = A @ Pinv

def acc(S):   # (V,T,bola,dim) -> (V,bola,dim): aceleración en unidades de cuadro
    return np.einsum("t,vtbd->vbd", WACC, S)

def Dstat(a):
    return np.linalg.norm(a[:, 0] - a[:, 1], axis=-1) / (np.linalg.norm(a[:, 0], axis=-1) + np.linalg.norm(a[:, 1], axis=-1))

def tests(MEAS, PC, XY):
    x, y = MEAS[..., 0], MEAS[..., 1]
    mu20, mu02, mu11 = MEAS[..., 3], MEAS[..., 4], MEAS[..., 5]
    lam = 0.5*(mu20 + mu02) - np.sqrt(0.25*(mu20 - mu02)**2 + mu11**2) - 1/12.0
    Zb = 1 / (2*np.sqrt(np.clip(lam, 1e-6, None)))              # profundidad relativa = 1 / semieje menor
    cx0, cy0, fh = W/2, H/2, float(W)                            # centro y focal supuestos (la focal se cancela)
    lift = lambda Z: np.stack([Z*(x - cx0)/fh, Z*(y - cy0)/fh, Z], -1)
    smooth = lambda Z: np.einsum("st,vtb->vsb", HAT, Z)        # regularización cinemática de la profundidad
    apix = acc(np.stack([x, y], -1)); aL = acc(lift(smooth(Zb)))
    Ln = lift(Zb); e = Ln - np.einsum("st,vtbd->vsbd", HAT, Ln)
    se = np.sqrt((e**2).sum(1)/(T - 3)) * np.linalg.norm(WACC)
    Q = np.sqrt((((aL[:, 0] - aL[:, 1])**2) / (se[:, 0]**2 + se[:, 1]**2 + 1e-30)).sum(-1))
    F = (y[:, -1] - y[:, 0]) / (T - 1)**2
    Do = Dstat(acc(PC))
    return pd.DataFrame({
        "Principia (extremos, píxeles)": np.abs(F[:, 0] - F[:, 1]) / (np.abs(F[:, 0]) + np.abs(F[:, 1])),
        "Píxeles (ajuste cuadrático)": Dstat(apix),
        "Corrección de primer orden": Dstat(apix * Zb.mean(1)[:, :, None]),
        "3D sin studentizar": Dstat(aL),
        "3D studentizada (propuesta)": Q,
        "Oráculo 3D": np.where(Do < 1e-9, 0.0, Do),
    })

def thr(Dcal, alpha=0.05):
    n = len(Dcal); q = int(np.ceil((n + 1)*(1 - alpha))); return np.sort(Dcal)[min(q, n) - 1]

def auroc(neg, pos):
    return mannwhitneyu(pos, neg, alternative="two-sided").statistic / (len(pos)*len(neg))

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--escala", type=float, default=1.0); ap.add_argument("--semilla", type=int, default=4026)
    args = ap.parse_args(); s = args.escala; n = lambda k: max(10, int(round(k*s)))
    sets = [("ctrl_cal", "ctrl", [None]*n(800)),
            ("ctrl_test", "ctrl", [None]*n(300) + [k for k in KAPPAS for _ in range(n(50))]),
            ("wild_cal", "wild", [None]*n(800)),
            ("wild_test", "wild", [None]*n(300) + [k for k in KAPPAS for _ in range(n(50))]),
            ("camo", "camo", [k for k in (0.6, 0.75, 1.33, 1.67) for _ in range(n(50))])]
    render = build_renderer(); rows, MEAS, PC, XY = [], [], [], []; t0 = time.time()
    for si, (name, regime, klist) in enumerate(sets):
        rng = np.random.default_rng(args.semilla + si)
        for kap in klist:
            p, centers, Pc, xx, yy, meta = sample_scene2(rng, regime, kap)
            _, ids = render(p, centers)
            rows.append(dict(set=name, regime=regime, **meta)); MEAS.append(measure(ids)); PC.append(Pc); XY.append(np.stack([xx, yy], -1))
        print(f"{name}: {len(klist)} videos ({time.time() - t0:.0f} s)", flush=True)
    DF = pd.concat([pd.DataFrame(rows), tests(np.array(MEAS), np.array(PC), np.array(XY))], axis=1); DF["valid"] = DF.kappa.eq(1.0)
    out = pathlib.Path(__file__).resolve().parent; DF.to_csv(out / "resultados_reproduccion.csv", index=False)
    methods = ["Principia (extremos, píxeles)", "Píxeles (ajuste cuadrático)", "Corrección de primer orden", "3D sin studentizar",
               "3D studentizada (propuesta)", "Oráculo 3D"]
    summ = []
    for m in methods:
        qc = thr(DF.loc[DF.set.eq("ctrl_cal"), m].values); qw = thr(DF.loc[DF.set.eq("wild_cal"), m].values)
        wt = DF[DF.set.eq("wild_test")]; cm = DF[DF.set.eq("camo")]
        summ.append(dict(metodo=m, fpr_transferencia=(wt.loc[wt.valid, m] > qc).mean(), fpr_mismo_dominio=(wt.loc[wt.valid, m] > qw).mean(),
                         auroc_libre=auroc(wt.loc[wt.valid, m].values, wt.loc[~wt.valid, m].values), deteccion_camuflaje=(cm[m] > qw).mean()))
    S = pd.DataFrame(summ); S.to_csv(out / "resumen_reproduccion.csv", index=False); print(S.round(3).to_string(index=False))

if __name__ == "__main__":
    main()
