# -*- coding: utf-8 -*-
"""
GA + Regresión Lineal (R² ajustado) — Pitch UI v3
- AG: selección por torneo, cruce, mutación, elitismo.
- Modelo: *LinearRegression* tanto en fitness como en el modelo final (alineado al objetivo del proyecto).
- Muestra:
  · Narrativa de ejecución (consola).
  · Curva de R² ajustado (train, mejor por gen).
  · Dispersión y vs ŷ (test) con métricas anotadas.
  · Panel con variables seleccionadas y coeficientes del modelo final.
"""
import os, random
import numpy as np, pandas as pd
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split

import matplotlib
matplotlib.use("Agg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

EXPECTED = ["age","sex","cp","trestbps","chol","fbs","restecg","thalach","exang","oldpeak","slope","ca","thal"]

# -------------------- Estética --------------------
def apply_theme(root):
    style = ttk.Style()
    try: style.theme_use("clam")
    except Exception: pass
    BG="#0B1220"; CARD="#111a2c"; TXT="#E6EDF3"; MUTED="#9FB1C1"; ACC="#7FB3FF"
    root.configure(bg=BG); root.title("GA + Regresión (R² ajustado) — Pitch UI v3"); root.geometry("1180x700")
    for cls in ("TFrame","TLabelframe","TNotebook","TNotebook.Tab","TLabel"):
        style.configure(cls, background=BG, foreground=TXT)
    style.configure("Card.TFrame", background=CARD)
    style.configure("Accent.TButton", background=ACC, foreground="#0a0a0a")
    style.map("Accent.TButton", background=[("active","#9bc7ff")])
    style.configure("Title.TLabel", background=BG, foreground=TXT, font=("Segoe UI", 16, "bold"))
    style.configure("Muted.TLabel", background=BG, foreground=MUTED)
    style.configure("H2.TLabel", background=BG, foreground=TXT, font=("Segoe UI", 12, "bold"))
    style.configure("TEntry", fieldbackground=CARD, background=CARD, foreground=TXT)
    return {"BG":BG,"CARD":CARD,"TXT":TXT,"MUTED":MUTED,"ACC":ACC}

# -------------------- Utilidades --------------------
def standardize(X):
    mu=X.mean(axis=0); sd=X.std(axis=0); sd[sd==0]=1.0; return (X-mu)/sd

def make_risk(df, seed=123):
    present=[c for c in EXPECTED if c in df.columns]
    X=df[present].astype(float).to_numpy()
    X=standardize(X)
    rng=np.random.default_rng(seed)
    # Pesos médicos plausibles
    w=np.array([0.35,0.05,0.08,0.22,0.25,0.05,0.03,-0.30,0.18,0.20,0.10,0.12,0.10])
    if len(w)!=len(present):
        w=rng.normal(0,0.4,size=len(present))
    lin=X@w + rng.normal(0,0.30,size=len(df))  # ruido moderado-bajo
    lo,hi=lin.min(),lin.max()
    return 100*(lin-lo)/(hi-lo+1e-9)

def adjusted_r2(y, yhat, p):
    n=len(y)
    if n - p - 1 <= 0: return float("nan")
    r2=r2_score(y,yhat)
    return float(1 - (1-r2)*(n-1)/(n-p-1))

def rank_corr_cols(X,y):
    out=[]; sy=y.std()
    for j in range(X.shape[1]):
        x=X[:,j]; sx=x.std()
        if sx==0 or sy==0: c=0.0
        else:
            c=float(np.corrcoef(x,y)[0,1]); 
            if np.isnan(c): c=0.0
        out.append(abs(c))
    return np.argsort(out)[::-1]

def fitness(ind, X, y, umbral=0.60):
    m=np.array(ind, dtype=bool)
    if m.sum()==0:
        order=rank_corr_cols(X,y); 
        if len(order)==0: return 0.0
        m[order[0]]=True
    Xs=X[:,m]
    if Xs.shape[1]==0: return 0.0
    model=LinearRegression().fit(Xs,y)
    yhat=model.predict(Xs)
    r2=r2_score(y,yhat); adj=adjusted_r2(y,yhat,Xs.shape[1])
    if r2>=umbral and not np.isnan(adj): return max(0.0, adj)
    # Agregar por correlación si falta umbral
    best=0.0 if np.isnan(adj) else adj
    for j in rank_corr_cols(X,y):
        if m[j]: continue
        m[j]=True; Xs=X[:,m]
        model=LinearRegression().fit(Xs,y)
        yhat=model.predict(Xs)
        r2b=r2_score(y,yhat); adjb=adjusted_r2(y,yhat,Xs.shape[1])
        if r2b>=umbral and not np.isnan(adjb): return max(0.0,adjb)
        if not np.isnan(adjb) and adjb>best: best=adjb
    return max(0.0,best)

def torneo(pobl, apt, k=2):
    padres=[]
    for _ in range(len(pobl)):
        idx=np.random.choice(len(pobl), size=k, replace=False)
        ganador=idx[np.argmax([apt[i] for i in idx])]
        padres.append(pobl[ganador].copy())
    return padres

def cruzar(padres, pc):
    hijos=[]
    for i in range(0,len(padres),2):
        p1=padres[i]; p2=padres[i+1] if i+1<len(padres) else padres[i]
        h1,h2=p1.copy(),p2.copy()
        if np.random.rand()<pc and len(p1)>2:
            a=np.random.randint(1,len(p1)-2); b=np.random.randint(a,len(p1)-1)
            h1[a:b],h2[a:b]=h2[a:b],h1[a:b]
        hijos.extend([h1,h2])
    return hijos

def mutar(hijos, pm):
    for h in hijos:
        flips=0
        for j in range(len(h)):
            if np.random.rand()<pm:
                h[j]=1-h[j]; flips+=1
        if flips==0 and len(h)>0:
            j=np.random.randint(0,len(h)); h[j]=1-h[j]
    return hijos

# -------------------- App --------------------
class App:
    def __init__(self, root):
        self.colors=apply_theme(root)
        self.X=self.y=self.Xte=self.yte=None
        self.cols=None; self.hist=[]
        # Layout
        wrap=ttk.Frame(root,padding=18); wrap.pack(fill="both",expand=True)
        left=ttk.Frame(wrap,style="Card.TFrame",padding=16); left.grid(row=0,column=0,sticky="nsw")
        wrap.grid_columnconfigure(1,weight=1); wrap.grid_rowconfigure(0,weight=1)
        # Header
        ttk.Label(left,text="GA + Regresión (R² ajustado)",style="Title.TLabel").pack(anchor="w",pady=(0,8))
        
        # Dataset
        self.path=tk.StringVar(value="")
        ttk.Label(left,text="Dataset CSV").pack(anchor="w")
        r1=ttk.Frame(left,style="Card.TFrame"); r1.pack(fill="x",pady=4)
        ttk.Entry(r1,textvariable=self.path,width=28).pack(side="left",fill="x",expand=True)
        ttk.Button(r1,text="Buscar…",command=self.on_browse).pack(side="left",padx=6)
        # Params
        self.vars={
            "Generaciones": tk.IntVar(value=30),
            "Población": tk.IntVar(value=40),
            "p(Cruce)": tk.DoubleVar(value=0.75),
            "p(Mutación)": tk.DoubleVar(value=0.02),
            "Umbral R²": tk.DoubleVar(value=0.60),
            "Test size (0-0.5)": tk.DoubleVar(value=0.25),
            "Seed": tk.IntVar(value=11),
        }
        ttk.Separator(left).pack(fill="x",pady=10)
        ttk.Label(left,text="Parámetros",style="H2.TLabel").pack(anchor="w")
        for k,v in self.vars.items():
            rr=ttk.Frame(left,style="Card.TFrame"); rr.pack(fill="x",pady=3)
            ttk.Label(rr,text=k).pack(side="left"); ttk.Entry(rr,textvariable=v,width=8).pack(side="right")
        ttk.Separator(left).pack(fill="x",pady=10)
        ttk.Button(left,text="Cargar Dataset",style="Accent.TButton",command=self.on_load).pack(fill="x",pady=4)
        ttk.Button(left,text="Ejecutar GA",style="Accent.TButton",command=self.on_run).pack(fill="x",pady=4)
        self.status=ttk.Label(left,text="Listo.",style="Muted.TLabel"); self.status.pack(anchor="w",pady=(8,0))
        # Right notebook
        nb=ttk.Notebook(wrap); nb.grid(row=0,column=1,sticky="nsew",padx=(12,0))
        # Log
        tab1=ttk.Frame(nb,padding=8); nb.add(tab1,text="Ejecución")
        self.console=tk.Text(tab1,height=14,bg=self.colors["CARD"],fg=self.colors["TXT"],insertbackground=self.colors["TXT"],relief="flat")
        self.console.pack(fill="both",expand=True)
        # Curve
        tab2=ttk.Frame(nb,padding=8); nb.add(tab2,text="Curva R² ajustado (train)")
        self.fig1=Figure(figsize=(5,3),dpi=100); self.ax1=self.fig1.add_subplot(111)
        self.ax1.set_title("Evolución de R² ajustado (mejor por generación)")
        self.ax1.set_xlabel("Generación"); self.ax1.set_ylabel("Adj R²")
        self.canvas1=FigureCanvasTkAgg(self.fig1,master=tab2); self.canvas1.get_tk_widget().pack(fill="both",expand=True)
        # Scatter
        tab3=ttk.Frame(nb,padding=8); nb.add(tab3,text="Dispersión y vs ŷ (test)")
        self.fig2=Figure(figsize=(5,3),dpi=100); self.ax2=self.fig2.add_subplot(111)
        self.ax2.set_title("Dispersión y vs ŷ (test)")
        self.ax2.set_xlabel("y real"); self.ax2.set_ylabel("ŷ")
        self.canvas2=FigureCanvasTkAgg(self.fig2,master=tab3); self.canvas2.get_tk_widget().pack(fill="both",expand=True)
        # Panel de variables y coeficientes
        tab4=ttk.Frame(nb,padding=8); nb.add(tab4,text="Variables & Coeficientes")
        self.txtvars=tk.Text(tab4,height=14,bg=self.colors["CARD"],fg=self.colors["TXT"],insertbackground=self.colors["TXT"],relief="flat")
        self.txtvars.pack(fill="both",expand=True)
        # Tip
        self.log("💡 Consejo: usa el dataset 'heart_synthetic_pro.csv' para una demo estable (R²_test alto).")
        self.log("1) Cargar Dataset  2) Ejecutar GA  3) Explora las pestañas.")

    def log(self,msg): self.console.insert("end",msg+"\n"); self.console.see("end"); self.console.update_idletasks()

    def on_browse(self):
        p=filedialog.askopenfilename(title="Selecciona CSV",filetypes=[("CSV","*.csv"),("Todos","*.*")])
        if p: self.path.set(p)

    def on_load(self):
        try:
            p=self.path.get().strip()
            if not p: raise ValueError("Selecciona un CSV (p. ej., heart_synthetic_pro.csv).")
            df=pd.read_csv(p)
            present=[c for c in EXPECTED if c in df.columns]
            if not present: raise ValueError("El CSV no tiene columnas del dataset de corazón.")
            if "risk_score" not in df.columns:
                self.log("➕ Generando 'risk_score'…"); df["risk_score"]=make_risk(df)
            X=df[present].astype(float).to_numpy(); y=df["risk_score"].astype(float).to_numpy()
            X=standardize(X)
            test=float(self.vars["Test size (0-0.5)"].get()); seed=int(self.vars["Seed"].get())
            Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=test,random_state=seed)
            self.X,self.y,self.Xte,self.yte=Xtr,ytr,Xte,yte; self.cols=present
            self.log(f"✅ Dataset listo: n={len(df)} | d={len(present)} | test={test}")
            self.status.config(text="Dataset cargado.")
        except Exception as e:
            messagebox.showerror("Error al cargar", str(e))

    def on_run(self):
        if self.X is None:
            messagebox.showwarning("Atención","Primero carga el dataset."); return
        G=max(5,int(self.vars['Generaciones'].get())); N=max(6,int(self.vars['Población'].get()))
        pc=min(0.9,max(0.5,float(self.vars['p(Cruce)'].get()))); pm=min(0.2,max(0.001,float(self.vars['p(Mutación)'].get())))
        um=float(self.vars['Umbral R²'].get()); seed=int(self.vars['Seed'].get())
        np.random.seed(seed); random.seed(seed)
        d=self.X.shape[1]
        pobl=[[random.randint(0,1) for _ in range(d)] for _ in range(N)]
        self.hist=[]; best_ind=None; best_fit=-1.0
        self.log(f"🚀 GA: G={G} N={N} pc={pc} pm={pm} umbral={um}")
        for g in range(G):
            apt=[fitness(ind,self.X,self.y,umbral=um) for ind in pobl]
            gbest=max(apt); gmean=float(np.mean(apt)); b=pobl[int(np.argmax(apt))]
            if gbest>best_fit: best_fit=gbest; best_ind=b.copy()
            self.hist.append(gbest)
            self.log(f"Gen {g+1}/{G} → Mejor AdjR² {gbest:.4f} | Prom {gmean:.4f} | Vars={sum(b)}/{d}")
            padres=torneo(pobl,apt,2); hijos=cruzar(padres,pc); hijos=mutar(hijos,pm)
            if hijos: hijos[0]=best_ind.copy()
            pobl=hijos[:N]
            # update curve
            self.ax1.clear(); self.ax1.set_title("Evolución de R² ajustado (mejor por generación)")
            self.ax1.set_xlabel("Generación"); self.ax1.set_ylabel("Adj R²")
            self.ax1.plot(self.hist, marker="o"); self.ax1.grid(True,linestyle="--",alpha=0.35); self.canvas1.draw()
        # Final model on TEST with LinearRegression
        m=np.array(best_ind,dtype=bool)
        if m.sum()==0: m[0]=True
        Xtr=self.X[:,m]; Xte=self.Xte[:,m]
        model=LinearRegression().fit(Xtr,self.y)
        yhat=model.predict(Xte)
        r2=r2_score(self.yte,yhat); adj=adjusted_r2(self.yte,yhat,Xte.shape[1])
        self.log("\n=== Resultados Finales ===")
        self.log(f"Mejor individuo (vars={int(m.sum())}): {best_ind}")
        self.log(f"R² test: {r2:.4f} | Adj R² test: {adj:.4f}")
        # Scatter with metrics
        self.ax2.clear(); self.ax2.set_title(f"Dispersión y vs ŷ (test) — R²={r2:.3f}  AdjR²={adj:.3f}")
        self.ax2.set_xlabel("y real"); self.ax2.set_ylabel("ŷ")
        self.ax2.scatter(self.yte,yhat,s=18,alpha=0.75)
        lo=min(float(np.min(self.yte)), float(np.min(yhat))); hi=max(float(np.max(self.yte)), float(np.max(yhat)))
        self.ax2.plot([lo,hi],[lo,hi],linewidth=2); self.ax2.grid(True,linestyle="--",alpha=0.35); self.canvas2.draw()
        # Variables & coefficients
        self.txtvars.delete("1.0","end")
        coef = model.coef_
        names = [self.cols[i] for i,flag in enumerate(m) if flag]
        lines = ["Variables seleccionadas y coeficientes (LinearRegression):",""]
        for nm, c in zip(names, coef):
            lines.append(f"  • {nm:<10}  coef = {c: .4f}")
        lines.append("")
        lines.append(f"Intercepto: {model.intercept_: .4f}")
        lines.append(f"R² test: {r2:.4f}  |  Adj R² test: {adj:.4f}")
        self.txtvars.insert("end","\n".join(lines))
        self.status.config(text=f"Adj R² test: {adj:.3f}")

def main():
    root=tk.Tk()
    try:
        from ctypes import windll
        windll.shcore.SetProcessDpiAwareness(1)
    except Exception: pass
    App(root)
    root.minsize(1000,580)
    root.mainloop()

if __name__=="__main__":
    main()
