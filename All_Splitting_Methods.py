import os
import tkinter as tk
from tkinter import filedialog, ttk

import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import KBinsDiscretizer
from sklearn.manifold import TSNE
from sklearn.linear_model import LinearRegression
from sklearn.metrics import pairwise_distances

import umap
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px

from reportlab.platypus import SimpleDocTemplate, Image, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet

from joblib import Parallel, delayed
import rdkit
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit.ML.Cluster import Butina
from rdkit.SimDivFilters.rdSimDivPickers import MaxMinPicker
########################################
# Chemistry utilities
########################################

def smiles_to_mol(s):
    return Chem.MolFromSmiles(s)

def scaffold(smi):
    mol=Chem.MolFromSmiles(smi)
    if mol is None:
        return None
    return MurckoScaffold.MurckoScaffoldSmiles(mol=mol)

########################################
# Parallel fingerprint generation
########################################

def compute_fp(mol):
    return AllChem.GetMorganFingerprintAsBitVect(mol,2,nBits=2048)

def parallel_fps(mols):
    return Parallel(n_jobs=-1)(
        delayed(compute_fp)(m) for m in mols
    )

########################################
# Activity bins
########################################

def make_bins(y):

    enc=KBinsDiscretizer(
        n_bins=10,
        encode="ordinal",
        strategy="quantile"
    )

    return enc.fit_transform(
        y.values.reshape(-1,1)
    ).astype(int).ravel()

########################################
# Activity cliff detection
########################################

def detect_activity_cliffs(df,fps,target):

    cliffs=0
    total=0

    for i in range(len(fps)):

        sims=DataStructs.BulkTanimotoSimilarity(
            fps[i],
            fps[i+1:]
        )

        for j,sim in enumerate(sims):

            total+=1

            diff=abs(
                df[target].iloc[i]-
                df[target].iloc[i+1+j]
            )

            if sim>0.85 and diff>1:
                cliffs+=1

    density=cliffs/max(total,1)

    return density

########################################
# Time split
########################################

def time_split(df,time_column):

    df=df.sort_values(time_column)

    n=len(df)

    train=df.index[:int(n*0.8)]
    val=df.index[int(n*0.8):int(n*0.9)]
    test=df.index[int(n*0.9):]

    return train,val,test

########################################
# Random split
########################################

def random_split(df):

    train,temp=train_test_split(
        df.index,
        test_size=0.2,
        random_state=1
    )

    val,test=train_test_split(
        temp,
        test_size=0.5,
        random_state=1
    )

    return train,val,test

########################################
# Scaffold split
########################################

def scaffold_split(df,smiles):

    df["scaffold"]=df[smiles].apply(scaffold)

    groups=df.groupby("scaffold").indices.values()

    groups=list(groups)

    np.random.shuffle(groups)

    train=[]
    val=[]
    test=[]

    n=len(df)

    for g in groups:

        if len(train)/n<0.8:
            train.extend(g)

        elif len(val)/n<0.1:
            val.extend(g)

        else:
            test.extend(g)

    return train,val,test

########################################
# Butina clustering
########################################

def butina_split(df,fps):

    dists=[]

    for i in range(1,len(fps)):

        sims=DataStructs.BulkTanimotoSimilarity(
            fps[i],
            fps[:i]
        )

        dists.extend([1-x for x in sims])

    clusters=Butina.ClusterData(
        dists,
        len(fps),
        0.5,
        isDistData=True
    )

    clusters=[list(c) for c in clusters]

    np.random.shuffle(clusters)

    train=[]
    val=[]
    test=[]

    n=len(df)

    for c in clusters:

        if len(train)/n<0.8:
            train.extend(c)

        elif len(val)/n<0.1:
            val.extend(c)

        else:
            test.extend(c)

    return train,val,test

########################################
# Fingerprint matrix
########################################

def fp_array(fps):

    arr=[]

    for fp in fps:

        a=np.zeros((2048,))
        DataStructs.ConvertToNumpyArray(fp,a)

        arr.append(a)

    return np.array(arr)

########################################
# Chemical space
########################################

def chemical_space_umap(X,labels,out):

    emb=umap.UMAP(metric="jaccard").fit_transform(X)

    plt.figure()

    sns.scatterplot(
        x=emb[:,0],
        y=emb[:,1],
        hue=labels,
        s=10
    )

    plt.title("UMAP Chemical Space")

    plt.savefig(os.path.join(out,"chemical_space_umap.png"),dpi=300)

    plt.close()

    return emb

def chemical_space_tsne(X,labels,out):

    emb=TSNE(n_components=2).fit_transform(X)

    plt.figure()

    sns.scatterplot(
        x=emb[:,0],
        y=emb[:,1],
        hue=labels,
        s=10
    )

    plt.title("t-SNE Chemical Space")

    plt.savefig(os.path.join(out,"chemical_space_tsne.png"),dpi=300)

    plt.close()

########################################
# Interactive chemical space
########################################

def interactive_space(emb,df,out):

    d=pd.DataFrame({
        "UMAP1":emb[:,0],
        "UMAP2":emb[:,1],
        "split":df["split"]
    })

    fig=px.scatter(
        d,
        x="UMAP1",
        y="UMAP2",
        color="split"
    )

    fig.write_html(
        os.path.join(out,"chemical_space_interactive.html")
    )

########################################
# Scaffold similarity heatmap
########################################

def scaffold_similarity_heatmap(df,out):

    scafs=df["scaffold"].unique()

    mols=[Chem.MolFromSmiles(s) for s in scafs if s]

    fps=[AllChem.GetMorganFingerprintAsBitVect(m,2,2048) for m in mols]

    sim=np.zeros((len(fps),len(fps)))

    for i in range(len(fps)):

        sims=DataStructs.BulkTanimotoSimilarity(
            fps[i],
            fps
        )

        sim[i]=sims

    plt.figure(figsize=(6,5))

    sns.heatmap(sim,cmap="viridis")

    plt.title("Scaffold Similarity Heatmap")

    plt.savefig(os.path.join(out,"scaffold_similarity_heatmap.png"),dpi=300)

    plt.close()

########################################
# Dataset difficulty score
########################################

def dataset_difficulty(X,df,target,cliff_density):

    sim=1-pairwise_distances(X,metric="jaccard")

    nn=np.sort(sim,axis=1)[:,-2]

    nn_mean=np.mean(nn)

    scaffold_count=df["scaffold"].nunique()

    diversity=scaffold_count/len(df)

    difficulty=(1-nn_mean)+cliff_density+diversity

    difficulty=difficulty/3

    print("Dataset difficulty score:",difficulty)

    return difficulty

########################################
# Williams plot
########################################

def williams_plot(X,y,out):

    model=LinearRegression()

    model.fit(X,y)

    pred=model.predict(X)

    res=y-pred

    std=(res-np.mean(res))/np.std(res)

    H=X@np.linalg.inv(X.T@X)@X.T

    leverage=np.diag(H)

    h_star=(3*(X.shape[1]+1))/X.shape[0]

    plt.figure()

    plt.scatter(leverage,std)

    plt.axhline(3,color="red")
    plt.axhline(-3,color="red")
    plt.axvline(h_star,color="blue")

    plt.title("Williams Plot")

    plt.savefig(os.path.join(out,"williams_plot.png"),dpi=300)

    plt.close()

########################################
# PDF report
########################################

def build_report(out):

    styles=getSampleStyleSheet()

    elements=[Paragraph("QSAR Dataset Report",styles["Title"]),Spacer(1,20)]

    figs=[
    "chemical_space_umap.png",
    "chemical_space_tsne.png",
    "scaffold_similarity_heatmap.png",
    "williams_plot.png"
    ]

    for f in figs:

        p=os.path.join(out,f)

        if os.path.exists(p):

            elements.append(Image(p,width=400,height=300))
            elements.append(Spacer(1,20))

    doc=SimpleDocTemplate(os.path.join(out,"QSAR_dataset_report.pdf"))

    doc.build(elements)

########################################
# Main pipeline
########################################

def run():

    file=dataset.get()
    smiles=smiles_col.get()
    target=target_col.get()
    method=split_method.get()
    out=output.get()

    os.makedirs(out,exist_ok=True)

    df=pd.read_csv(file)

    df=df[[smiles,target]].dropna()

    df["mol"]=df[smiles].apply(smiles_to_mol)

    df=df[df["mol"].notnull()]

    fps=parallel_fps(df["mol"])

    X=fp_array(fps)

    cliff_density=detect_activity_cliffs(df,fps,target)

    if method=="Random":
        train,val,test=random_split(df)

    elif method=="Scaffold":
        train,val,test=scaffold_split(df,smiles)

    elif method=="Butina":
        train,val,test=butina_split(df,fps)

    elif method=="Time":

        time_col=time_col_var.get()

        train,val,test=time_split(df,time_col)

    df["split"]="train"
    df.loc[val,"split"]="val"
    df.loc[test,"split"]="test"

    df["scaffold"]=df[smiles].apply(scaffold)

    df.to_csv(os.path.join(out,"dataset_split.csv"),index=False)

    emb=chemical_space_umap(X,df["split"],out)

    chemical_space_tsne(X,df["split"],out)

    interactive_space(emb,df,out)

    scaffold_similarity_heatmap(df,out)

    dataset_difficulty(X,df,target,cliff_density)

    williams_plot(X,df[target].values,out)

    build_report(out)

########################################
# GUI
########################################

root=tk.Tk()
root.title("QSAR Dataset Toolkit v4")

dataset=tk.StringVar()
smiles_col=tk.StringVar(value="SMILES")
target_col=tk.StringVar(value="pIC50")
split_method=tk.StringVar(value="Scaffold")
output=tk.StringVar(value="output")
time_col_var=tk.StringVar(value="year")

def browse():

    f=filedialog.askopenfilename(filetypes=[("CSV","*.csv")])

    dataset.set(f)

tk.Label(root,text="Dataset").grid(row=0,column=0)
tk.Entry(root,textvariable=dataset,width=40).grid(row=0,column=1)
tk.Button(root,text="Browse",command=browse).grid(row=0,column=2)

tk.Label(root,text="SMILES column").grid(row=1,column=0)
tk.Entry(root,textvariable=smiles_col).grid(row=1,column=1)

tk.Label(root,text="Target column").grid(row=2,column=0)
tk.Entry(root,textvariable=target_col).grid(row=2,column=1)

tk.Label(root,text="Time column").grid(row=3,column=0)
tk.Entry(root,textvariable=time_col_var).grid(row=3,column=1)

tk.Label(root,text="Split method").grid(row=4,column=0)

ttk.Combobox(
root,
textvariable=split_method,
values=[
"Random",
"Scaffold",
"Butina",
"Time"
]).grid(row=4,column=1)

tk.Label(root,text="Output folder").grid(row=5,column=0)
tk.Entry(root,textvariable=output).grid(row=5,column=1)

tk.Button(root,text="Run Analysis",command=run).grid(row=6,column=1)

root.mainloop()
