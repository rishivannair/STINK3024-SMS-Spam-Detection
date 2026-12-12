import re, json, pickle, warnings, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from collections import Counter
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import FunctionTransformer, MinMaxScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import *
warnings.filterwarnings("ignore")
SEED=42; OUT="figs2"
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.spines.top":False,"axes.spines.right":False,
                     "axes.grid":True,"grid.color":"#e6e6e6","figure.dpi":150})
HAM,SPAM="#2a5d8f","#d9534f"
df=pd.read_pickle("df.pkl"); tr_idx,te_idx,y_train,y_test=pickle.load(open("split.pkl","rb"))
STRUCT=["char_count","digit_count","uppercase_count"]
Xtr,Xte=df.loc[tr_idx,["clean"]+STRUCT],df.loc[te_idx,["clean"]+STRUCT]
def feats(ng,mf):
    return ColumnTransformer([("tfidf",TfidfVectorizer(ngram_range=ng,max_features=mf,sublinear_tf=True,min_df=2),"clean"),
        ("struct",Pipeline([("log",FunctionTransformer(np.log1p,feature_names_out="one-to-one")),("scale",MinMaxScaler())]),STRUCT)])
cfg={"Naive Bayes":((1,1),MultinomialNB(alpha=0.3)),
     "Logistic Regression":((1,1),LogisticRegression(solver="liblinear",C=100,max_iter=2000,random_state=SEED)),
     "Linear SVM":((1,2),LinearSVC(C=1,random_state=SEED,max_iter=5000))}
models={n:Pipeline([("features",feats(ng,3000)),("clf",c)]).fit(Xtr,y_train) for n,(ng,c) in cfg.items()}
def score(m,X): return m.predict_proba(X)[:,1] if hasattr(m,"predict_proba") else m.decision_function(X)
res={}
for n,m in models.items():
    p=m.predict(Xte); s=score(m,Xte); tn,fp,fn,tp=confusion_matrix(y_test,p).ravel()
    res[n]=dict(acc=accuracy_score(y_test,p),prec=precision_score(y_test,p),rec=recall_score(y_test,p),f1=f1_score(y_test,p),
                auc=roc_auc_score(y_test,s),ap=average_precision_score(y_test,s),fp=fp,fn=fn,pred=p,score=s)
    print(n,{k:round(float(v),4) for k,v in res[n].items() if k not in("pred","score")})

# ---------- EDA figures (on 5,171 unique messages) ----------
raw=pd.read_csv("sms.tsv",sep="\t",header=None,names=["label","sms"],quoting=3)
fig,ax=plt.subplots(1,2,figsize=(8,3.2))
for a,(title,cnt) in zip(ax,[("Raw collection (n = 5,574)",[4827,747]),("After removing duplicates (n = 5,171)",[4518,653])]):
    b=a.bar(["Ham","Spam"],cnt,color=[HAM,SPAM],width=0.55)
    for r,v in zip(b,cnt): a.text(r.get_x()+r.get_width()/2,v+60,f"{v:,}\n({v/sum(cnt):.1%})",ha="center",fontsize=9)
    a.set_title(title,fontsize=10,loc="left"); a.set_ylim(0,5600); a.set_ylabel("Messages"); a.grid(axis="x",visible=False)
fig.tight_layout(); fig.savefig(f"{OUT}/eda_class_balance.png"); plt.close(fig)

fig,ax=plt.subplots(figsize=(7,3.4))
bins=np.arange(0,240,8)
for lab,c,nm in [(0,HAM,"Ham"),(1,SPAM,"Spam")]:
    ax.hist(df.loc[df.label==lab,"char_count"].clip(upper=235),bins=bins,alpha=0.65,color=c,density=True,label=nm)
ax.axvline(160,color="#555",ls=":",lw=1); ax.text(162,ax.get_ylim()[1]*0.9,"160-character\nSMS limit",fontsize=8,color="#444")
ax.set_xlabel("Characters per message (values above 235 grouped in the last bin)"); ax.set_ylabel("Density"); ax.legend(frameon=False)
fig.tight_layout(); fig.savefig(f"{OUT}/eda_length.png"); plt.close(fig)

fig,ax=plt.subplots(1,3,figsize=(9,3.2))
for a,col,t in zip(ax,["digit_count","uppercase_count","char_count"],["Digits per message","Uppercase letters per message","Characters per message"]):
    bp=a.boxplot([df.loc[df.label==0,col],df.loc[df.label==1,col]],tick_labels=["Ham","Spam"],patch_artist=True,widths=0.5,
                 flierprops=dict(marker="o",markersize=2,alpha=0.4),medianprops=dict(color="black"))
    for patch,c in zip(bp["boxes"],[HAM,SPAM]): patch.set_facecolor(c); patch.set_alpha(0.7)
    a.set_title(t,fontsize=10); a.grid(axis="x",visible=False)
    if col=="uppercase_count": a.set_ylim(0,60)
fig.tight_layout(); fig.savefig(f"{OUT}/eda_boxplots.png"); plt.close(fig)

cols=["label","char_count","word_count","digit_count","uppercase_count"]
C=df[cols].corr()
fig,ax=plt.subplots(figsize=(5.2,4.2)); im=ax.imshow(C.values,cmap="Blues",vmin=0,vmax=1)
ax.set_xticks(range(5)); ax.set_yticks(range(5)); ax.set_xticklabels(cols,rotation=35,ha="right"); ax.set_yticklabels(cols); ax.grid(False)
for (i,j),v in np.ndenumerate(C.values): ax.text(j,i,f"{v:.2f}",ha="center",va="center",color="white" if v>0.6 else "black",fontsize=9)
fig.colorbar(im,fraction=0.046); fig.tight_layout(); fig.savefig(f"{OUT}/eda_corr.png"); plt.close(fig)
C.round(2).to_csv(f"{OUT}/corr.csv")

# top words per class (cleaned text, document frequency within class)
def top_words(lab,k=15):
    cnt=Counter(); n=0
    for t in df.loc[df.label==lab,"clean"]:
        n+=1; cnt.update(set(t.split()))
    return [(w,c,c/n) for w,c in cnt.most_common(k)]
tw={0:top_words(0),1:top_words(1)}
fig,ax=plt.subplots(1,2,figsize=(9,4))
for a,lab,c,nm in zip(ax,[0,1],[HAM,SPAM],["Ham","Spam"]):
    w=tw[lab][::-1]; a.barh([x[0] for x in w],[x[2]*100 for x in w],color=c,alpha=0.85)
    a.set_title(f"{nm}: most common words",fontsize=10,loc="left"); a.set_xlabel("% of messages containing the word"); a.grid(axis="y",visible=False)
fig.tight_layout(); fig.savefig(f"{OUT}/eda_topwords.png"); plt.close(fig)
json.dump({str(k):[(w,int(c),round(p,4)) for w,c,p in v] for k,v in tw.items()},open(f"{OUT}/topwords.json","w"))

stats=df.assign(word_count=df.sms.str.split().str.len()).groupby("label")[["char_count","word_count","digit_count","uppercase_count"]].agg(["mean","std","median"]).round(2)
stats.to_csv(f"{OUT}/stats.csv")

# ---------- feature importance (linear SVM and LR) ----------
svm=models["Linear SVM"]; names=svm.named_steps["features"].get_feature_names_out()
names=[n.replace("tfidf__","").replace("struct__","[struct] ") for n in names]
coef=svm.named_steps["clf"].coef_.ravel()
order=np.argsort(coef); topneg=order[:15]; toppos=order[::-1][:15]
fig,ax=plt.subplots(1,2,figsize=(9,4.2))
ax[0].barh([names[i] for i in toppos][::-1],coef[toppos][::-1],color=SPAM,alpha=0.85); ax[0].set_title("Largest positive weights (towards spam)",fontsize=10,loc="left")
ax[1].barh([names[i] for i in topneg],coef[topneg],color=HAM,alpha=0.85); ax[1].set_title("Largest negative weights (towards ham)",fontsize=10,loc="left")
for a in ax: a.grid(axis="y",visible=False); a.set_xlabel("Linear SVM coefficient")
fig.tight_layout(); fig.savefig(f"{OUT}/fi_svm_coef.png"); plt.close(fig)
pd.DataFrame({"feature":[names[i] for i in toppos],"coef":coef[toppos].round(3)}).to_csv(f"{OUT}/svm_top_pos.csv",index=False)
pd.DataFrame({"feature":[names[i] for i in topneg],"coef":coef[topneg].round(3)}).to_csv(f"{OUT}/svm_top_neg.csv",index=False)
si={n:round(float(c),3) for n,c in zip(names,coef) if n.startswith("[struct]")}; print("struct coefs",si)
lr=models["Logistic Regression"]; lrn=[n.replace("tfidf__","").replace("struct__","[struct] ") for n in lr.named_steps["features"].get_feature_names_out()]
lrc=lr.named_steps["clf"].coef_.ravel(); lo=np.argsort(lrc)
print("LR top pos",[(lrn[i],round(lrc[i],2)) for i in lo[::-1][:12]]); print("LR top neg",[(lrn[i],round(lrc[i],2)) for i in lo[:8]])
print("LR struct",{n:round(float(c),2) for n,c in zip(lrn,lrc) if n.startswith("[struct]")})
nb=models["Naive Bayes"]; nbn=[n.replace("tfidf__","").replace("struct__","[struct] ") for n in nb.named_steps["features"].get_feature_names_out()]
lp=nb.named_steps["clf"].feature_log_prob_; ratio=lp[1]-lp[0]; ro=np.argsort(ratio)
print("NB top spam",[(nbn[i],round(ratio[i],2)) for i in ro[::-1][:12]])
print("SVM top pos",[(names[i],round(coef[i],2)) for i in toppos]); print("SVM top neg",[(names[i],round(coef[i],2)) for i in topneg])

# ---------- SHAP (linear explainer) ----------
import shap
Ftr=svm.named_steps["features"].transform(Xtr); Fte=svm.named_steps["features"].transform(Xte)
Ftr=Ftr.toarray() if hasattr(Ftr,"toarray") else Ftr; Fte=Fte.toarray() if hasattr(Fte,"toarray") else Fte
expl=shap.LinearExplainer(svm.named_steps["clf"],shap.maskers.Independent(Ftr,max_samples=1000))
sv=expl.shap_values(Fte); print("shap",sv.shape)
mean_abs=np.abs(sv).mean(0); mo=np.argsort(mean_abs)[::-1][:15]
fig,ax=plt.subplots(figsize=(6.2,4.2))
ax.barh([names[i] for i in mo][::-1],mean_abs[mo][::-1],color="#00b894"); ax.set_xlabel("Mean |SHAP value| on the test set"); ax.grid(axis="y",visible=False)
fig.tight_layout(); fig.savefig(f"{OUT}/shap_global.png"); plt.close(fig)
pd.DataFrame({"feature":[names[i] for i in mo],"mean_abs_shap":mean_abs[mo].round(4)}).to_csv(f"{OUT}/shap_global.csv",index=False)
p_svm=res["Linear SVM"]["pred"]; test_df=df.loc[te_idx].reset_index(drop=True)
def local(idx,fname,title):
    v=sv[idx]; o=np.argsort(np.abs(v))[::-1][:10][::-1]
    fig,ax=plt.subplots(figsize=(6,3.6)); ax.barh([names[i] for i in o],v[o],color=[SPAM if x>0 else HAM for x in v[o]])
    ax.axvline(0,color="#444",lw=0.8); ax.set_xlabel("SHAP value (positive pushes towards spam)"); ax.set_title(title,fontsize=9,loc="left"); ax.grid(axis="y",visible=False)
    fig.tight_layout(); fig.savefig(f"{OUT}/{fname}.png"); plt.close(fig)
tp=np.where((y_test==1)&(p_svm==1))[0]; fn=np.where((y_test==1)&(p_svm==0))[0]; fpi=np.where((y_test==0)&(p_svm==1))[0]
sc=res["Linear SVM"]["score"]
tpi=tp[np.argsort(sc[tp])[len(tp)//2]]  # median-confidence true positive
print("TP msg:",test_df.sms[tpi][:200].strip()); local(tpi,"shap_tp","Correctly detected spam (median-confidence example)")
fni=fn[np.argsort(sc[fn])[::-1][0]]  # closest to threshold
print("FN msg:",test_df.sms[fni][:200].strip()); local(fni,"shap_fn","Missed spam (closest to the decision boundary)")
json.dump({"tp":test_df.sms[tpi].strip(),"fn":test_df.sms[fni].strip(),"tp_score":float(sc[tpi]),"fn_score":float(sc[fni])},open(f"{OUT}/shap_examples.json","w"))

# ---------- error analysis ----------
print("\nSVM FALSE POSITIVES:"); [print(" ",test_df.sms[i].strip()[:160],round(float(sc[i]),3)) for i in fpi]
print("\nSVM FALSE NEGATIVES:"); [print(" ",test_df.sms[i].strip()[:170],round(float(sc[i]),3),"len",len(test_df.sms[i].strip())) for i in fn]
fnsets={n:set(np.where((y_test==1)&(res[n]["pred"]==0))[0]) for n in models}
print({n:len(s) for n,s in fnsets.items()}, "shared by all three",len(set.intersection(*fnsets.values())), "union",len(set.union(*fnsets.values())))
fpsets={n:set(np.where((y_test==0)&(res[n]["pred"]==1))[0]) for n in models}
print("FP",{n:sorted(s) for n,s in fpsets.items()})
fnd=test_df.loc[sorted(fnsets["Linear SVM"])]; print("FN median chars",fnd.char_count.median(),"digits median",fnd.digit_count.median(),
      "spam test median chars",test_df[test_df.label==1].char_count.median(), "digits",test_df[test_df.label==1].digit_count.median())
print("FN with 0 digits:",(fnd.digit_count==0).sum(),"of",len(fnd))
test_df.loc[sorted(set.union(*fnsets.values())|set.union(*fpsets.values())),["sms","label"]].to_csv(f"{OUT}/errors.csv")

# ---------- threshold analysis (Linear SVM) ----------
ths=np.round(np.arange(-0.8,0.61,0.1),2); rows=[]
for t in ths:
    p=(sc>=t).astype(int); tn,fp,fn_,tp_=confusion_matrix(y_test,p).ravel()
    rows.append((t,precision_score(y_test,p,zero_division=0),recall_score(y_test,p),f1_score(y_test,p),fp,fn_))
T=pd.DataFrame(rows,columns=["threshold","precision","recall","f1","FP","FN"]); print(T.round(4).to_string()); T.to_csv(f"{OUT}/threshold.csv",index=False)
fig,ax=plt.subplots(1,2,figsize=(9,3.4))
ax[0].plot(T.threshold,T.precision,marker="o",ms=3,color="#00b894",label="Precision"); ax[0].plot(T.threshold,T.recall,marker="s",ms=3,color="#d9534f",label="Recall"); ax[0].plot(T.threshold,T.f1,marker="^",ms=3,color="#555",label="F1")
ax[0].axvline(0,color="#888",ls=":"); ax[0].set_xlabel("Decision threshold on SVM score (0 = default)"); ax[0].legend(frameon=False,fontsize=8)
ax[1].plot(T.threshold,T.FP,marker="o",ms=3,color=HAM,label="False positives (ham blocked)"); ax[1].plot(T.threshold,T.FN,marker="s",ms=3,color=SPAM,label="False negatives (spam missed)")
ax[1].axvline(0,color="#888",ls=":"); ax[1].set_xlabel("Decision threshold on SVM score (0 = default)"); ax[1].legend(frameon=False,fontsize=8)
fig.tight_layout(); fig.savefig(f"{OUT}/threshold.png"); plt.close(fig)

# ---------- Wilson CIs from reported confusion counts ----------
from statsmodels.stats.proportion import proportion_confint
conf={"Naive Bayes":(2,20),"Logistic Regression":(3,15),"Linear SVM":(1,15),"1D CNN":(18,13),"BERT":(5,10)}
ci=[]
for n,(fp,fn) in conf.items():
    r=proportion_confint(196-fn,196,method="wilson"); f=proportion_confint(fp,1356,method="wilson")
    ci.append((n,196-fn,round(196-fn)/196,r[0],r[1],fp/1356,f[0],f[1])); 
CI=pd.DataFrame(ci,columns=["model","TP","recall","rec_lo","rec_hi","fpr","fpr_lo","fpr_hi"]); print(CI.round(4).to_string()); CI.to_csv(f"{OUT}/wilson.csv",index=False)
