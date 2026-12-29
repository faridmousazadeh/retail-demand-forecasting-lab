"""Reproducible historical retail SKU/day model. Source CC BY 4.0 UCI Online Retail.
Run with Python 3.11+, pandas, numpy, sklearn, openpyxl. No customer-level data is retained.
"""
from pathlib import Path
from tempfile import TemporaryDirectory
import argparse
import hashlib
import json
import math
import shutil
import subprocess
import zipfile

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
import sklearn

URL = "https://archive.ics.uci.edu/static/public/352/online%2Bretail.zip"
SOURCE = "Chen, D. (2015). Online Retail [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5BW33."
SOURCE_PAGE = "https://archive.ics.uci.edu/dataset/352/online+retail"
LICENSE_URL = "https://creativecommons.org/licenses/by/4.0/"
START = "2010-12-01"
TRAIN_END = "2011-07-31"
VAL_END = "2011-09-30"
TEST_END = "2011-12-08" # dataset ends 9 Dec, potentially partial day
TOP_K = 24
FEATURE_NAMES = ["sku_index","day_of_week","month","day_of_month","lag_1","lag_7","lag_14","lag_28",
                 "rolling_mean_7","rolling_mean_28","rolling_std_7","rolling_std_28"]
SEED = 42
BASELINES = ["lag_1","lag_7","rolling_mean_7","rolling_mean_28"]

def load_aggregate(archive):
    """Read only required public columns, discard customer IDs and invoice details immediately."""
    with zipfile.ZipFile(archive) as z:
        names = [n for n in z.namelist() if n.lower().endswith(".xlsx") and not n.startswith("__MACOSX/")]
        assert len(names)==1,names
        cols = ["InvoiceNo","StockCode","Description","Quantity","InvoiceDate","UnitPrice","Country"]
        with z.open(names[0]) as f:
            raw = pd.read_excel(f, usecols=cols, engine="openpyxl", dtype={"InvoiceNo":str,"StockCode":str})
    total_rows=len(raw)
    raw["date"]=pd.to_datetime(raw["InvoiceDate"], errors="coerce").dt.normalize()
    raw["StockCode"]=raw["StockCode"].str.strip().str.upper()
    valid=raw[(raw["Country"]=="United Kingdom") &
              ~raw["InvoiceNo"].str.upper().str.startswith("C",na=True) &
              raw["StockCode"].str.fullmatch(r"[0-9]{5}[A-Z]?",na=False) &
              (raw["Quantity"]>0)&(raw["UnitPrice"]>0)&
              raw["date"].between(START,TEST_END)].copy()
    qualified=len(valid)
    # Top SKUs based only on total positive purchased units in the training window.
    training=valid[valid["date"]<=TRAIN_END]
    sku_totals=training.groupby("StockCode")["Quantity"].sum().sort_values(ascending=False,kind="stable")
    selected=sku_totals.head(TOP_K).index.tolist()
    # Assign deterministic index according to fixed training-only rank.
    skus=[]
    for idx,code in enumerate(selected):
        desc=training.loc[training.StockCode==code,"Description"].dropna().astype(str).str.strip().value_counts()
        skus.append({"sku_index":idx,"stock_code":code,"name":str(desc.index[0]) if len(desc) else code,
                     "training_units":int(sku_totals.loc[code])})
    agg=valid[valid.StockCode.isin(selected)].groupby(["StockCode","date"])["Quantity"].sum()
    grid=pd.MultiIndex.from_product([selected,pd.date_range(START,TEST_END)],names=["StockCode","date"])
    panel=agg.reindex(grid,fill_value=0).rename("actual").reset_index()
    del raw,valid,training
    panel["sku_index"]=panel["StockCode"].map({code:i for i,code in enumerate(selected)})
    panel=panel.sort_values(["sku_index","date"]).reset_index(drop=True)
    panel["day_of_week"]=panel.date.dt.dayofweek
    panel["month"]=panel.date.dt.month
    panel["day_of_month"]=panel.date.dt.day
    grouped=panel.groupby("sku_index",sort=False)["actual"]
    for lag in [1,7,14,28]:
        panel[f"lag_{lag}"]=grouped.shift(lag)
    for win in [7,28]:
        panel[f"rolling_mean_{win}"]=grouped.transform(lambda s:s.shift(1).rolling(win,min_periods=win).mean())
        panel[f"rolling_std_{win}"]=grouped.transform(lambda s:s.shift(1).rolling(win,min_periods=win).std(ddof=0))
    panel=panel.dropna(subset=FEATURE_NAMES).reset_index(drop=True)
    return panel,skus,{"source_rows":total_rows,"filtered_positive_uk_merchandise_rows":qualified}

def scores(y,p):
    y,p=np.asarray(y,float),np.asarray(p,float)
    absolute=np.abs(y-p)
    return {"n":len(y),"mae":float(absolute.mean()),"rmse":float(np.sqrt(np.mean((y-p)**2))),
            "wape_pct":float(100*absolute.sum()/y.sum()) if y.sum() else None,
            "bias_pred_minus_actual":float(np.mean(p-y)),
            "actual_units":float(y.sum()),"predicted_units":float(p.sum())}

def export_model(model, meta):
    trees=[]
    for est in model.estimators_[:,0]:
        t=est.tree_
        trees.append({"children_left":t.children_left.tolist(),"children_right":t.children_right.tolist(),
                      "feature":t.feature.tolist(),"threshold":t.threshold.tolist(),
                      "value":t.value[:,0,0].tolist()})
    return {"schema_version":1,"model_type":"gradient_boosting_regressor","feature_names":FEATURE_NAMES,
            "initial_prediction":float(model.init_.constant_[0,0]),"learning_rate":model.learning_rate,
            "trees":trees,"clip_min":0.0,"provenance":meta}

def predict_json(artifact, X):
    # sklearn converts prediction features to float32 before traversing trees.
    X=np.asarray(X,dtype=np.float32); out=[]
    for row in X:
        pred=artifact["initial_prediction"]
        for t in artifact["trees"]:
            i=0
            while t["children_left"][i]!=-1:
                i=t["children_left"][i] if float(row[t["feature"][i]])<=t["threshold"][i] else t["children_right"][i]
            pred+=artifact["learning_rate"]*t["value"][i]
        out.append(max(0,pred))
    return np.array(out)

def main(output, archive=None):
    if archive is None:
        with TemporaryDirectory(prefix="retail_uci_") as temp:
            archive=Path(temp)/"retail.zip"
            subprocess.run(["curl","--fail","--location","--silent","--show-error","--max-time","180",URL,"--output",str(archive)],check=True)
            source_sha=hashlib.sha256(archive.read_bytes()).hexdigest()
            panel,skus,counts=load_aggregate(archive)
    else:
        source_sha=hashlib.sha256(Path(archive).read_bytes()).hexdigest()
        panel,skus,counts=load_aggregate(archive)
    # Chronological split of target dates. Forecast one day ahead with observed prior-day demand.
    tr=panel[panel.date<=TRAIN_END].copy()
    va=panel[(panel.date>TRAIN_END)&(panel.date<=VAL_END)].copy()
    ts=panel[(panel.date>VAL_END)&(panel.date<=TEST_END)].copy()
    assert tr.date.max()<va.date.min()<=va.date.max()<ts.date.min()
    Xtr=tr[FEATURE_NAMES].to_numpy(dtype=np.float32)
    Xva=va[FEATURE_NAMES].to_numpy(dtype=np.float32)
    Xts=ts[FEATURE_NAMES].to_numpy(dtype=np.float32)
    ytr,yva,yts=tr.actual.to_numpy(),va.actual.to_numpy(),ts.actual.to_numpy()
    val_base={b:scores(yva,va[b]) for b in BASELINES}
    selected_base=min(BASELINES,key=lambda b:val_base[b]["mae"])
    # Choose hyperparameters using validation MAE only. Test set remains unseen.
    candidates=[
        {"loss":"squared_error","n_estimators":100,"max_depth":2,"learning_rate":0.05},
        {"loss":"huber","n_estimators":100,"max_depth":2,"learning_rate":0.05},
        {"loss":"absolute_error","n_estimators":100,"max_depth":2,"learning_rate":0.05},
        {"loss":"squared_error","n_estimators":120,"max_depth":3,"learning_rate":0.05},
        {"loss":"huber","n_estimators":120,"max_depth":3,"learning_rate":0.05},
        {"loss":"absolute_error","n_estimators":120,"max_depth":3,"learning_rate":0.05},
    ]
    validation=[]
    for params in candidates:
        model=GradientBoostingRegressor(**params,min_samples_leaf=6,random_state=SEED)
        model.fit(Xtr,ytr)
        score=scores(yva,np.maximum(0,model.predict(Xva)))
        validation.append({"params":params,"metrics":score})
        print("validation",params,score,flush=True)
    selected=min(validation,key=lambda r:r["metrics"]["mae"])
    final=GradientBoostingRegressor(**selected["params"],min_samples_leaf=6,random_state=SEED)
    final.fit(np.concatenate([Xtr,Xva]),np.concatenate([ytr,yva]))
    prediction=np.maximum(0,final.predict(Xts))
    baseline=ts[selected_base].to_numpy(float)
    test_model=scores(yts,prediction);test_base=scores(yts,baseline)
    eval_dates={key:{"start":str(frame.date.min().date()),"end":str(frame.date.max().date()),"rows":len(frame)} for key,frame in [("train",tr),("validation",va),("test",ts)]}
    provenance={"source":SOURCE,"source_url":SOURCE_PAGE,"data_url":URL,"license":"CC BY 4.0","license_url":LICENSE_URL,
                "archive_sha256":source_sha,"description":"Historical one-day-ahead observed UK positive merchandise unit-sales forecast from a licensed UCI dataset. Top 24 SKUs selected by training-period units, zero-filled SKU-day panel; no raw invoices/customer identifiers are retained or published. Actual and lagged demand use only dates before target for features. Data dates in UK local calendar.","sklearn_version":sklearn.__version__,"feature_schema":"day_of_week 0=Monday; month 1–12; day_of_month 1–31; rolling windows shifted by one day; rolling std uses population ddof=0; sku_index training-only sales rank (0-based).","training_summary":"GradientBoostingRegressor selected by validation MAE, fit on train+validation, evaluate once on chronological test."}
    tests={b:scores(yts,ts[b]) for b in BASELINES}
    # Metrics by SKU and calendar month give retrospective diagnostics, not live drift.
    tmp=ts[["date","sku_index","actual"]].copy();tmp["prediction"]=prediction;tmp["baseline"]=baseline
    tmp["period"]=tmp.date.dt.strftime("%Y-%m")
    monthly=[]
    for period,g in tmp.groupby("period",sort=True):
        monthly.append({"period":period,"model":scores(g.actual,g.prediction),"baseline":scores(g.actual,g.baseline)})
    per_sku=[]
    for sku,g in tmp.groupby("sku_index",sort=True):
        per_sku.append({"sku_index":int(sku),"model":scores(g.actual,g.prediction),"baseline":scores(g.actual,g.baseline)})
    metrics={"schema_version":1,"provenance":provenance,"source_counts":counts,"sku_count":len(skus),
             "skus":skus,"splits":eval_dates,
             "evaluation":{"objective":"MAE (units)","selection":"validation MAE only","selected_baseline":selected_base,
                           "model":test_model,"baseline":test_base,"all_baselines":tests,
                           "mae_improvement_pct":100*(test_base["mae"]-test_model["mae"])/test_base["mae"],
                           "rmse_improvement_pct":100*(test_base["rmse"]-test_model["rmse"])/test_base["rmse"],
                           "validation":validation,"validation_baselines":val_base,"selected_model_params":selected["params"]},
             "monitoring":{"monthly":monthly,"by_sku":per_sku,"scope":"retrospective holdout only; no live monitoring or stockout information"},
             "limitations":["Historical observed sales are not unconstrained demand: zeros may mean closures/no sale/stockouts. No promotion, inventory, pricing, delivery or holiday features are used.","Only UK positive-price non-cancelled positive merchandise quantities; returned goods are excluded, not netted against sales.","One retailer, 2010-2011, 24 top sellers selected only in training; no claims about broader or current stores.","One-day-ahead rolling forecast uses actual past-day units as available; not a multi-day forecast or reorder recommendation.","Test Dec 1-8 is partial month; Dec 9 potentially partial day excluded. Wholesale purchases/outliers are retained.","Store-local timezone and date metadata as provided; no customer-level fields retained."]}
    artifact=export_model(final,provenance)
    artifact["sku_metadata"]=skus
    artifact["known_sku_indices"]=[sku["sku_index"] for sku in skus]
    development_features=np.concatenate([Xtr,Xva]).astype(float)
    metrics["training_reference"]={f:{"mean":float(development_features[:,i].mean()),
        "std":float(development_features[:,i].std()),"min":float(development_features[:,i].min()),
        "max":float(development_features[:,i].max())} for i,f in enumerate(FEATURE_NAMES)}
    metrics["training_reference_scope"]="train+validation model-fit features; population std; descriptive reference only, not a live drift threshold."
    # Continuous numeric PSI: quantile bins from fit features only; remove tied
    # cut-points. Extend tails to infinity and apply Jeffreys pseudocounts.
    # For constant reference features, split strictly smaller/equal/larger.
    drift=[]
    for i,f in enumerate(FEATURE_NAMES):
        ref=development_features[:,i]
        test=Xts[:,i].astype(float)
        if ref.min()==ref.max():
            cuts=np.array([ref.min(),np.nextafter(ref.min(),np.inf)])
        else:
            cuts=np.unique(np.quantile(ref,np.arange(1,10)/10))
        bins=np.concatenate(([-np.inf],cuts,[np.inf]))
        ref_counts=np.histogram(ref,bins=bins)[0]
        test_counts=np.histogram(test,bins=bins)[0]
        assert ref_counts.sum()==len(ref) and test_counts.sum()==len(test)
        ref_p=(ref_counts+0.5)/(len(ref)+0.5*len(ref_counts))
        test_p=(test_counts+0.5)/(len(test)+0.5*len(test_counts))
        psi=float(np.sum((test_p-ref_p)*np.log(test_p/ref_p)))
        drift.append({"feature":f,"reference_min":float(ref.min()),"reference_max":float(ref.max()),
                      "test_min":float(test.min()),"test_max":float(test.max()),"psi":psi,
                      "reference_rows":len(ref),"test_rows":len(test),"cutpoints":cuts.tolist(),
                      "reference_counts":ref_counts.tolist(),"test_counts":test_counts.tolist()})
    metrics["monitoring"]["feature_drift"]=drift
    metrics["monitoring"]["psi_method"]="Reference train+validation fit feature deciles, deduplicated cuts, infinite outer bins; constant reference split below/equal/above; +0.5 pseudocount per bin for finite proportions. PSI is a retrospective descriptive shift statistic, not a live alarm; calendar shifts are expected under chronological split."
    metrics["replay_fingerprint_sha256"]=hashlib.sha256(
        json.dumps([{"date":str(r.date.date()),"sku_index":int(r.sku_index),"features":[float(v) for v in feat],
                     "actual":int(r.actual),"prediction":float(p),"baseline":float(b)}
                    for (_,r),feat,p,b in zip(ts.iterrows(),Xts,prediction,baseline)],separators=(",",":"),allow_nan=False).encode()).hexdigest()
    artifact["feature_importances"]=final.feature_importances_.tolist()
    js_prediction=predict_json(artifact,Xts)
    max_abs=float(np.max(np.abs(js_prediction-prediction)))
    assert max_abs<1e-8, max_abs
    replay_rows=[]
    for (_,r),feat,p,b in zip(ts.iterrows(),Xts,prediction,baseline):
        replay_rows.append({"date":str(r.date.date()),"sku_index":int(r.sku_index),"features":[float(v) for v in feat],"actual":int(r.actual),"prediction":float(p),"baseline":float(b)})
    replay={"schema_version":1,"provenance":provenance,"skus":skus,"rows":replay_rows}
    metrics["parity"]={"rows_checked":len(Xts),"max_abs_error":max_abs,"method":"JSON tree traversal against sklearn prediction, float32 features; predictions clipped nonnegative"}
    output=Path(output);output.mkdir(exist_ok=True,parents=True)
    for name,data in [("model.json",artifact),("metrics.json",metrics),("replay.json",replay)]:
        path=output/name
        path.write_text(json.dumps(data,ensure_ascii=False,separators=(",",":"),allow_nan=False)+"\n",encoding="utf8")
        print(path,path.stat().st_size,flush=True)
    print(json.dumps({"counts":counts,"splits":eval_dates,"selected":selected,"baseline":selected_base,
                      "model":test_model,"base":test_base,"all_bases":tests,"parity":max_abs,
                      "mae_improvement_pct":metrics["evaluation"]["mae_improvement_pct"],
                      "rmse_improvement_pct":metrics["evaluation"]["rmse_improvement_pct"]},indent=2),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--output",default=".");p.add_argument("--archive",help="Optional existing official UCI ZIP; no copy retained.")
    args=p.parse_args();main(args.output,args.archive)
