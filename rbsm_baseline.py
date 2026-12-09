"""UNSW datathon: transparent risk weighting and future rating prediction."""
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.optimize import minimize
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, cohen_kappa_score, average_precision_score
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "baseline_rbsm_results"
OUT.mkdir(exist_ok=True)
ID = "Facility_Number"
rbsm_data = pd.read_csv(ROOT / "data/UNSW_RBSM_Data.csv")
star_rating = pd.read_csv(ROOT / "data/Star_Rating.csv")
rbsm_data["date"] = pd.to_datetime(rbsm_data.Date_Key, dayfirst=True)
star_rating["date"] = pd.to_datetime(star_rating.Reporting_Date, dayfirst=True)
rbsm_data = rbsm_data[rbsm_data.Risk_Indicator != "Star Rating"].copy()
domains = rbsm_data.drop_duplicates("Risk_Indicator").set_index("Risk_Indicator").Domain
rbsm_data["month"] = rbsm_data.date.dt.to_period("M")
star_rating.loc[~star_rating.Facility_Rating.between(1,5), "Facility_Rating"] = np.nan
# Use first-month quarterly snapshots; no forward filling of outcomes.
star_rating = star_rating[star_rating.date.dt.month.isin([1,4,7,10])].copy()
star_rating["quarter"] = star_rating.date.dt.to_period("Q")
# Features use three calendar months strictly before the target snapshot.
x = rbsm_data.pivot(index=[ID,"month"], columns="Risk_Indicator", values="Risk_Rating")
features = list(x.columns)
rows = []
for (facility, date), g in star_rating.groupby([ID,"date"]):
    months = pd.period_range(date.to_period("M")-3, periods=3, freq="M")
    idx = pd.MultiIndex.from_product([[facility], months], names=[ID,"month"])
    hist = x.reindex(idx)
    if not hist.notna().any().any():
        continue
    row = {ID:facility, "date":date, **hist.mean().to_dict()}
    row.update({"target_"+k:v for k,v in zip(g.Rating_Type,g.Facility_Rating)})
    rows.append(row)
data = pd.DataFrame(rows).sort_values("date")
data.to_csv(OUT/"model_data.csv",index=False)
targets = [c for c in data if c.startswith("target_")]

def fit_predict(train, test, cols, target, method):
    imp = SimpleImputer(strategy="median", keep_empty_features=True)
    a = imp.fit_transform(train[cols])/5
    b = imp.transform(test[cols])/5
    y = 5-train[target].to_numpy()
    p = len(cols)
    if method in ("equal_indicator","equal_domain"):
        if method == "equal_indicator":
            w = np.ones(p)/p
        else:
            d = domains.loc[cols]
            w = np.array([1/(d.nunique()*(d==v).sum()) for v in d])
        model = Ridge(alpha=1, positive=True).fit((a@w).reshape(-1,1),y)
        pred = model.predict((b@w).reshape(-1,1))
    else:
        # Nonnegative coefficients: greater risk cannot improve predicted quality.
        model = Ridge(alpha=5, positive=True).fit(a,y)
        coef = model.coef_
        w = coef/coef.sum() if coef.sum()>0 else np.full(p,np.nan)
        pred = model.predict(b)
    return np.clip(5-pred,1,5),w

metrics, weights, predictions = [], [], []
def evaluate(train,test,target,split):
    train=train.dropna(subset=[target])
    test=test.dropna(subset=[target])
    if len(train)<20 or test.empty: return
    sets = {
        "equal_indicator":features,
        "equal_domain":features,
        "learned":features,
        "without_clinical":[c for c in features if domains[c]!="Clinical"],
        "clinical_increment_base":[c for c in features if domains[c] in ["Operational","People","Customer"]],
        "clinical_increment_full":[c for c in features if domains[c] in ["Operational","People","Customer","Clinical"]],
    }
    for method,cols in sets.items():
        pred,w=fit_predict(train,test,cols,target,method)
        y=test[target].to_numpy()
        poor=y<3
        metrics.append(dict(target=target,split=split,method=method,n=len(y),
            mae=mean_absolute_error(y,pred),
            accuracy=np.mean(y==np.rint(pred)),
            kappa=cohen_kappa_score(y,np.rint(pred),labels=[1,2,3,4,5],weights="quadratic"),
            auprc=average_precision_score(poor,-pred) if 0<poor.sum()<len(y) else np.nan))
        for c,v in zip(cols,w):
            weights.append(dict(target=target,split=split,method=method,indicator=c,domain=domains[c],weight=v))
        for facility,date,actual,estimate in zip(test[ID],test.date,y,pred):
            predictions.append(dict(target=target,split=split,method=method,facility=facility,date=date,actual=actual,prediction=estimate))

dates=sorted(data.date.unique())
for target in targets:
    # Expanding-window validation; all training outcomes precede test outcomes.
    for date in dates[2:]:
        evaluate(data[data.date<date],data[data.date==date],target,"time_"+str(pd.Timestamp(date).date()))
    # Joint facility and future-time holdout at final snapshot.
    for i,(tr,te) in enumerate(GroupKFold(5).split(data,groups=data[ID])):
        train=data.iloc[tr]; test=data.iloc[te]
        evaluate(train[train.date<dates[-1]],test[test.date==dates[-1]],target,f"facility_{i}")
m=pd.DataFrame(metrics); w=pd.DataFrame(weights)
m.to_csv(OUT/"metrics.csv",index=False)
w.to_csv(OUT/"weights.csv",index=False)
pd.DataFrame(predictions).to_csv(OUT/"predictions.csv",index=False)
stability=w[(w.method=="learned") & w.split.str.startswith("time_")].groupby(["target","domain","indicator"]).weight.agg(["mean","std","min","max","count"])
stability.to_csv(OUT/"weight_stability.csv")
print(m[m.split.str.startswith("time_")].groupby(["target","method"])[["mae","accuracy","kappa","auprc"]].mean().round(3))
