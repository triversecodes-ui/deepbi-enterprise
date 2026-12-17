import io, os, json, uuid, sqlite3, re
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import pandas as pd
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, r2_score
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.pagesizes import A4
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import joblib
ROOT=Path(__file__).resolve().parents[2]
DATA=ROOT/'datasets'; REPORTS=ROOT/'generated_reports'; MODELS=ROOT/'model_artifacts'
for d in (DATA,REPORTS,MODELS): d.mkdir(exist_ok=True,parents=True)
DB=ROOT/'deepbi.sqlite3'
def conn():
 c=sqlite3.connect(DB);c.row_factory=sqlite3.Row;return c
with conn() as c:
 c.execute('CREATE TABLE IF NOT EXISTS datasets(id TEXT PRIMARY KEY,name TEXT,created TEXT,rows INT,columns INT,version INT DEFAULT 1)')
 c.execute('CREATE TABLE IF NOT EXISTS reports(id TEXT PRIMARY KEY,dataset_id TEXT,created TEXT,path TEXT)')
 c.execute('CREATE TABLE IF NOT EXISTS models(id TEXT PRIMARY KEY,dataset_id TEXT,target TEXT,task TEXT,metrics TEXT,path TEXT)')
app=FastAPI(title='DeepBI Enterprise API',version='0.1.0')
app.add_middleware(CORSMiddleware,allow_origins=os.getenv('CORS_ORIGINS','http://localhost:5173').split(','),allow_methods=['*'],allow_headers=['*'])
def path_for(i):return DATA/f'{i}.csv'
def get_df(i):
 if not re.fullmatch('[a-f0-9]{32}',i) or not path_for(i).exists():raise HTTPException(404,'Dataset not found')
 return pd.read_csv(path_for(i))
def safe(x):
 if isinstance(x,(np.integer,)):return int(x)
 if isinstance(x,(np.floating,)):return float(x) if np.isfinite(x) else None
 if isinstance(x,(pd.Timestamp,datetime)):return x.isoformat()
 if pd.isna(x):return None
 return x
class Apply(BaseModel):
 dataset_id:str
 missing_strategy:str='median'
 drop_duplicates:bool=True
 normalize_categories:bool=True
class Train(BaseModel):
 dataset_id:str
 target:str
 task:str='auto'
class Analyze(BaseModel):dataset_id:str
class Generate(BaseModel):dataset_id:str
@app.get('/api/health')
def health():return {'status':'ok'}
@app.post('/api/datasets/upload')
async def upload(file:UploadFile=File(...)):
 name=Path(file.filename or 'upload').name;ext=Path(name).suffix.lower()
 raw=await file.read()
 if len(raw)>1_073_741_824:raise HTTPException(413,'Maximum upload size is 1 GB')
 try:
  if ext in ('.csv','.tsv'):
   df=pd.read_csv(io.BytesIO(raw),sep=None,engine='python',encoding='utf-8-sig')
  elif ext in ('.xlsx','.xls'):
   df=pd.read_excel(io.BytesIO(raw))
  elif ext=='.json':df=pd.json_normalize(json.loads(raw))
  elif ext=='.jsonl':df=pd.read_json(io.BytesIO(raw),lines=True)
  elif ext=='.parquet':df=pd.read_parquet(io.BytesIO(raw))
  else:raise HTTPException(415,'Supported: CSV, TSV, XLSX, XLS, JSON, JSONL, Parquet')
 except HTTPException:raise
 except Exception as e:raise HTTPException(422,f'Could not parse file: {str(e)[:200]}')
 if df.empty or not len(df.columns):raise HTTPException(422,'Dataset has no records')
 i=uuid.uuid4().hex;df.to_csv(path_for(i),index=False)
 with conn() as c:c.execute('INSERT INTO datasets(id,name,created,rows,columns) VALUES(?,?,?,?,?)',(i,name,datetime.now(timezone.utc).isoformat(),len(df),len(df.columns)))
 return {'id':i,'name':name,'rows':len(df),'columns':len(df.columns)}
@app.get('/api/datasets')
def datasets():
 with conn() as c:return [dict(r) for r in c.execute('SELECT * FROM datasets ORDER BY created DESC')]
@app.get('/api/datasets/{dataset_id}/preview')
def preview(dataset_id:str):
 df=get_df(dataset_id);return {'columns':list(df.columns),'rows':json.loads(df.head(30).to_json(orient='records',date_format='iso')),'total':len(df)}
@app.post('/api/preprocessing/analyze')
def profile(body:Analyze):
 df=get_df(body.dataset_id)
 missing=df.isna().sum().to_dict();dupes=int(df.duplicated().sum());issues=[]
 for col,n in missing.items():
  if n:issues.append({'column':col,'kind':'missing','count':int(n),'severity':'warning'})
 for col in df.select_dtypes(include=['object','string']):
  vals=df[col].dropna().astype(str);normalized=vals.str.strip().str.casefold()
  if vals.nunique()>normalized.nunique():issues.append({'column':col,'kind':'inconsistent capitalization or whitespace','count':int(vals.nunique()-normalized.nunique()),'severity':'review'})
 for col in df.select_dtypes(include='number'):
  s=df[col].dropna()
  if len(s)>3:
   q1,q3=s.quantile([.25,.75]);iqr=q3-q1
   if iqr>0:
    n=int(((s<q1-1.5*iqr)|(s>q3+1.5*iqr)).sum())
    if n:issues.append({'column':col,'kind':'statistical outlier (IQR)','count':n,'severity':'review'})
 return {'rows':len(df),'columns':len(df.columns),'missing':{k:int(v) for k,v in missing.items()},'duplicates':dupes,'issues':issues,'dtypes':{k:str(v) for k,v in df.dtypes.items()},'quality_score':round(100*(1-(int(df.isna().sum().sum())+dupes)/max(1,df.size)),2)}
@app.post('/api/preprocessing/apply')
def apply(body:Apply):
 df=get_df(body.dataset_id).copy();before=len(df)
 if body.drop_duplicates:df=df.drop_duplicates()
 for col in df.columns:
  if pd.api.types.is_numeric_dtype(df[col]):
   value=df[col].median() if body.missing_strategy=='median' else df[col].mean() if body.missing_strategy=='mean' else 0
   df[col]=df[col].fillna(0 if pd.isna(value) else value)
  else:
   if body.normalize_categories:df[col]=df[col].map(lambda v:v.strip().casefold() if isinstance(v,str) else v)
   mode=df[col].mode();df[col]=df[col].fillna(mode.iloc[0] if len(mode) else 'unknown')
 i=uuid.uuid4().hex;df.to_csv(path_for(i),index=False)
 with conn() as c:c.execute('INSERT INTO datasets(id,name,created,rows,columns,version) VALUES(?,?,?,?,?,?)',(i,'Cleaned '+body.dataset_id,datetime.now(timezone.utc).isoformat(),len(df),len(df.columns),2))
 return {'dataset_id':i,'rows':len(df),'duplicates_removed':before-len(df),'original_dataset_id':body.dataset_id}
@app.get('/api/datasets/{dataset_id}/download')
def download_data(dataset_id:str):get_df(dataset_id);return FileResponse(path_for(dataset_id),media_type='text/csv',filename=f'{dataset_id}.csv')
def kpis(df):
 numeric=df.select_dtypes(include='number');res={}
 for name,words in {'revenue':['revenue','sales','amount'],'expenses':['expenses','expense','cost'],'profit':['profit']}.items():
  match=next((c for c in numeric if c.lower().strip() in words),None)
  if match:res[name]={'value':round(float(numeric[match].sum()),2),'column':match,'formula':f'SUM({match})'}
 if 'profit' not in res and 'revenue' in res and 'expenses' in res:res['profit']={'value':round(res['revenue']['value']-res['expenses']['value'],2),'formula':'Revenue - Expenses'}
 if 'profit' in res and 'revenue' in res and res['revenue']['value']!=0:res['profit_margin_pct']={'value':round(100*res['profit']['value']/res['revenue']['value'],2),'formula':'100 * Profit / Revenue'}
 return res
@app.post('/api/bi/analyze')
def analyze(body:Analyze):
 df=get_df(body.dataset_id);return {'kpis':kpis(df),'numeric_summary':json.loads(df.describe().to_json()) if len(df.select_dtypes(include='number').columns) else {},'records':len(df)}
@app.get('/api/bi/dashboard/{dataset_id}')
def dashboard(dataset_id:str):return analyze(Analyze(dataset_id=dataset_id))
@app.post('/api/ml/train')
def train(body:Train):
 df=get_df(body.dataset_id)
 if body.target not in df:raise HTTPException(422,'Target column not found')
 df=df.dropna(subset=[body.target]);y=df[body.target];X=df.drop(columns=[body.target])
 if len(df)<20 or X.empty:raise HTTPException(422,'Need at least 20 labeled rows and one feature')
 task=body.task if body.task!='auto' else ('classification' if y.dtype=='object' or y.nunique()<=min(20,len(y)*.1) else 'regression')
 if task not in ('classification','regression'):raise HTTPException(422,'Choose classification or regression')
 if task=='regression' and not pd.api.types.is_numeric_dtype(y):raise HTTPException(422,'Regression target must be numeric')
 if task=='classification' and y.value_counts().min()<2:raise HTTPException(422,'Each class needs at least two examples')
 numeric=list(X.select_dtypes(include='number').columns);categorical=[c for c in X if c not in numeric]
 transformers=[]
 if numeric:transformers.append(('num',Pipeline([('imputer',SimpleImputer(strategy='median'))]),numeric))
 if categorical:transformers.append(('cat',Pipeline([('imputer',SimpleImputer(strategy='most_frequent')),('encoder',OneHotEncoder(handle_unknown='ignore'))]),categorical))
 pipeline=Pipeline([('preprocess',ColumnTransformer(transformers)),('model',RandomForestClassifier(n_estimators=100,random_state=42) if task=='classification' else RandomForestRegressor(n_estimators=100,random_state=42))])
 stratify=y if task=='classification' and y.value_counts().min()>=3 else None
 try:Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.2,random_state=42,stratify=stratify);pipeline.fit(Xtr,ytr);pred=pipeline.predict(Xte)
 except Exception as e:raise HTTPException(422,f'Training failed: {str(e)[:200]}')
 metrics={'accuracy':round(float(accuracy_score(yte,pred)),4),'f1_weighted':round(float(f1_score(yte,pred,average='weighted',zero_division=0)),4)} if task=='classification' else {'mae':round(float(mean_absolute_error(yte,pred)),4),'r2':round(float(r2_score(yte,pred)),4)}
 i=uuid.uuid4().hex;p=MODELS/f'{i}.joblib';joblib.dump({'pipeline':pipeline,'features':list(X.columns)},p)
 with conn() as c:c.execute('INSERT INTO models VALUES(?,?,?,?,?,?)',(i,body.dataset_id,body.target,task,json.dumps(metrics),str(p)))
 return {'model_id':i,'task':task,'metrics':metrics,'train_rows':len(Xtr),'test_rows':len(Xte)}
@app.get('/api/ml/models')
def models():
 with conn() as c:return [dict(r) for r in c.execute('SELECT id,dataset_id,target,task,metrics FROM models')]
class Predict(BaseModel):model_id:str;rows:list[dict]
@app.post('/api/ml/predict')
def predict(body:Predict):
 with conn() as c:r=c.execute('SELECT path FROM models WHERE id=?',(body.model_id,)).fetchone()
 if not r:raise HTTPException(404,'Model not found')
 obj=joblib.load(r['path']);frame=pd.DataFrame(body.rows)
 if any(c not in frame for c in obj['features']):raise HTTPException(422,'Missing model feature columns')
 return {'predictions':[safe(x) for x in obj['pipeline'].predict(frame[obj['features']])]}
@app.post('/api/reports/generate')
def report(body:Generate):
 df=get_df(body.dataset_id);p=profile(Analyze(dataset_id=body.dataset_id));metrics=kpis(df);rid=uuid.uuid4().hex;out=REPORTS/f'{rid}.pdf';styles=getSampleStyleSheet();story=[]
 def heading(s):story.append(Paragraph(s,styles['Heading1']));story.append(Spacer(1,12))
 def para(s):story.append(Paragraph(str(s).replace('&','&amp;').replace('<','&lt;'),styles['BodyText']));story.append(Spacer(1,8))
 heading('DeepBI Enterprise | Business Intelligence Report');para(f'Dataset: {body.dataset_id}');para(f'Generated: {datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")}');para(f'Records: {len(df):,} | Columns: {len(df.columns)}')
 heading('Executive Summary');para(f'Analyzed {len(df):,} records. Data quality score: {p["quality_score"]}%. {len(p["issues"])} data-quality findings require consideration.')
 for name,v in metrics.items():para(f'{name.replace("_"," ").title()}: {v["value"]:,.2f} ({v["formula"]})')
 heading('Dataset Overview');para('Columns: '+', '.join(map(str,df.columns)));para('Missing values: '+json.dumps(p['missing']));para(f'Duplicate rows: {p["duplicates"]}')
 heading('Data Quality & Preprocessing Recommendations')
 for issue in p['issues'][:25]:para(f'{issue["column"]}: {issue["kind"]} ({issue["count"]} affected). Review before applying changes.')
 if not p['issues']:para('No missing, duplicate-category, or IQR-outlier issues detected by the implemented checks.')
 heading('Business KPI Summary')
 if not metrics:para('No supported financial KPI columns found. No financial figures have been inferred.')
 else:
  for name,v in metrics.items():para(f'{name}: {v["value"]} | {v["formula"]}')
 numeric=df.select_dtypes(include='number')
 if len(numeric.columns):
  heading('Statistical Analysis');summary=numeric.describe().round(2)
  for col in summary.columns[:12]:para(f'{col}: mean {summary.loc["mean",col]}, median {numeric[col].median():.2f}, min {summary.loc["min",col]}, max {summary.loc["max",col]}')
  fig,ax=plt.subplots(figsize=(8,3.5));numeric.iloc[:,:5].mean().plot(kind='bar',ax=ax);ax.set_title('Mean by Numeric Field');fig.tight_layout();buf=io.BytesIO();fig.savefig(buf,format='png',dpi=130);plt.close(fig);buf.seek(0);heading('Business Charts');story.append(Image(buf,width=440,height=193))
 heading('Machine Learning Evaluation')
 with conn() as c:ms=[dict(r) for r in c.execute('SELECT target,task,metrics FROM models WHERE dataset_id=?',(body.dataset_id,))]
 if ms:
  for m in ms:para(f'Target {m["target"]}; task {m["task"]}; holdout metrics {m["metrics"]}')
 else:para('No trained model is linked to this dataset. Predictions and model accuracy are not available.')
 heading('Insights & Recommendations');para('Review flagged data-quality issues before using the results for operational decisions. Validate KPI mappings against your accounting definitions. Interpret descriptive associations as non-causal.')
 heading('Methodology & Limitations');para('Metrics are calculated directly from uploaded records. Missing financial fields are not estimated. Data profiling uses missing-value checks, duplicate detection, category normalization checks, and IQR statistical outlier screening. Model evaluation uses a seeded 80/20 holdout split where applicable.')
 doc=SimpleDocTemplate(str(out),pagesize=A4,rightMargin=42,leftMargin=42,topMargin=46,bottomMargin=46,title='DeepBI Business Intelligence Report');doc.build(story)
 with conn() as c:c.execute('INSERT INTO reports VALUES(?,?,?,?)',(rid,body.dataset_id,datetime.now(timezone.utc).isoformat(),str(out)))
 return {'report_id':rid,'download_url':f'/api/reports/{rid}/download'}
@app.get('/api/reports/{report_id}')
def report_info(report_id:str):
 with conn() as c:r=c.execute('SELECT id,dataset_id,created FROM reports WHERE id=?',(report_id,)).fetchone()
 if not r:raise HTTPException(404,'Report not found')
 return dict(r)
@app.get('/api/reports/{report_id}/download')
def report_download(report_id:str):
 with conn() as c:r=c.execute('SELECT path FROM reports WHERE id=?',(report_id,)).fetchone()
 if not r or not Path(r['path']).exists():raise HTTPException(404,'Report not found')
 return FileResponse(r['path'],media_type='application/pdf',filename=f'deepbi-report-{report_id[:8]}.pdf')
