import io
from fastapi.testclient import TestClient
from app.main import app
client=TestClient(app)
def test_workflow():
 csv=b'date,revenue,expenses,region\n2026-01-01,100,30,North\n2026-01-02,200,60,north\n2026-01-03,300,90,South\n'
 r=client.post('/api/datasets/upload',files={'file':('sales.csv',io.BytesIO(csv),'text/csv')});assert r.status_code==200,r.text
 i=r.json()['id'];p=client.post('/api/preprocessing/analyze',json={'dataset_id':i});assert p.status_code==200
 a=client.post('/api/bi/analyze',json={'dataset_id':i});assert a.json()['kpis']['revenue']['value']==600
 assert a.json()['kpis']['profit']['value']==420
 c=client.post('/api/preprocessing/apply',json={'dataset_id':i});assert c.status_code==200
 report=client.post('/api/reports/generate',json={'dataset_id':i});assert report.status_code==200,report.text
 pdf=client.get(report.json()['download_url']);assert pdf.status_code==200 and pdf.content.startswith(b'%PDF')
