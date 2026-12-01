"""Two native JPEG workers through the actual app entry point, one at a time."""
import hashlib,io,json,resource,time,zipfile
from pathlib import Path
from src.photo_batch import PhotoBatch
from app.streamlit_app import run_job

HERE=Path(__file__).resolve().parent
fixed=[('/Users/evanchen/Downloads/ahmet-yuksek-7lK0bpUj8AA-unsplash.jpg','2fc5b672331cfb4e4556522c5dc8a7e871200a612012936c9a73be9e24558ff3'),
       ('/Users/evanchen/Downloads/martin-bennie-MhYU5K4A93I-unsplash.jpg','52149e10cb1c335b4791065e6e37719b3067e4d9ba7372b8043cc5ed28d1288d')]
files=[]
for p,digest in fixed:
 data=Path(p).read_bytes();assert hashlib.sha256(data).hexdigest()==digest
 files.append((Path(p).name,data))
batch=PhotoBatch(files,'PNG');rows=[];started=time.perf_counter()
try:
 for n in range(2):
  begin=time.perf_counter();assert batch.step(lambda data,suffix:run_job(data,suffix,color=True))
  row=batch.rows[n];assert row['status']=='done',row
  assert row['input_sha256']==fixed[n][1]
  if n==0:
   single=json.loads((HERE/'native_results.json').read_text())[-1]
   assert row['output_sha256']==single['delivery']['output_png_sha256']
  assert not any(hasattr(v,'shape') for r in batch.rows for v in r.values())
  rows.append({k:row[k] for k in ('name','input_sha256','output_sha256','size','bytes','status')}|{'seconds':time.perf_counter()-begin,'parent_peak_rss_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'worker_peak_rss_bytes':resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss})
  print(n,row['size'],'completed',flush=True)
 data=batch.archive()
 with zipfile.ZipFile(io.BytesIO(data)) as archive:
  assert len(archive.namelist())==5
  for row in batch.rows:
   output=Path(row['output']);assert hashlib.sha256(archive.read(output.name)).hexdigest()==row['output_sha256']
 record={'rows':rows,'seconds':time.perf_counter()-started,'zip_bytes':len(data),
  'single_batch_first_native_png_exact':True,'sequential_workers':True,'native_arrays_retained_in_queue':False,
  'parent_peak_rss_including_zip_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
  'memory_note':'macOS ru_maxrss is bytes; parent and child are separate process peaks, not a measured simultaneous total. One two-photo sample, not a maximum-user load guarantee.'}
finally:
 folder=batch.folder;batch.close();assert not folder.exists()
record['temporary_files_cleaned']=True
(HERE/'native_batch_results.json').write_text(json.dumps(record,indent=2)+'\n')
