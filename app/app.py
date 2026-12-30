"""Local training review app. No changes to the competition package are made."""
from __future__ import annotations
import argparse,csv,hashlib,importlib.util,io,json,math,mimetypes,os,re,shutil,signal,subprocess,sys,threading,time,uuid
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs,urlparse,unquote
ROOT=Path(__file__).resolve().parent
MAX_UPLOAD=1024**3
MAX_RESULT=8*1024**2
ANGLES={'0度','45度','90度'}

def read_json(path):return json.loads(path.read_text(encoding='utf-8-sig'))
def write_json(path,value):
 tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8');os.replace(tmp,path)
def metadata(path):
 try:import cv2
 except ImportError:raise ValueError('应用环境缺少opencv-python，请使用准备好的应用环境或安装requirements-app.txt。')
 cap=cv2.VideoCapture(str(path))
 try:
  if not cap.isOpened():raise ValueError('无法读取视频，请使用浏览器和OpenCV均支持的MP4视频。')
  fps=float(cap.get(cv2.CAP_PROP_FPS));width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH));height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT));n=0
  # Decode rather than trusting container frame-count metadata.
  while True:
   ok,_=cap.read()
   if not ok:break
   n+=1
  if n<1 or width<1 or height<1 or not math.isfinite(fps) or not 1<=fps<=240:raise ValueError('视频元数据不合法或没有可解码帧。')
  return dict(width=width,height=height,fps=fps,n_frames=n,duration=n/fps)
 finally:cap.release()
def parse_predictions(text,meta,expected_video=None):
 if text.lstrip().startswith('['):rows=json.loads(text)
 else:rows=[json.loads(line) for line in text.splitlines() if line.strip()]
 if not isinstance(rows,list) or len(rows)>100000:raise ValueError('预测应为JSON数组或逐行JSON，最多100000条。')
 ids={str(x.get('video_id','')) for x in rows if isinstance(x,dict)}
 if len(ids)>1:raise ValueError('结果含多个视频，请先选取与当前视频对应的一个视频结果。')
 if expected_video and ids and ids!={expected_video}:raise ValueError('预测video_id与本次任务不一致。')
 out=[];seen=set()
 for row in rows:
  if not isinstance(row,dict):raise ValueError('每条落点应为对象。')
  fid=row.get('frame_id');x=row.get('x');y=row.get('y')
  if type(fid) is not int or not 0<=fid<meta['n_frames']:raise ValueError('落点frame_id应为视频范围内的整数，帧号从0开始。')
  if isinstance(x,bool) or isinstance(y,bool) or not isinstance(x,(float,int)) or not isinstance(y,(float,int)):raise ValueError('落点坐标必须为数值。')
  x=float(x);y=float(y)
  if not math.isfinite(x) or not math.isfinite(y) or not 0<=x<meta['width'] or not 0<=y<meta['height']:raise ValueError('落点坐标非有限值或超出原始视频画面。')
  key=(fid,x,y)
  if key in seen:continue
  seen.add(key);out.append(dict(frame_id=fid,x=x,y=y,time=fid/meta['fps']))
 return sorted(out,key=lambda x:(x['frame_id'],x['x'],x['y']))
def in_region(point,region,meta):
 if region is None:return False
 x=point['x']/meta['width'];y=point['y']/meta['height'];return region['x0']<=x<=region['x1'] and region['y0']<=y<=region['y1']
def validate_region(region):
 if region is None:return None
 if not isinstance(region,dict):raise ValueError('目标区域格式不正确。')
 for key in ['x0','y0','x1','y1']:
  val=region.get(key)
  if isinstance(val,bool) or not isinstance(val,(float,int)) or not math.isfinite(val) or not 0<=val<=1:raise ValueError('目标区域应使用0到1的归一化坐标。')
 if region['x0']>=region['x1'] or region['y0']>=region['y1']:raise ValueError('目标区域宽高必须大于0。')
 return {k:float(region[k]) for k in ['x0','y0','x1','y1']}
def source_fingerprint(project):
 files=sorted(p for p in (project/'participant').rglob('*') if p.is_file() and p.suffix in ['.py','.json','.onnx'])
 return {p.relative_to(project).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
def algorithm_label(project):
 if not project:return '未配置算法'
 visual=project/'participant/configs/c_visual.json'
 if visual.exists():
  label='C轨迹＋图像复核版 2026-12-05' if read_json(visual).get('enabled') else 'C轨迹版 2026-12-05'
  return 'A E3＋'+label if (project/'participant/solution_e3_c.py').is_file() else label
 return '已配置参赛算法'

class App:
 def __init__(self,args):
  self.args=args;self.data=Path(args.data).resolve();self.data.mkdir(parents=True,exist_ok=True);self.project=Path(args.project).resolve() if args.project else None
  self.jobs={};self.lock=threading.RLock();self.workers=ThreadPoolExecutor(max_workers=1);self.processes={};self.samples=read_json(ROOT/'samples/catalog.json') if (ROOT/'samples/catalog.json').exists() else []
  for p in self.data.glob('*/job.json'):
   try:
    j=read_json(p)
    if j['status'] in ['queued','running']:j.update(status='failed',stage='任务已中断',error='应用重启中断了上次任务，请重新分析。');write_json(p,j)
    self.jobs[j['id']]=j
   except (ValueError,KeyError,OSError):pass
 def save(self,j):
  with self.lock:write_json(self.data/j['id']/'job.json',j)
 def get(self,jid):
  with self.lock:
   if jid not in self.jobs:raise KeyError('任务不存在。')
   return self.jobs[jid]
 def update(self,jid,**values):
  with self.lock:j=self.get(jid);j.update(values);self.save(j)
 def public(self,j):
  with self.lock:
   result=dict(j);result['video_url']='/media/'+j['id'];result.pop('local_path',None);return result
 def capability(self):
  ok=bool(self.project and (self.project/'run.py').is_file());python=self.args.algorithm_python or sys.executable
  return dict(project_configured=ok,can_start=ok,decoder=self.args.decoder,mode='official_runner',message='已配置算法入口；点击分析后由实际任务检查目标环境。' if ok else '尚未配置服务器算法目录。可以使用历史示例或导入已有结果。',algorithm_python=Path(python).name,algorithm_label=algorithm_label(self.project),solution=getattr(self.args,'solution','participant.solution:Solution'))
 def inspect(self,jid):
  try:
   j=self.get(jid);meta=metadata(Path(j['local_path']))
   with self.lock:
    if j['status']=='cancelled':return
    j.update(meta=meta,status='ready',stage='视频已就绪');self.save(j)
  except Exception as e:self.update(jid,status='failed',stage='视频读取失败',error=str(e))
 def create_upload(self,path,title,angle,jid):
  j=dict(id=jid,title=title,angle=angle,local_path=str(path),created_at=time.time(),status='inspecting',stage='正在检查视频',meta=None,events=[],region=None,source='uploaded',error=None)
  with self.lock:self.jobs[jid]=j;self.save(j)
  self.workers.submit(self.inspect,jid);return j
 def create_sample(self,sid):
  s=next((s for s in self.samples if s['id']==sid),None)
  if not s:raise ValueError('示例不存在。')
  jid=uuid.uuid4().hex;folder=self.data/jid;folder.mkdir()
  local=(ROOT/'samples'/s['video']).resolve();meta=s['meta'];events=parse_predictions((ROOT/'samples'/s['predictions']).read_text(encoding='utf-8-sig'),meta)
  j=dict(id=jid,title=s['title'],angle=s['angle'],local_path=str(local),created_at=time.time(),status='complete',stage='C实测结果已载入' if s.get('result_source')=='recorded' else '历史结果已载入',meta=meta,events=events,region=None,source=s.get('result_source','historical'),provenance=s['provenance'],error=None)
  with self.lock:self.jobs[jid]=j;self.save(j)
  return j
 def start(self,jid):
  with self.lock:
   j=self.get(jid)
   if j['status'] not in ['ready','failed','complete','cancelled'] or not j.get('meta'):raise ValueError('请等待视频就绪，再开始分析。')
   if not self.capability()['can_start']:raise ValueError('未配置算法目录，请在官方服务器设置--project参数。')
   j.update(status='queued',stage='等待本地算法',error=None,source='live',events=[],provenance=None);self.save(j)
  self.workers.submit(self.run,jid)
 def cancel(self,jid):
  with self.lock:
   j=self.get(jid)
   if j['status'] not in ['queued','running','inspecting']:raise ValueError('当前任务不在处理中。')
   j.update(status='cancelled',stage='已取消',events=[]);self.save(j);p=self.processes.get(jid)
  if p:self.kill(p)
 @staticmethod
 def kill(p):
  if p.poll() is not None:return
  if os.name=='nt':
   subprocess.run(['taskkill','/PID',str(p.pid),'/T','/F'],capture_output=True)
  else:
   try:os.killpg(p.pid,signal.SIGKILL)
   except ProcessLookupError:pass
 def run(self,jid):
  try:
   j=self.get(jid)
   if j['status']=='cancelled':return
   folder=self.data/jid;inp=folder/'input';inp.mkdir(exist_ok=True);out=folder/'output';out.mkdir(exist_ok=True)
   shared=self.data/'engine_cache';shared.mkdir(exist_ok=True);cache=out/'trt_cache'
   if not cache.exists():
    try:cache.symlink_to(shared,target_is_directory=True)
    except OSError:pass
   dest=inp/'video.mp4'
   if not dest.exists():
    try:os.link(j['local_path'],dest)
    except OSError:shutil.copyfile(j['local_path'],dest)
   meta=j['meta'];entry=dict(video_id=jid,path='video.mp4',angle=j['angle'],fps=meta['fps'],width=meta['width'],height=meta['height'],n_frames=meta['n_frames'])
   write_json(inp/'manifest.json',{'name':'training_review','videos':[entry]})
   python=self.args.algorithm_python or sys.executable
   env=dict(os.environ);env['PYTHONUNBUFFERED']='1'
   self.update(jid,status='running',stage='正在校验算法框架')
   with (folder/'execution.log').open('w',encoding='utf-8') as log:
    commands=[[python,str(self.project/'integrity.py'),'--verify'],[python,str(self.project/'run.py'),'--input',str(inp),'--output',str(out),'--solution',getattr(self.args,'solution','participant.solution:Solution'),'--decoder',self.args.decoder,'--timeout-sec',str(self.args.timeout)]]
    for i,cmd in enumerate(commands):
     with self.lock:
      if j['status']=='cancelled':return
      j['stage']='正在校验算法框架' if i==0 else '本地模型正在分析；首次启动可能需要构建引擎';self.save(j)
      kw={'start_new_session':True} if os.name!='nt' else {'creationflags':getattr(subprocess,'CREATE_NO_WINDOW',0)}
      p=subprocess.Popen(cmd,cwd=self.project,stdout=log,stderr=subprocess.STDOUT,env=env,**kw);self.processes[jid]=p
     try:rc=p.wait(timeout=self.args.timeout)
     except subprocess.TimeoutExpired:self.kill(p);raise ValueError('分析超时，请查看运行日志。')
     finally:
      with self.lock:self.processes.pop(jid,None)
     if j['status']=='cancelled':return
     if rc!=0:raise ValueError('算法未完成（退出码%d），请展开运行日志定位依赖、模型或解码问题。'%rc)
   status=read_json(out/'run_status.json')
   if status.get('status')!='ok' or any(v.get('status')!='ok' for v in status.get('videos',[])):raise ValueError('算法输出包含失败视频，不能作为成功分析展示。')
   if status.get('validation',{}).get('n_errors',0):raise ValueError('算法输出格式校验失败。')
   events=parse_predictions((out/'predictions.jsonl').read_text(encoding='utf-8-sig'),meta,jid)
   with self.lock:
    if j['status']=='cancelled':return
    j.update(status='complete',stage='分析完成',events=events,error=None,performance=status.get('performance'),provenance={'kind':'live','model_files':source_fingerprint(self.project),'decoder':self.args.decoder,'recorded_at':time.time(),'algorithm_label':algorithm_label(self.project),'solution':getattr(self.args,'solution','participant.solution:Solution'),'solution_info':status.get('solution_info',{})});self.save(j)
  except Exception as e:
   if self.get(jid)['status']!='cancelled':self.update(jid,status='failed',stage='分析未完成',error=str(e))
 def export(self,j):
  meta=j['meta'];region=j.get('region');events=j['events'];hits=sum(in_region(p,region,meta) for p in events) if region else None
  return dict(application_name='乒迹可循',application_full_name='乒迹可循——面向乒乓球爱好者的AI落点分析与训练复盘助手',schema='training-review-v1',video={'id':j['id'],'title':j['title'],'angle':j['angle'],**meta},source=j['source'],provenance=j.get('provenance'),region_normalized=region,statistics={'predicted_landings':len(events),'target_hits':hits,'target_ratio':hits/len(events) if hits is not None and events else None,'denominator':'all_predicted_landings','coordinate_system':'original_image_pixels_not_calibrated_table'},events=events)

class Handler(BaseHTTPRequestHandler):
 protocol_version='HTTP/1.1'
 def log_message(self,fmt,*args):pass
 def json(self,value,status=200):
  data=json.dumps(value,ensure_ascii=False).encode();self.send_response(status);self.send_header('Content-Type','application/json; charset=utf-8');self.send_header('Content-Length',str(len(data)));self.send_header('Cache-Control','no-store');self.end_headers();self.wfile.write(data)
 def body(self,limit=MAX_RESULT):
  try:n=int(self.headers.get('Content-Length','0'))
  except ValueError:raise ValueError('请求长度不正确。')
  if not 0<n<=limit:raise ValueError('请求为空或超过允许大小。')
  b=self.rfile.read(n)
  if len(b)!=n:raise ValueError('请求上传不完整。')
  return b
 def do_POST(self):
  try:
   origin=self.headers.get('Origin')
   if origin and urlparse(origin).netloc!=self.headers.get('Host'):self.json({'error':'仅允许同源请求。'},403);return
   path=urlparse(self.path).path;query=parse_qs(urlparse(self.path).query)
   if path=='/api/uploads':
    try:n=int(self.headers.get('Content-Length','0'))
    except ValueError:raise ValueError('上传大小不正确。')
    if not 0<n<=MAX_UPLOAD:raise ValueError('请选择不超过1GB的视频。')
    angle=query.get('angle',['45度'])[0]
    if angle not in ANGLES:raise ValueError('请选择0度、45度或90度。')
    title=Path(query.get('filename',['video.mp4'])[0].replace('\\','/')).name[:160]
    jid=uuid.uuid4().hex;folder=self.server.app.data/jid;folder.mkdir();file=folder/'video.mp4';remaining=n
    self.connection.settimeout(120)
    with file.open('wb') as f:
     while remaining:
      chunk=self.rfile.read(min(1024*1024,remaining))
      if not chunk:raise ValueError('视频上传不完整。')
      f.write(chunk);remaining-=len(chunk)
    self.json(self.server.app.public(self.server.app.create_upload(file,title,angle,jid)),201);return
   doc=json.loads(self.body().decode('utf-8-sig'));app=self.server.app
   if path=='/api/samples':self.json(app.public(app.create_sample(doc['sample_id'])),201);return
   m=re.fullmatch('/api/jobs/([a-f0-9]{32})/(analyze|cancel|region|import)',path)
   if not m: self.json({'error':'接口不存在。'},404);return
   jid,action=m.groups();j=app.get(jid)
   if action=='analyze':app.start(jid)
   elif action=='cancel':app.cancel(jid)
   elif action=='region':app.update(jid,region=validate_region(doc.get('region')))
   elif action=='import':
    if not j.get('meta') or j['status'] in ['running','queued','inspecting']:raise ValueError('请先等待视频就绪。')
    events=parse_predictions(doc.get('text',''),j['meta'])
    app.update(jid,status='complete',stage='导入结果已载入',events=events,source='imported',error=None,provenance={'kind':'user_imported','filename':str(doc.get('filename',''))[:160],'note':'结果与视频的对应关系由导入者确认'})
   self.json(app.public(j))
  except KeyError as e:self.json({'error':str(e)},404)
  except (ValueError,TypeError,OSError) as e:self.json({'error':str(e)},400)
  except Exception:self.json({'error':'应用处理请求失败，请查看服务端控制台。'},500)
 def file(self,path,content_type=None,download=None):
  if not path.is_file():self.json({'error':'文件不存在。'},404);return
  size=path.stat().st_size;start=0;end=size-1;partial=False;range_value=self.headers.get('Range')
  if range_value:
   m=re.fullmatch(r'bytes=(\d*)-(\d*)',range_value)
   if not m or (not m[1] and not m[2]):self.send_error(416);return
   if m[1]:start=int(m[1]);end=min(int(m[2]),size-1) if m[2] else size-1
   else:start=max(0,size-int(m[2]))
   if start>end or start>=size:self.send_response(416);self.send_header('Content-Range',f'bytes */{size}');self.send_header('Content-Length','0');self.end_headers();return
   partial=True
  self.send_response(206 if partial else 200);self.send_header('Content-Type',content_type or mimetypes.guess_type(path.name)[0] or 'application/octet-stream');self.send_header('Accept-Ranges','bytes');self.send_header('Content-Length',str(end-start+1));self.send_header('X-Content-Type-Options','nosniff')
  if partial:self.send_header('Content-Range',f'bytes {start}-{end}/{size}')
  if download:self.send_header('Content-Disposition',f'attachment; filename="{download}"')
  self.end_headers()
  with path.open('rb') as f:
   f.seek(start);remaining=end-start+1
   while remaining:
    block=f.read(min(256*1024,remaining))
    if not block:break
    self.wfile.write(block);remaining-=len(block)
 def do_GET(self):
  try:
   app=self.server.app;path=unquote(urlparse(self.path).path)
   if path=='/api/config':self.json({'capabilities':app.capability(),'samples':[{k:v for k,v in s.items() if k in ['id','title','angle','meta','result_source']} for s in app.samples]});return
   if path=='/api/jobs':self.json([app.public(j) for j in sorted(list(app.jobs.values()),key=lambda j:j['created_at'],reverse=True)][:30]);return
   m=re.fullmatch(r'/api/jobs/([a-f0-9]{32})(?:/(logs|export.json|export.csv))?',path)
   if m:
    j=app.get(m[1]);action=m[2]
    if action=='logs':
     lines=[]
     for p in [app.data/j['id']/'execution.log',app.data/j['id']/'output/run.log']:
      if p.exists():
       with p.open('rb') as f:f.seek(max(0,p.stat().st_size-12000));lines.append(f.read().decode('utf-8','replace'))
     self.json({'text':'\n'.join(lines) or '暂无运行日志。'});return
    if action in ['export.json','export.csv']:
     if not j.get('meta') or j['status']!='complete':raise ValueError('请先完成分析或载入结果。')
     data=app.export(j)
     if action.endswith('json'):self.json(data);return
     f=io.StringIO();writer=csv.writer(f);writer.writerow(['frame_id','time_sec','x_original_px','y_original_px','inside_target','source'])
     for e in j['events']:writer.writerow([e['frame_id'],round(e['time'],4),e['x'],e['y'],in_region(e,j.get('region'),j['meta']) if j.get('region') else '',j['source']])
     content=f.getvalue().encode('utf-8-sig');self.send_response(200);self.send_header('Content-Type','text/csv; charset=utf-8');self.send_header('Content-Disposition','attachment; filename="landing-results.csv"');self.send_header('Content-Length',str(len(content)));self.end_headers();self.wfile.write(content);return
    self.json(app.public(j));return
   m=re.fullmatch('/media/([a-f0-9]{32})',path)
   if m:self.file(Path(app.get(m[1])['local_path']),'video/mp4');return
   relative='index.html' if path=='/' else path.lstrip('/');file=(ROOT/'web'/relative).resolve()
   if not file.is_relative_to((ROOT/'web').resolve()):self.json({'error':'路径不允许。'},403);return
   self.file(file)
  except KeyError:self.json({'error':'任务不存在。'},404)
  except (ValueError,OSError) as e:self.json({'error':str(e)},400)
  except (BrokenPipeError,ConnectionResetError):pass

class Server(ThreadingHTTPServer):
 daemon_threads=True
 def handle_error(self,request,client_address):pass

def main():
 p=argparse.ArgumentParser();p.add_argument('--host',default='127.0.0.1');p.add_argument('--port',type=int,default=8765);p.add_argument('--data',default=str(ROOT/'runtime'));p.add_argument('--project',default=os.environ.get('PINGPONG_PROJECT',str(ROOT/'algorithm/pingpang') if (ROOT/'algorithm/pingpang/run.py').exists() else ''));p.add_argument('--algorithm-python',default=os.environ.get('PINGPONG_PYTHON',''));p.add_argument('--solution',default='participant.solution:Solution');p.add_argument('--decoder',choices=['gpu','cpu'],default='gpu');p.add_argument('--timeout',type=int,default=7200);args=p.parse_args()
 app=App(args);server=Server((args.host,args.port),Handler);server.app=app;print(f'Local: http://{args.host}:{args.port}',flush=True)
 try:server.serve_forever()
 except KeyboardInterrupt:pass
 finally:
  for proc in list(app.processes.values()):app.kill(proc)
  server.server_close();app.workers.shutdown(wait=False,cancel_futures=True)
if __name__=='__main__':main()
