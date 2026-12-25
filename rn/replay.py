import json,sys,subprocess,time,urllib.request,tempfile,os,re
import mtasks
srv,model,seed,n=sys.argv[1],sys.argv[2],sys.argv[3],int(sys.argv[4]); J=json.load(open(os.path.dirname(os.path.abspath(__file__))+'/req.json'))[seed]
p=subprocess.Popen([srv,'-m',model,'--port','8099','-c','32768','-np','1','--jinja','--no-webui','--reasoning-format','deepseek'],stdout=open('srv.log','w'),stderr=subprocess.STDOUT)
while True:
    try: urllib.request.urlopen('http://127.0.0.1:8099/health',timeout=5); break
    except OSError: time.sleep(1)
d=tempfile.mkdtemp()+'/project'; os.makedirs(d); mtasks.make('sum',d,int(seed[3:5])); want=open(d+'.sum').read().strip()
SAME=[J['call'][0],json.loads(J['call'][1])]
for arm in J['arms']:
    for k in range(n):
        body=dict(messages=J['arms'][arm],tools=J['tools'],temperature=.7,top_p=.8,top_k=20,min_p=0.0,presence_penalty=1.5,seed=100+k,max_tokens=700,chat_template_kwargs={'enable_thinking':False}); t=time.time()
        r=json.load(urllib.request.urlopen(urllib.request.Request('http://127.0.0.1:8099/v1/chat/completions',json.dumps(body).encode(),{'Content-Type':'application/json'}),timeout=3000)); m=r['choices'][0]['message']; c=[(x['function']['name'],x['function']['arguments']) for x in m.get('tool_calls') or []]
        kind='by hand'; right=None
        if c:
            kind=c[0][0]
            if kind=='shell':
                try: o=subprocess.run(json.loads(c[0][1])['command'],shell=True,cwd=d,capture_output=True,text=True,timeout=30); right=want in o.stdout.replace(',','')
                except Exception as e: right=False
        same=any([a,json.loads(b)]==SAME for a,b in c if b.startswith('{') and b.endswith('}')); print('ROW',json.dumps(dict(same=same,seed=seed,arm=arm,k=k,kind=kind,right=right,finish=r['choices'][0]['finish_reason'],prompt=r['usage']['prompt_tokens'],out=r['usage']['completion_tokens'],s=round(time.time()-t),text=(m.get('content') or '')[:160],call=str(c)[:260])),flush=True)
p.kill()
