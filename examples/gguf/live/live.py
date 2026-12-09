"""Local CPU Pixel proposals with greedy Huihui verification in a 131072-token context."""
import argparse
import codecs
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from time import perf_counter

HERE = Path(__file__).resolve().parent


class Huihui:
    def __init__(self, runtime, model, kv, native, work_dir):
        tmp = work_dir / 'tmp'
        cuda_cache = work_dir / 'cuda-cache'
        tmp.mkdir(parents=True, exist_ok=True)
        cuda_cache.mkdir(parents=True, exist_ok=True)
        self.log = tempfile.TemporaryFile(dir=tmp)
        env = dict(os.environ, TEMP=str(tmp), TMP=str(tmp), CUDA_CACHE_PATH=str(cuda_cache))
        self.child = subprocess.Popen([str(native), str(runtime), str(model), kv],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log, env=env,
            creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        try:
            if self.receive() != ['READY','131072']:
                raise RuntimeError('Unexpected target handshake')
        except BaseException:
            self.close()
            raise

    def receive(self):
        line = self.child.stdout.readline()
        if not line:
            self.log.seek(max(0,self.log.seek(0,2)-1800))
            raise RuntimeError(self.log.read().decode('utf-8','replace'))
        return line.decode('ascii').split()

    def request(self, line):
        self.child.stdin.write(line.encode('ascii')+b'\n')
        self.child.stdin.flush()
        return self.receive()

    def tokens(self, text, *, bos=False, special=False):
        out = self.request(f'TOK {int(bos)} {int(special)} '+text.encode().hex())
        if out[0]!='TOK': raise RuntimeError('Unexpected tokenization result')
        return list(map(int,out[1:]))

    def candidates(self, text, limit):
        rows = self.request('CAND 0 0 '+text.encode().hex())
        pairs = [self.token_piece(s) for s in rows[1:]]
        if rows[0]!='TOK' or b''.join(raw for _,raw in pairs)!=text.encode():
            return []
        return [i for i,_ in pairs[:limit]]

    @staticmethod
    def token_piece(item):
        token, raw = item.split('@')
        return int(token), bytes.fromhex(raw)

    def close(self):
        try:
            if self.child.poll() is None:
                self.child.stdin.write(b'QUIT\n')
                self.child.stdin.flush()
                self.child.wait(timeout=6)
        except (OSError, subprocess.TimeoutExpired):
            self.child.kill()
            self.child.wait()
        finally:
            self.child.stdin.close()
            self.child.stdout.close()
            self.log.close()


def input_ids(target, prompt, chat):
    if chat:
        # Parse only our own Gemma role markers as special tokens.
        return (target.tokens('<|turn>user\n',bos=True,special=True)+target.tokens(prompt)+
                target.tokens('<turn|>\n<|turn>model\n',special=True))
    return target.tokens(prompt,bos=True)


def generate(target, engine, prompt, ids, mode, args):
    if len(ids)+args.max_new>131072:
        raise ValueError(f'{len(ids)} prompt IDs plus {args.max_new} requested output IDs exceed available context')
    start=perf_counter()
    begun=target.request('BEGIN '+str(args.max_new)+' '+' '.join(map(str,ids)))
    if begun!=['BEGUN',str(len(ids))]: raise RuntimeError('Failed to prefill target')
    ready=perf_counter()
    utf8=codecs.getincrementaldecoder('utf-8')('replace')
    suffix=prompt[-args.pixel_context:]
    chunks=[]; output=[]; rounds=[]
    while len(output)<args.max_new:
        limit=min(args.draft_ids,args.max_new-len(output)-1)
        draft=[]; pixel_s=0.; guess=''; called=False
        partial=bool(utf8.getstate()[0])
        if mode!='off' and limit and suffix and not partial:
            before=perf_counter()
            guess=engine.complete(suffix,max_chars=args.draft_chars)
            called=True
            if guess: draft=target.candidates(guess,limit)
            pixel_s=perf_counter()-before
        before=perf_counter()
        response=target.request('STEP '+str(int(mode=='strict'))+' '+' '.join(map(str,draft)))
        verify_s=perf_counter()-before
        if response[0]!='IDS': raise RuntimeError('Target returned an invalid response')
        staged,accepted,eos,changed,pos=map(int,response[1:6])
        pieces=[target.token_piece(x) for x in response[6:]]
        actual=[t for t,_ in pieces]
        if not (actual and staged==len(draft) and accepted==len(actual)-1 and actual[:-1]==draft[:accepted]):
            raise RuntimeError('Inconsistent verification result')
        output.extend(actual)
        if pos!=len(ids)-1+len(output): raise RuntimeError('Unexpected target position')
        text=utf8.decode(b''.join(raw for _,raw in pieces),final=False)
        chunks.append(text)
        suffix=(suffix+text)[-args.pixel_context:]
        rounds.append(dict(pixel_called=called,partial_utf8=partial,proposed=draft,accepted=accepted,
                           target_ids=actual,pixel_seconds=pixel_s,verify_seconds=verify_s,strict_changed=changed))
        if args.stream and text: print(text,end='',flush=True)
        if eos: break
    tail=utf8.decode(b'',final=True)
    chunks.append(tail)
    if args.stream: print(tail,flush=True)
    end=perf_counter()
    return dict(mode=mode,input_tokens=len(ids),input_id_sha256=hashlib.sha256(
        json.dumps(ids,separators=(',',':')).encode()).hexdigest(),output_ids=output,
        text=''.join(chunks),eos=bool(eos),prefill_seconds=ready-start,decode_seconds=end-ready,
        emitted_ids_per_second=len(output)/(end-ready),proposed=sum(len(x['proposed']) for x in rounds),
        accepted=sum(x['accepted'] for x in rounds),pixel_calls=sum(x['pixel_called'] for x in rounds),rounds=rounds)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    src=ap.add_mutually_exclusive_group(required=True)
    src.add_argument('--prompt')
    src.add_argument('--prompt-file',type=Path,help='UTF-8 text file')
    src.add_argument('text',nargs='?',help='Prompt text as a positional argument')
    ap.add_argument('--chat',action='store_true',help='Gemma one-turn text chat. Default: continue prose.')
    ap.add_argument('--draft',choices=['off','packed','strict','compare'],default='packed',
                    help='compare uses identical prompt IDs with off, packed, then strict')
    ap.add_argument('--max-new',type=int,default=48)
    ap.add_argument('--draft-ids',type=int,default=3)
    ap.add_argument('--draft-chars',type=int,default=4)
    ap.add_argument('--pixel-context',type=int,default=192,help='Trailing Unicode characters passed to live Pixel')
    ap.add_argument('--threads',type=int,default=2)
    ap.add_argument('--kv',choices=['q4_0','q8_0'],default='q4_0')
    ap.add_argument('--model-root',type=Path,default=os.environ.get('PIXEL_GGUF_ROOT'),
                    help='Directory containing models/ and llama-b13077-cu135/')
    ap.add_argument('--model',type=Path,help='Override GGUF model file')
    ap.add_argument('--runtime',type=Path,help='Override b13077 CUDA DLL directory')
    ap.add_argument('--work-dir',type=Path,default=os.environ.get('PIXEL_LIVE_WORK_DIR'),
                    help='Local scratch directory for host I/O and CUDA cache')
    ap.add_argument('--native',type=Path,default=HERE/'live-target.exe',help='Compiled Windows helper executable')
    ap.add_argument('--bundle',type=Path,default=os.environ.get('PIXEL_PROSE_BUNDLE'))
    ap.add_argument('--pixel-src',type=Path)
    ap.add_argument('--report',type=Path,help='Write a new local JSON with per-round candidate and verification IDs')
    ap.add_argument('--stream',action='store_true',help='Print committed tokens as they arrive (one mode only)')
    args=ap.parse_args()
    if not (1<=args.max_new<=131072 and 1<=args.draft_ids<=16 and 1<=args.draft_chars<=64 and
            1<=args.pixel_context<=8192 and 1<=args.threads<=64):
        ap.error('Invalid output budget or Pixel request size')
    if args.report and args.report.exists(): ap.error('Report path already exists')
    if args.stream and args.draft=='compare': ap.error('Streaming requires one mode')
    if args.model_root:
        args.model = args.model or args.model_root/'models/Huihui-gemma-4-E4B-it-qat-q4_0-unquantized-abliterated-Q4_K.gguf'
        args.runtime = args.runtime or args.model_root/'llama-b13077-cu135'
    if not args.model or not args.runtime: ap.error('Specify --model-root or both --model and --runtime')
    default_cache = args.model_root/'live-cache' if args.model_root else Path(tempfile.gettempdir())/'pixel-huihui-live'
    work_dir = (args.work_dir or default_cache).resolve()
    host_tmp = work_dir/'tmp'
    host_tmp.mkdir(parents=True, exist_ok=True)
    os.environ.update(TMP=str(host_tmp), TEMP=str(host_tmp))
    os.environ.setdefault('HF_HOME', str(host_tmp/'hf'))
    os.environ.setdefault('TORCH_HOME', str(host_tmp/'torch'))
    prompt=args.prompt_file.read_text(encoding='utf-8-sig') if args.prompt_file else args.prompt or args.text
    if not prompt: ap.error('Prompt is empty')
    engine=None
    if args.draft!='off':
        if args.pixel_src: sys.path.insert(0,str(args.pixel_src))
        import torch
        from pixel.engine import PixelEngine
        torch.set_num_threads(args.threads)
        engine=PixelEngine(args.bundle,device='cpu')
    target=Huihui(args.runtime,args.model,args.kv,args.native,work_dir)
    try:
        ids=input_ids(target,prompt,args.chat)
        modes=['off','packed','strict'] if args.draft=='compare' else [args.draft]
        runs=[generate(target,engine,prompt,ids,mode,args) for mode in modes]
    finally:
        target.close()
    report=dict(context=131072,kv=args.kv,chat=args.chat,runs=runs)
    if args.draft=='compare':
        report['output_equal_to_off']={r['mode']:r['output_ids']==runs[0]['output_ids'] for r in runs}
    if args.report:
        with args.report.open('x',encoding='utf-8') as out: json.dump(report,out,ensure_ascii=False,indent=2)
    if not args.stream: print(runs[-1]['text'])
    for r in runs:
        print(f"{r['mode']}: {len(r['output_ids'])} IDs, {r['emitted_ids_per_second']:.2f} IDs/s, "
              f"{r['accepted']}/{r['proposed']} proposals accepted",file=sys.stderr)

if __name__=='__main__':
    main()
