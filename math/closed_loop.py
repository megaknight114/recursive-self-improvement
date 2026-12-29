"""SFT-only self-questioning, followed by converged pooled-data SFT.

Resume uses immutable collected round data and saved optimizer/controller state.
All stopping decisions use fitting data only. Test scores never control training.
"""
import argparse
import copy
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import random
import time

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import numpy as np
import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig
from mechanism import SOLVER, Convergence, answer, data_hash, empirical_prefix_bound, key, proposal_prompt, question


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2))
    tmp.replace(path)


def save_torch(path, obj):
    path = Path(path)
    tmp = path.with_suffix(path.suffix+'.tmp')
    torch.save(obj, tmp)
    tmp.replace(path)


def state_hash(state):
    h = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        h.update(name.encode())
        h.update(tensor.contiguous().numpy().tobytes())
    return h.hexdigest()


class Run:
    def __init__(self, args):
        self.args, self.root = args, Path(args.output)
        exists = self.root.exists()
        if exists and not args.resume:
            raise RuntimeError('Output exists: use --resume or a new output directory')
        self.root.mkdir(parents=True, exist_ok=True)
        self.start = time.time()
        self.total_updates, self.total_tokens = 0, 0
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
        torch.use_deterministic_algorithms(True)
        torch.set_num_threads(8)
        torch.backends.cuda.matmul.allow_tf32 = False
        for name in ['closed_loop.py', 'mechanism.py']:
            src = Path(__file__).with_name(name).read_bytes()
            dst = self.root / name
            if exists and dst.exists() and dst.read_bytes() != src:
                raise RuntimeError(f'Changed source on resume: {name}')
            dst.write_bytes(src)
        cfg = {k:v for k,v in vars(args).items() if k not in ['resume', 'max_epochs']}
        if exists and json.loads((self.root/'config.json').read_text()) != cfg:
            raise RuntimeError('Scientific configuration differs on resume')
        write_json(self.root/'config.json', cfg)
        self.tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
        self.tokenizer.padding_side = 'left'
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        base = AutoModelForCausalLM.from_pretrained(args.model, revision=args.revision,
            torch_dtype=torch.bfloat16, attn_implementation='sdpa', device_map='cuda')
        self.model = get_peft_model(base, LoraConfig(r=args.rank, lora_alpha=2*args.rank,
            lora_dropout=0., target_modules='all-linear', task_type='CAUSAL_LM', bias='none'))
        self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
        self.model.enable_input_require_grads()
        initial_path = self.root/'initial_adapter.pt'
        self.initial = torch.load(initial_path, map_location='cpu', weights_only=True) if exists else self.state()
        if not exists:
            save_torch(initial_path, self.initial)
        self.load(self.initial)
        write_json(self.root/'environment.json', {
            'packages':{n:importlib.metadata.version(n) for n in ['torch','transformers','peft','accelerate']},
            'gpu':torch.cuda.get_device_name(), 'trainable':sum(p.numel() for p in self.model.parameters() if p.requires_grad),
            'initial_sha256':state_hash(self.initial), 'resume':exists,
        })
        rng = random.Random(args.eval_seed)
        pairs, qs = set(), []
        while len(qs) < args.eval_size:
            a,b = rng.randint(100,999),rng.randint(100,999)
            pair = tuple(sorted((a,b)))
            if pair in pairs:
                continue
            pairs.add(pair)
            h,t,u = b//100*100, b//10%10*10, b%10
            qs.append(dict(a=a,b=b,answer=a*b,prompt=SOLVER+f'Calculate {a} × {b}.',
                reference=f'<think>{a} × {b} = {a} × ({h} + {t} + {u}) = {a*h} + {a*t} + {a*u} = {a*b}.</think> <answer>{a*b}</answer>'))
        self.probes, self.heldout = qs, pairs
        write_json(self.root/'heldout_probes.json', qs)
        self.log('loaded', initial_hash=state_hash(self.initial))

    def log(self,event,**kw):
        row = dict(event=event,seconds=round(time.time()-self.start,3),**kw)
        print(json.dumps(row),flush=True)
        with (self.root/'events.jsonl').open('a') as f:
            f.write(json.dumps(row)+'\n')

    def state(self):
        return {k:v.detach().cpu().clone() for k,v in get_peft_model_state_dict(self.model).items()}

    def load(self,state):
        set_peft_model_state_dict(self.model,state)

    def optimizer(self):
        return torch.optim.AdamW([p for p in self.model.parameters() if p.requires_grad],lr=self.args.lr,weight_decay=.01)

    def prompt_ids(self,prompt):
        ids = self.tokenizer.apply_chat_template([dict(role='user',content=prompt)],add_generation_prompt=True,tokenize=True)
        if len(ids)>512:
            raise ValueError('Prompt exceeds predeclared 512-token budget')
        return ids

    @torch.no_grad()
    def generate(self,prompts,sampled=True,max_tokens=None):
        self.model.eval()
        self.model.config.use_cache=True
        results=[]
        for begin in range(0,len(prompts),self.args.gen_batch):
            ps=prompts[begin:begin+self.args.gen_batch]
            ids=[self.prompt_ids(p) for p in ps]
            batch=self.tokenizer.pad({'input_ids':ids},padding=True,return_tensors='pt').to('cuda')
            options=dict(do_sample=sampled,max_new_tokens=max_tokens or self.args.max_tokens,
                         pad_token_id=self.tokenizer.pad_token_id,eos_token_id=self.tokenizer.eos_token_id,
                         repetition_penalty=1.,use_cache=True)
            if sampled:options.update(temperature=1.,top_p=1.,top_k=0)
            seqs=self.model.generate(**batch,generation_config=GenerationConfig(**options))[:,batch['input_ids'].shape[1]:].cpu().tolist()
            for p,pid,seq in zip(ps,ids,seqs):
                truncated=self.tokenizer.eos_token_id not in seq
                if not truncated:seq=seq[:seq.index(self.tokenizer.eos_token_id)+1]
                results.append(dict(prompt=p,prompt_ids=pid,response_ids=seq,
                                    text=self.tokenizer.decode(seq,skip_special_tokens=True),truncated=truncated))
        return results

    def token_losses(self,records):
        lengths=[len(r['prompt_ids'])+len(r['response_ids']) for r in records]
        ids=torch.full((len(records),max(lengths)),self.tokenizer.pad_token_id,device='cuda',dtype=torch.long)
        mask=torch.zeros_like(ids)
        for i,(r,n) in enumerate(zip(records,lengths)):
            ids[i,:n]=torch.tensor(r['prompt_ids']+r['response_ids'],device='cuda')
            mask[i,:n]=1
        outputs=self.model(input_ids=ids,attention_mask=mask,use_cache=False)
        losses,correct=[],[]
        for i,r in enumerate(records):
            start=len(r['prompt_ids'])-1
            end=start+len(r['response_ids'])
            logits=outputs.logits[i,start:end].float()
            target=ids[i,start+1:end+1]
            losses.append(F.cross_entropy(logits,target,reduction='none'))
            correct.append((logits.detach().argmax(-1)==target).sum().item())
        return losses,correct

    @torch.no_grad()
    def measure(self,records):
        self.model.eval()
        self.model.config.use_cache=False
        sums,counts,correct=[],[],[]
        for i in range(0,len(records),self.args.microbatch):
            ls,cs=self.token_losses(records[i:i+self.args.microbatch])
            sums.extend(float(x.sum()) for x in ls)
            counts.extend(x.numel() for x in ls)
            correct.extend(cs)
        if not counts:return dict(nll=None,token_accuracy=None,records=0,tokens=0,per_record=[],record_tokens=[])
        return dict(nll=sum(sums)/sum(counts),token_accuracy=sum(correct)/sum(counts),
                    records=len(records),tokens=sum(counts),per_record=[s/n for s,n in zip(sums,counts)],
                    record_tokens=counts)

    def update(self,records,optim):
        self.model.train()
        self.model.config.use_cache=False
        optim.zero_grad(set_to_none=True)
        nt=sum(len(r['response_ids']) for r in records)
        value=0.
        for i in range(0,len(records),self.args.microbatch):
            losses,_=self.token_losses(records[i:i+self.args.microbatch])
            loss=sum(x.sum() for x in losses)/nt
            loss.backward()
            value+=float(loss.detach())
        norm=torch.nn.utils.clip_grad_norm_(self.model.parameters(),1.)
        if not math.isfinite(float(norm)):raise RuntimeError('Nonfinite gradient')
        optim.step()
        self.total_updates+=1
        self.total_tokens+=nt
        return value

    def fit(self,records,name,seed,exposure_checkpoint=None):
        directory=self.root/'fits'/name
        directory.mkdir(parents=True,exist_ok=True)
        done=directory/'complete.json'
        checkpoint=directory/'latest.pt'
        if done.exists():
            self.load(torch.load(directory/'final_adapter.pt',map_location='cpu',weights_only=True))
            result=json.loads(done.read_text())
            assert result['data_hash']==data_hash(records)
            self.total_tokens=result['total_tokens']
            self.total_updates=result['total_updates']
            return result
        optim=self.optimizer()
        bound=empirical_prefix_bound(records)
        write_json(directory/'empirical_bound.json',bound)
        ctrl=Convergence(min_epochs=self.args.min_epochs,patience=self.args.patience,
                         target_nll=self.args.target_nll,target_accuracy=self.args.target_token_accuracy)
        epoch,start_updates,start_tokens=0,self.total_updates,self.total_tokens
        match_saved=False
        if checkpoint.exists():
            ck=torch.load(checkpoint,map_location='cpu',weights_only=False)
            assert ck['data_hash']==data_hash(records)
            self.load(ck['adapter'])
            optim.load_state_dict(ck['optimizer'])
            ctrl=Convergence(**ck['controller'])
            epoch,start_updates,start_tokens=ck['epoch'],ck['start_updates'],ck['start_tokens']
            self.total_updates,self.total_tokens=ck['total_updates'],ck['total_tokens']
            match_saved=ck['match_saved']
            self.log('fit_resumed',name=name,epoch=epoch)
        else:
            measured=self.measure(records)
            write_json(directory/'initial.json',measured)
        history_file=directory/'history.json'
        history=json.loads(history_file.read_text()) if history_file.exists() else []
        history=[h for h in history if h['epoch']<=epoch]
        decision='epoch_cap'
        while epoch < self.args.max_epochs:
            epoch+=1
            order=list(range(len(records)))
            random.Random(seed+epoch).shuffle(order)
            for start in range(0,len(order),self.args.train_batch):
                self.update([records[i] for i in order[start:start+self.args.train_batch]],optim)
            if epoch%2!=0:continue
            measured=self.measure(records)
            decision=ctrl.observe(epoch,measured['nll'],measured['token_accuracy'])
            row=dict(epoch=epoch,nll=measured['nll'],token_accuracy=measured['token_accuracy'],
                     lr=optim.param_groups[0]['lr'],updates=self.total_updates-start_updates,
                     response_tokens=self.total_tokens-start_tokens,decision=decision)
            history.append(row)
            self.log('fit_check',name=name,**row)
            write_json(history_file,history)
            if decision in ['reduce_lr','confirm_at_lower_lr']:
                for group in optim.param_groups:group['lr']*=.2
            if exposure_checkpoint and not match_saved and self.total_tokens-start_tokens>=exposure_checkpoint:
                save_torch(directory/'exposure_matched_adapter.pt',self.state())
                write_json(directory/'exposure_matched.json',row)
                match_saved=True
            save_torch(checkpoint,dict(adapter=self.state(),optimizer=optim.state_dict(),controller=ctrl.state(),
                epoch=epoch,start_updates=start_updates,start_tokens=start_tokens,total_updates=self.total_updates,
                total_tokens=self.total_tokens,data_hash=data_hash(records),match_saved=match_saved))
            if decision in ['fit_confirmed','plateau_confirmed']:break
        result=dict(name=name,epochs=epoch,criterion=decision,converged=decision in ['fit_confirmed','plateau_confirmed'],
                    data_hash=data_hash(records),records=len(records),nll=measured['nll'],
                    token_accuracy=measured['token_accuracy'],updates=self.total_updates-start_updates,
                    response_tokens=self.total_tokens-start_tokens,total_updates=self.total_updates,total_tokens=self.total_tokens)
        result.update(empirical_bound=bound,nll_excess_above_unrestricted_bound=measured['nll']-bound['nll_lower_bound'])
        if result['nll_excess_above_unrestricted_bound'] < -1e-4:
            raise RuntimeError('Measured loss below the data-only entropy bound; investigate loss/masking')
        write_json(directory/'status.json',result)
        if not result['converged']:
            raise RuntimeError(f'{name}: epoch cap hit without convergence; extend --max-epochs and resume')
        save_torch(directory/'final_adapter.pt',self.state())
        write_json(done,result)
        self.log('fit_finished',**result)
        return result

    def collect(self,round_id,previous):
        path=self.root/'data'/f'round_{round_id:03d}.json'
        if path.exists():return json.loads(path.read_text())
        torch.manual_seed(self.args.seed+round_id*1009)
        torch.cuda.manual_seed_all(self.args.seed+round_id*1009)
        pp=proposal_prompt(previous)
        proposals,accepted,seen=[],[],set()
        for attempt in range(12):
            if len(accepted)>=self.args.questions:break
            candidates=self.generate([pp]*(self.args.questions-len(accepted)),max_tokens=96)
            for cand in candidates:
                q=question(cand['text'])
                status='invalid'
                if q and key(q) in self.heldout:status='heldout_collision'
                elif q and key(q) in seen and not self.args.allow_duplicate_questions:status='duplicate_in_round'
                elif q:
                    status='accepted_duplicate' if key(q) in seen else 'accepted'
                    seen.add(key(q))
                    q['question_id']=f'{round_id}-{len(accepted)}'
                    accepted.append(q)
                proposals.append(dict(**cand,parse=q,status=status))
        if len(accepted)!=self.args.questions:
            write_json(path.with_name(path.stem+'_failed_proposals.json'),proposals)
            raise RuntimeError('Could not collect enough valid model proposals; no template fallback')
        sols=self.generate([q['prompt'] for q in accepted for _ in range(self.args.samples)])
        selected,feedback=[],[]
        for i,q in enumerate(accepted):
            group=sols[i*self.args.samples:(i+1)*self.args.samples]
            for j,s in enumerate(group):
                s.update(id=f'{round_id}-{i}-{j}',round=round_id,question_id=q['question_id'],a=q['a'],b=q['b'],
                         correct=answer(s['text'])==q['answer'],expected_answer=q['answer'])
                s['adopted']=s['correct'] and not s['truncated']
                if s['adopted']:selected.append(s)
            feedback.append(dict(a=q['a'],b=q['b'],correct=sum(s['correct'] for s in group),attempts=len(group)))
        result=dict(round=round_id,proposal_prompt=pp,proposals=proposals,questions=accepted,
                    solutions=sols,selected=selected,feedback=feedback)
        write_json(path,result)
        self.log('collected',round=round_id,questions=len(accepted),selected=len(selected),attempts=len(sols),
                 success_rate=sum(s['correct'] for s in sols)/len(sols),proposal_attempts=len(proposals))
        return result

    def evaluation(self,name,full=False):
        path=self.root/'eval'/f'{name}.json'
        if path.exists():return json.loads(path.read_text())
        qs=self.probes if full else self.probes[:self.args.panel_size]
        outs=self.generate([q['prompt'] for q in qs],sampled=False)
        good=[answer(o['text'])==q['answer'] for q,o in zip(qs,outs)]
        strict=[answer(o['text'],strict=True)==q['answer'] for q,o in zip(qs,outs)]
        refs=[dict(prompt_ids=self.prompt_ids(q['prompt']),response_ids=self.tokenizer.encode(q['reference'],add_special_tokens=False)) for q in qs]
        ref=self.measure(refs)
        result=dict(name=name,n=len(qs),accuracy=float(np.mean(good)),strict_accuracy=float(np.mean(strict)),
                    correct=good,strict_correct=strict,error_std=float(np.std([1-int(x) for x in good])),
                    valid_fraction=float(np.mean([answer(o['text']) is not None for o in outs])),
                    truncated_fraction=float(np.mean([o['truncated'] for o in outs])),
                    mean_tokens=float(np.mean([len(o['response_ids']) for o in outs])),
                    reference_nll_mean=float(np.mean(ref['per_record'])),reference_nll_std=float(np.std(ref['per_record'])),
                    reference_nll=ref['per_record'],total_updates=self.total_updates,total_tokens=self.total_tokens,
                    outputs=outs)
        write_json(path,result)
        self.log('evaluation',**{k:v for k,v in result.items() if k not in ['outputs','reference_nll','correct','strict_correct']})
        return result

    def retention(self,name,records):
        path=self.root/'retention'/f'{name}.json'
        if path.exists():return
        allstats=self.measure(records)
        per={}
        for r,loss,n in zip(records,allstats['per_record'],allstats['record_tokens']):
            s=per.setdefault(str(r['round']),dict(loss_sum=0.,tokens=0,records=0))
            s['loss_sum']+=loss*n;s['tokens']+=n;s['records']+=1
        for s in per.values():s['nll']=s['loss_sum']/s['tokens']
        write_json(path,dict(name=name,all=allstats,by_round=per))

    def run(self):
        if self.args.reuse_initial_eval_from and not (self.root/'eval'/'initial.json').exists():
            parent=Path(self.args.reuse_initial_eval_from)
            old_cfg=json.loads((parent/'config.json').read_text())
            for name in ['model','revision','seed','rank','eval_seed','eval_size','gen_batch','max_tokens','microbatch']:
                assert old_cfg[name]==getattr(self.args,name), f'Initial evaluation mismatch: {name}'
            assert json.loads((parent/'heldout_probes.json').read_text())==self.probes
            old_initial=torch.load(parent/'initial_adapter.pt',map_location='cpu',weights_only=True)
            assert state_hash(old_initial)==state_hash(self.initial)
            initial_eval=json.loads((parent/'eval'/'initial.json').read_text())
            assert initial_eval['n']==self.args.eval_size and initial_eval['total_updates']==0
            write_json(self.root/'eval'/'initial.json',initial_eval)
            write_json(self.root/'initial_evaluation_reuse.json',dict(source=str(parent.resolve()),
                       initial_hash=state_hash(self.initial),verified_identical_probes_and_generation_settings=True))
            self.log('initial_evaluation_reused',accuracy=initial_eval['accuracy'],n=initial_eval['n'])
        self.evaluation('initial',full=True)
        records,previous,fits=[],[],[]
        for rd in range(1,self.args.rounds+1):
            data=self.collect(rd,previous)
            previous=data['feedback']
            current=data['selected']
            records.extend(current)
            if current:
                fits.append(self.fit(current,f'online_{rd:03d}',self.args.seed+rd*100003))
            else:
                self.log('empty_round',round=rd)
            self.retention(f'online_{rd:03d}',records)
            if rd%self.args.eval_every==0:
                self.evaluation(f'online_{rd:03d}')
            write_json(self.root/'progress.json',dict(phase='online',round=rd,adopted_records=len(records),
                updates=self.total_updates,response_tokens=self.total_tokens,fits=fits))
        online_tokens,online_updates=self.total_tokens,self.total_updates
        save_torch(self.root/'online_final_adapter.pt',self.state())
        online=self.evaluation('online_final',full=True)
        write_json(self.root/'adopted_data.json',records)
        if not records:raise RuntimeError('Loop produced no adopted demonstrations')
        self.load(self.initial)
        reset_hash=state_hash(self.state())
        assert reset_hash==state_hash(self.initial)
        self.total_updates,self.total_tokens=0,0
        write_json(self.root/'comparison_identity.json',dict(initial_hash=reset_hash,online_data_hash=data_hash(records),
            pooled_data_hash=data_hash(records),adopted_records=len(records),raw_attempts=self.args.rounds*self.args.questions*self.args.samples,
            primary_comparison='same adopted data and initial parameters; endpoints fitted independently'))
        joint=self.fit(records,'pooled',self.args.seed+987654,exposure_checkpoint=online_tokens)
        self.retention('pooled_final',records)
        pooled=self.evaluation('pooled_final',full=True)
        matched=self.root/'fits'/'pooled'/'exposure_matched_adapter.pt'
        if matched.exists():
            self.load(torch.load(matched,map_location='cpu',weights_only=True))
            match_info=json.loads(matched.with_name('exposure_matched.json').read_text())
            self.total_updates,self.total_tokens=match_info['updates'],match_info['response_tokens']
            self.evaluation('pooled_exposure_matched',full=True)
        write_json(self.root/'complete.json',dict(online_accuracy=online['accuracy'],pooled_accuracy=pooled['accuracy'],
            accuracy_gap_pp=100*(pooled['accuracy']-online['accuracy']),rounds=self.args.rounds,
            online_updates=online_updates,online_tokens=online_tokens,online_fits=fits,pooled_fit=joint,
            seconds_this_process=time.time()-self.start,adopted_records=len(records),
            skipped_rounds=self.args.rounds-len(fits)))
        self.log('complete',accuracy_gap_pp=100*(pooled['accuracy']-online['accuracy']))


def parse_args():
    p=argparse.ArgumentParser()
    p.add_argument('--model',default='Qwen/Qwen2.5-3B-Instruct')
    p.add_argument('--revision',default='aa8e72537993ba99e69dfaafa59ed015b17504d1')
    p.add_argument('--output',required=True)
    p.add_argument('--resume',action='store_true')
    p.add_argument('--allow-duplicate-questions',action='store_true')
    p.add_argument('--reuse-initial-eval-from')
    p.add_argument('--seed',type=int,default=11)
    p.add_argument('--eval-seed',type=int,default=20261105)
    p.add_argument('--rounds',type=int,default=20)
    p.add_argument('--questions',type=int,default=8)
    p.add_argument('--samples',type=int,default=4)
    p.add_argument('--rank',type=int,default=16)
    p.add_argument('--lr',type=float,default=1e-4)
    p.add_argument('--max-tokens',type=int,default=1024)
    p.add_argument('--gen-batch',type=int,default=64)
    p.add_argument('--microbatch',type=int,default=2)
    p.add_argument('--train-batch',type=int,default=16)
    p.add_argument('--eval-size',type=int,default=512)
    p.add_argument('--panel-size',type=int,default=128)
    p.add_argument('--eval-every',type=int,default=2)
    p.add_argument('--min-epochs',type=int,default=8)
    p.add_argument('--max-epochs',type=int,default=200)
    p.add_argument('--target-nll',type=float,default=.02)
    p.add_argument('--target-token-accuracy',type=float,default=.995)
    p.add_argument('--patience',type=int,default=4)
    return p.parse_args()


if __name__=='__main__':
    Run(parse_args()).run()
