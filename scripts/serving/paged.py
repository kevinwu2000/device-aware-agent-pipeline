"""GenAI paged attention with bounded, per-iteration admission and per-handle timing."""
from time import perf_counter as now


class Paged:
    def __init__(self, variant, limit):
        import openvino_genai as g
        self.g, self.limit = g, limit
        scheduler = g.SchedulerConfig()
        scheduler.cache_size = 1
        scheduler.enable_prefix_caching = False
        scheduler.max_num_seqs = limit
        scheduler.max_num_batched_tokens = 1024
        self.pipe = g.ContinuousBatchingPipeline(str(variant),scheduler,'GPU')
        self.tok = self.pipe.get_tokenizer()
        self.active = {}
        self.serial = 0

    def add(self, i, prompt):
        if i in self.active or len(self.active)>=self.limit:
            raise ValueError('Admission would duplicate or overflow a request')
        start = now()
        # LLMPipeline.generate([text], ...) wraps Qwen single-turn prompts.
        # Explicit tensor inputs bypass that step on the handle API.
        wrapped = self.tok.apply_chat_template([{'role':'user','content':prompt}],add_generation_prompt=True)
        tokens = self.tok.encode(wrapped,add_special_tokens=False).input_ids
        cfg = self.g.GenerationConfig(max_new_tokens=32,ignore_eos=self.fixed,do_sample=False)
        self.serial += 1
        handle = self.pipe.add_request(self.serial,tokens,cfg)
        self.active[i] = dict(handle=handle,start=start,tokens=tokens,ids=[],times=[])

    def step(self):
        if not self.active:
            raise RuntimeError('No active requests')
        self.pipe.step()
        step_time = now()
        completed = []
        for i,row in list(self.active.items()):
            handle = row['handle']
            ids, times = row['ids'],row['times']
            while handle.can_read():
                outputs = handle.read()
                if len(outputs)>1:
                    raise ValueError("Expected one greedy sequence per handle")
                for output in outputs.values():
                    piece = list(output.generated_ids)
                    ids.extend(piece)
                    times.extend([step_time]*len(piece))
            state = handle.get_status()
            if state==self.g.GenerationStatus.RUNNING:
                continue
            if state!=self.g.GenerationStatus.FINISHED:
                raise RuntimeError(f"Generation failed for {i}: {state}")
            text = self.tok.decode(ids,skip_special_tokens=True) if ids else ''
            result = dict(text=text, end=now(), in_tokens=int(row['tokens'].shape[1]), out_tokens=len(ids),
                          ttft_ms=1000*(times[0]-row['start']) if times else None,
                          tpot_ms=1000*(times[-1]-times[0])/(len(ids)-1) if len(ids)>1 else None,
                          token_ids=ids, token_ms=[1000*(t-row['start']) for t in times])
            completed.append((i,result))
            del self.active[i]
        if not self.active and self.pipe.has_non_finished_requests():
            raise RuntimeError("Leaked generation state")
        return completed
