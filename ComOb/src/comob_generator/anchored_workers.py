"""One bounded worker pool shared by preparation and interaction generation."""
import multiprocessing as mp
from multiprocessing.connection import wait
import os
import time
from .workers import _worker, _stop


def scheduled_map(fn,pick,*,workers):
    """pick(active_tasks) runs in the coordinator after each committed result."""
    if not 1<=workers<=48:raise ValueError('The combined worker budget is 1..48')
    ctx=mp.get_context('spawn');active={};idle=[]
    def start():
        parent,child=ctx.Pipe();process=ctx.Process(target=_worker,args=(fn,child,os.getpid()))
        process.start();child.close();return process,parent
    try:
        while True:
            while len(active)<workers:
                task=pick([task for process,task,started in active.values()])
                if task is None:break
                process,pipe=idle.pop() if idle else start()
                task['_active_workers_at_dispatch']=len(active)+1
                heavy=[t['source_face_count'] for _,t,_ in active.values() if t.get('source_face_count',0)>1_000_000]
                if task.get('source_face_count',0)>1_000_000:heavy.append(task['source_face_count'])
                task['_active_heavy_workers_at_dispatch']=len(heavy)
                task['_active_heavy_source_faces_at_dispatch']=sum(heavy)
                pipe.send(task);active[pipe]=(process,task,time.monotonic())
            if not active:break
            ready=wait(list(active),timeout=.5)
            for pipe in list(active):
                process,task,started=active[pipe];elapsed=time.monotonic()-started
                expired=elapsed>=task['timeout_seconds']
                if pipe not in ready and process.is_alive() and not expired:continue
                del active[pipe]
                try:
                    result=pipe.recv() if pipe in ready else {'ok':False,'error':'task_timeout' if expired else 'worker_exit'}
                except (EOFError,OSError):result={'ok':False,'error':f'worker_exit:{process.exitcode}'}
                result['worker_wall_seconds']=time.monotonic()-started
                recycle=expired or not process.is_alive() or result.get('error','').startswith('worker_exit')
                recycle=recycle or result.get('value',{}).get('peak_rss_kib',0)>4*1024*1024
                if recycle:_stop(process,pipe)
                else:idle.append((process,pipe))
                # The caller commits the receipt before the next pick/dispatch.
                yield task,result
    finally:
        for pipe,(process,_,_) in active.items():_stop(process,pipe)
        for process,pipe in idle:_stop(process,pipe)
