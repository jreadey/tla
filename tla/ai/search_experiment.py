"""Lookahead search over NaivePolicy variants vs the plain AI. Run from the tla repo root: python search_experiment.py
Columns: mode seed seat won score turn mean_think_s max_think_s variants_chosen elapsed_s"""
import sys,time,copy
from dataclasses import replace
from multiprocessing import Pool
sys.path.insert(0,'.')
import tla.hexgrid as hg
from functools import lru_cache
if not int(__import__('os').environ.get('NOCACHE','0')):
    _n,_r=lru_cache(None)(lambda c,f=hg.neighbors:tuple(f(c))),lru_cache(None)(lambda c,r,f=hg.hexes_in_range:tuple(f(c,r)))
    hg.neighbors=lambda c:list(_n(c))
    hg.hexes_in_range=lambda c,r:list(_r(c,r))
from tla.config import Config
from tla.game_state import new_game
from tla.ai.policy import NaivePolicy
from tla.turn_manager import TurnManager
base=Config.load('configs/dev.json')
base=replace(base,fow=replace(base.fow,enabled=False))
A=base.ai
V={'base':A,
 'scored':replace(A,scored_task_force_movement_enabled=True),
 'bold':replace(A,min_engagement_value=-1.0,task_force_outnumbered_margin=4),
 'careful':replace(A,min_engagement_value=0.5,port_defense_response_radius=12),
}
CFG={k:replace(base,ai=v) for k,v in V.items()}
def ev(gs,me):
    if gs.winner: return 1e4 if gs.winner==me else -1e4
    st=gs.config.ship_stats.stats;s=0
    for x in gs.ships.values():
        c=st[x.kind];v=c.cost*(.5+.5*x.current_hp/c.hp);s+=v if x.owner==me else -v
    for t in gs.board.tiles.values():
        if t.is_port: s+=8 if t.port_display_owner==me else -8
    return s
def half(gs,pol,var):
    gs.config=CFG[var];pol._base_ai_config=CFG[var].ai;list(pol.plan_movement(gs,gs.current_player));TurnManager(gs).end_movement_phase()
def search(gs,pol,H):
    me=gs.current_player;best=None
    for v in V:
        g,p=copy.deepcopy((gs,pol));opp=NaivePolicy()   # fresh opponent model, no peeking at its plans
        half(g,p,v)
        for i in range(H-1):
            if g.winner:break
            half(g,p if g.current_player==me else opp,v if g.current_player==me else 'base')
        s=ev(g,me)
        if best is None or s>best[0]+1e-9:best=(s,v)
    return best[1]
def game(a):
    seed,mode,side,T=a
    gs=new_game(base,seed);players=sorted(gs.players);me=players[side]
    pol={p:NaivePolicy() for p in players};tt=[];ch={}
    while gs.winner is None and gs.turn_number<=T:
        p=gs.current_player;t=time.time()
        v='base' if p!=me else (search(gs,pol[p],6) if mode=='search' else mode)
        half(gs,pol[p],v)
        if p==me:ch[v]=ch.get(v,0)+1
        if p==me:tt.append(time.time()-t)
    e=ev(gs,me)
    return mode,seed,side,gs.winner==me if gs.winner else None,round(e,1),gs.turn_number,round(sum(tt)/len(tt),2),round(max(tt),2),ch
if __name__=='__main__':
    T=40
    jobs=[(s,m,d,T) for m in ('search','scored') for s in range(1,13) for d in (0,1)]
    t=time.time()
    with Pool(2) as P:
        for r in P.imap_unordered(game,jobs):print(*r,round(time.time()-t),flush=True)
