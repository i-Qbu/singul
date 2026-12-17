"""Create paired worlds without exposing world, pair, or depth labels to the model."""
from pathlib import Path
import random,json,sys,hashlib
from tokenizers import Tokenizer
def make(folder):
    tok=Tokenizer.from_file(str(folder/'bpe.json'))
    def enc(x):
        ids=tok.encode(x).ids
        assert tok.decode(ids)==x
        return [v+1 for v in ids]
    for split,count,seed in [('sealed',128,68101),('practice',32,68102)]:
        rng=random.Random(seed)
        towns='東京 大阪 札幌 高知 神戸 横浜 金沢 那覇 仙台 盛岡 広島 釧路 大分 高松 青森 奈良'.split()
        rows=[];tests=set()
        # Full factorial: subject, assignment, intro order and destination order.
        plan=list(range(16))*(count//16)
        rng.shuffle(plan)
        for i,code in enumerate(plan):
            subject,swap,first,place=[(code>>j)&1 for j in range(4)]
            tag=seed*1000+i
            a,b=rng.sample(towns,2)
            u,v=rng.sample('山田 中村 鈴木 安倍 野村 佐藤 小林 伊藤 川村 高橋'.split(),2)
            p,q=[str(tag)+x for x in ('甲','乙')]
            for hop in (1,2):
                names=[u,v] if hop==1 else [p,q]
                people=[u,v]
                intro='' if hop==1 else ''.join(f'{people[j]}さんの担当は{names[j^swap]}。' for j in (first,1-first))
                key=subject if hop==1 else subject^swap
                query=f'記録{tag}。'+intro
                order=[place,1-place]
                pair=[]
                for assigned in [(a,b),(b,a)]:
                    ctx=query+''.join(f'{names[j]}の出張先は{assigned[j]}。' for j in order)
                    prompt=ctx+f'質問。{people[subject]}さんの出張先はどこですか。答えは'
                    assert prompt not in tests
                    tests.add(prompt)
                    # Evaluation appends each candidate, including the common terminator.
                    pair.append(dict(input=[0]+enc(prompt),answer=enc(assigned[key]+'。'),foil=enc(assigned[1-key]+'。')))
                assert pair[0]['answer']==pair[1]['foil'] and pair[0]['input']!=pair[1]['input']
                assert max(len(x['input'])+len(x['answer']) for x in pair)<=512
                rows.append(dict(world=i,hop=hop,pair=pair))
        assert len(rows)==count*2 and len(tests)==count*4
        (folder/('control_'+split+'.json')).write_text(json.dumps(rows,separators=(',',':'))+'\n')
if __name__=='__main__':make(Path(sys.argv[1]))
