"""Label-only check of Exp 47 frame accounting and Exp 38 default sampling.
No images, no detector. Uses the label parsing copied verbatim from the v2.0 scripts."""
import sys, pandas as pd
from pathlib import Path
LBL = Path(sys.argv[1]); out = Path(sys.argv[2])
LABEL_MAPPING = {"Car":0,"Van":0,"Truck":0,"Tram":0,"Pedestrian":1,"Person_sitting":1,"Cyclist":2}
SEQ_LEN = {"0007":800,"0008":390,"0009":803,"0010":294,"0011":373,"0012":78,"0013":340,
           "0014":106,"0015":376,"0016":209,"0017":145,"0018":339,"0019":1059,"0020":837}  # = Exp36 frames + warmup 10
def parse(p):
    df = pd.read_csv(p, sep=" ", header=None)[[0,2,6,7,8,9]]
    df.columns = ["frame","type","x1","y1","x2","y2"]
    return df[df["type"].isin(LABEL_MAPPING)]
rows=[]
for s,n in SEQ_LEN.items():
    g = parse(LBL/f"{s}.txt"); cnt = g.groupby("frame").size()
    # Exp 47: warmup 8, all frames, keep frames with mapped GT
    f47 = [i for i in range(8,n) if i in cnt.index]
    # Exp 38 defaults: max_frames 120, warmup 8, stride 3, keep frames with mapped GT
    f38 = [i for i in range(min(n,120)) if i>=8 and i%3==0 and i in cnt.index]
    rows.append(dict(sequence=s, seq_len=n, exp47_frames=len(f47), exp47_gt=int(cnt.loc[f47].sum()),
                     exp38_frames=len(f38), exp38_gt=int(cnt.loc[f38].sum())))
df=pd.DataFrame(rows); tot=df.sum(numeric_only=True); tot["sequence"]="ALL"
df=pd.concat([df,pd.DataFrame([tot])]); df.to_csv(out,index=False); print(df.to_string(index=False))
