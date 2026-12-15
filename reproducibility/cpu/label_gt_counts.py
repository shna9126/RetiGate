"""Label-only GT totals for each script's class set and warmup rule (KITTI test 0007-0020)."""
import sys, pandas as pd
from pathlib import Path
L=Path(sys.argv[1])
SEQ_LEN={"0007":800,"0008":390,"0009":803,"0010":294,"0011":373,"0012":78,"0013":340,"0014":106,"0015":376,"0016":209,"0017":145,"0018":339,"0019":1059,"0020":837}
ALL7=["Car","Van","Truck","Tram","Pedestrian","Person_sitting","Cyclist"]
NO_TRAM=["Car","Van","Truck","Pedestrian","Person_sitting","Cyclist"]
CPC=["Car","Pedestrian","Cyclist"]
def gt(classes, warmup):
    t=0
    for s,n in SEQ_LEN.items():
        d=pd.read_csv(L/f"{s}.txt",sep=" ",header=None)
        d=d[d[2].isin(classes)&(d[0]>=warmup)&(d[0]<n)]; t+=len(d)
    return t
rows=[("Exp20 headline containment (7 classes, no warmup)",gt(ALL7,0)),
      ("Exp47/14 mAP audits (7 classes, warmup 8)",gt(ALL7,8)),
      ("Exp34/35 robustness (no Tram, warmup 8)",gt(NO_TRAM,8)),
      ("Exp24 area fallback (Car/Ped/Cyc, warmup 0)",gt(CPC,0)),
      ("Exp24 area fallback (Car/Ped/Cyc, warmup 8)",gt(CPC,8)),
      ("Exp51 tile map (7 classes, warmup 5)",gt(ALL7,5))]
df=pd.DataFrame(rows,columns=["protocol","gt_objects"]); print(df.to_string(index=False)); df.to_csv(sys.argv[2],index=False)
