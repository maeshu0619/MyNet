"""Generate diagrams of the experimental shared-policy path, PNG and SVG."""
from pathlib import Path
from matplotlib import pyplot as plt
from matplotlib.patches import FancyBboxPatch
from .safe_monitor import png

FIGURES={
 '01_overview':['Original P -> quantization X','Inherited basic Plan policy','Overlay + two multiresolution proposals','Scorer: two-axis gain vs Keep','Compose final Plan -> one output edit Y','SparsePCGC -> decoded cloud -> Original-GT RD (training/evaluation only)'],
 '02_network':['CPU observation Encoder (frozen) + edit heads','Root / Prune / Fine / Top / local Actor / Selector','Basic Plan + Native observations','19-D structure -> Actor: 6 conditional heads','23-D input -> Scorer: D1/D2 gains'],
 '03_features':['Original integer X0, immutable spatial indices','Sparse remove/add Plan -> reference counts X1/X2','Overlay groups, parents, nearest distances','19-D structure + 4-D direct-SR geometry','Exact physical rate (Codec preview); no GT quality as input'],
 '04_proposal':['Family -> Scale','Source -> Destination','Amount -> Placement -> compatible moves','Compile a completed candidate (max 2 proposals)','Same generator: sampled in training, greedy in inference'],
 '05_selection':['Up to 2 legal candidates + Keep','Scorer predicts 2 gains per candidate','Score = min(predicted D1 gain, predicted D2 gain)','Exploitation: best positive score; otherwise Keep','Training exploration: epsilon-uniform mixture over these choices'],
 '06_composition':['Original X and basic Plan (D1,A1)','Additional Plan (D2,A2)','Cancel additions/deletions, validate dependencies','D=(D1-A2) union (D2-A1); A=(A1-D2) union (A2-D1)','Apply Y=(X-D) union A once for final output'],
 '07_learning':['Measure physical bits + Original-GT D1/D2 (train only)','Per-axis equal-quality log-rate cost','Final RD objective / optional basic-Plan credit','On-policy Actor losses + Scorer Huber/pair auxiliaries','Root KL -> module/stage clip -> AdamW'],
 '08_train_infer':['Shared: inherited basic policy + Overlay + 2 proposals','Shared: Scorer, positive min-gain gate, Plan composition','Training: stochastic exploration, Actual labels, Backward','Inference: greedy proposals and gate; no GT quality reselection','One final output edit in both; internal previews remain']}


def main():
    out=Path('reports/figures/route12_shared');out.mkdir(parents=True,exist_ok=True)
    for name,labels in FIGURES.items():
        fig,ax=plt.subplots(figsize=(12,1.25*len(labels)+1));ax.set_xlim(0,1);ax.set_ylim(0,len(labels));ax.axis('off')
        for i,label in enumerate(labels):
            y=len(labels)-i-.8
            ax.add_patch(FancyBboxPatch((.06,y),.88,.5,boxstyle='round,pad=.04',facecolor='#e8f1f8',edgecolor='#335977'))
            ax.text(.5,y+.25,label,ha='center',va='center',fontsize=10)
            if i<len(labels)-1:ax.annotate('',xy=(.5,y-.4),xytext=(.5,y-.05),arrowprops=dict(arrowstyle='->'))
        ax.set_title('Route12 shared-policy experimental implementation',fontsize=12)
        fig.tight_layout();fig.savefig(out/(name+'.svg'),format='svg');png(fig,out/(name+'.png'))

if __name__=='__main__':main()
