from .prepare_data import load_and_prepare
from .model import train_models, charts

def main():
    df=load_and_prepare(); metrics,preds,imp,yte=train_models(df); charts(df,metrics,preds,imp,yte)
    for model,m in metrics.items(): print(model, {k:round(v,3) if isinstance(v,float) else v for k,v in m.items()})
if __name__=='__main__': main()
