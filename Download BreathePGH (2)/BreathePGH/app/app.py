from pathlib import Path
import json, pandas as pd, streamlit as st
ROOT=Path(__file__).resolve().parents[1]; P=ROOT/'data'/'processed'; C=ROOT/'charts'
st.set_page_config(page_title='BreathePGH',page_icon='🌬️',layout='wide')
st.title('BreathePGH')
st.caption('An educational exploration of Pittsburgh air quality, weather, and explainable machine learning')
st.warning('Research prototype only. Use official local and AirNow forecasts for health decisions.')
if not (P/'metrics.json').exists():
    st.info('Run `python -m src.download_data` and `python -m src.pipeline` first.'); st.stop()
metrics=json.loads((P/'metrics.json').read_text()); df=pd.read_csv(P/'model_data.csv',parse_dates=['date','target_date']); pred=pd.read_csv(P/'predictions.csv',parse_dates=['date','target_date'])
c1,c2,c3=st.columns(3); m=metrics['random_forest']; c1.metric('Test recall',f"{m['recall']:.1%}"); c2.metric('Test precision',f"{m['precision']:.1%}"); c3.metric('Test F1',f"{m['f1']:.1%}")
st.subheader('What the model is trying to do'); st.write('Using only information available through the current day, estimate whether the next day’s county maximum AQI will exceed 50.')
for img in ['aqi_over_time.png','monthly_unhealthy_rate.png','confusion_matrix.png','feature_importance.png']:
    if (C/img).exists(): st.image(str(C/img),caption=img.replace('_',' ').replace('.png','').title())
st.subheader('Test-period predictions'); st.dataframe(pred.tail(100),use_container_width=True)
st.subheader('Limitations'); st.markdown('- Preliminary monitor data can contain errors.\n- County maximum AQI does not describe every neighborhood.\n- Weather is represented at one coordinate.\n- Rare smoke events and changing climate patterns can reduce generalization.\n- Feature importance is not causation.')
