import pandas as pd
import numpy as np
import streamlit as st
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

st.set_page_config(page_title="Campaign Analytics Dashboard", layout="wide")

st.title("📊 Campaign Analytics Dashboard")

@st.cache_data
def load_data():
    try:
        df = pd.read_excel('data.xlsx')
        
        df.columns = df.columns.str.replace('\n', ' ')
        df.columns = df.columns.str.replace('\xa0', ' ')
        df.columns = df.columns.str.strip()

        df = df.rename(columns={
            'Продукт Кампания': 'campaign',
            'Дата начала трансляций в текущем периоде': 'date',
            'Стоимость Размещения от Клиента Нетто без НДС': 'revenue'
        })

        df['date'] = pd.to_datetime(df['date'], dayfirst=True)

        df['revenue'] = (
            df['revenue']
            .astype(str)
            .str.replace(' ', '')
            .str.replace(',', '.')
            .astype(float)
        )

        return df
    except FileNotFoundError:
        st.error("Файл data.xlsx не найден. Использую демо-данные")
        np.random.seed(42)
        data = {
            'campaign': [f'Campaign_{i}' for i in range(100)],
            'date': pd.date_range('2023-01-01', periods=100, freq='D'),
            'revenue': np.random.uniform(1000, 50000, 100)
        }
        df = pd.DataFrame(data)
        df['Продукт Кампания'] = df['campaign']
        df['Дата начала трансляций в текущем периоде'] = df['date']
        df['Стоимость Размещения от Клиента Нетто без НДС'] = df['revenue']
        return df

df = load_data()

rfm = df.groupby('campaign').agg({
    'date': ['max', 'count'],
    'revenue': 'sum'
})

rfm.columns = ['last_date', 'frequency', 'monetary']
rfm = rfm.reset_index()

today = df['date'].max()
rfm['recency'] = (today - rfm['last_date']).dt.days

X = rfm[['recency', 'frequency', 'monetary']]
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

kmeans = KMeans(n_clusters=4, random_state=42)
rfm['cluster'] = kmeans.fit_predict(X_scaled)

def assign_segment(row):
    if row['monetary'] > rfm['monetary'].quantile(0.75) and row['frequency'] > rfm['frequency'].quantile(0.75):
        return 'VIP Loyal'
    elif row['monetary'] > rfm['monetary'].quantile(0.75):
        return 'VIP High Value'
    elif row['frequency'] > rfm['frequency'].quantile(0.75):
        return 'Frequent Campaigns'
    elif row['recency'] > rfm['recency'].quantile(0.75):
        return 'Churn Risk'
    else:
        return 'Low Value'

rfm['segment'] = rfm.apply(assign_segment, axis=1)

cluster_profile = rfm.groupby('cluster').agg({
    'recency': 'mean',
    'frequency': 'mean',
    'monetary': 'mean'
})

def cluster_name(row):
    if row['monetary'] > rfm['monetary'].quantile(0.75) and row['frequency'] > rfm['frequency'].quantile(0.75):
        return 'Core Revenue Drivers'
    elif row['monetary'] > rfm['monetary'].quantile(0.75):
        return 'High Value Deals'
    elif row['frequency'] > rfm['frequency'].quantile(0.75):
        return 'Volume Players'
    elif row['recency'] > rfm['recency'].quantile(0.75):
        return 'Churned Campaigns'
    else:
        return 'Low Impact Campaigns'

cluster_profile['cluster_name'] = cluster_profile.apply(cluster_name, axis=1)

rfm = rfm.merge(cluster_profile[['cluster_name']], left_on='cluster', right_index=True)

st.sidebar.header("Filters")

campaign_list = rfm['campaign'].sort_values().unique()
selected_campaign = st.sidebar.selectbox("Select campaign", campaign_list)

selected = rfm[rfm['campaign'] == selected_campaign].iloc[0]

col1, col2, col3 = st.columns(3)

col1.metric("Revenue", f"{round(selected['monetary'],0)}")
col2.metric("Frequency", int(selected['frequency']))
col3.metric("Recency (days)", int(selected['recency']))

st.subheader("Segmentation & Strategy")

col1, col2 = st.columns(2)

col1.write(f"**Segment:** {selected['segment']}")
col2.write(f"**Cluster:** {selected['cluster_name']}")

st.subheader("Business Insight")

if selected['segment'] == 'VIP Loyal':
    st.success("✅ High-value and stable campaign. Core revenue contributor.")
    st.info("📈 Strategy: Retain and develop. Offer premium conditions.")
elif selected['segment'] == 'VIP High Value':
    st.success("💰 High revenue but less frequent.")
    st.info("📊 Strategy: Increase engagement frequency.")
elif selected['segment'] == 'Frequent Campaigns':
    st.warning("🔄 High frequency but moderate revenue.")
    st.info("🎯 Strategy: Upsell and increase budget.")
elif selected['segment'] == 'Churn Risk':
    st.error("⚠️ Campaign shows high churn risk.")
    st.info("🔔 Strategy: Reactivation and retention actions required.")
else:
    st.write("📉 Low impact campaign.")
    st.info("⚙️ Strategy: Optimize or reduce focus.")

st.subheader("Cluster Distribution")

cluster_counts = rfm['cluster_name'].value_counts()
st.bar_chart(cluster_counts)

st.subheader("Campaign Clusters")

st.scatter_chart(
    rfm,
    x='frequency',
    y='monetary',
    color='cluster'
)

st.subheader("Campaign Data")

st.dataframe(rfm[['campaign', 'recency', 'frequency', 'monetary', 'segment', 'cluster_name']].head(50))
