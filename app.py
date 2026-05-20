import streamlit as st
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import DBSCAN
from sklearn.metrics import silhouette_score
import pydeck as pdk
import plotly.express as px

# ---------------------------------------------------
# PREMIUM UI STYLING
# ---------------------------------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;600;700&display=swap');
html, body, [class*="css"] { font-family: 'Poppins', sans-serif; }
h1,h2,h3,h4 { margin-top:0px !important; padding-top:0px !important; }
.stApp { background: linear-gradient(135deg,#f1f5f9 0%,#ffffff 100%); }
[data-testid="stSidebar"] { background: linear-gradient(180deg,#1e3c72 0%,#2a5298 100%); color:white; }
[data-testid="stSidebar"] * { color:white !important; }
.card { background: rgba(255,255,255,0.65); backdrop-filter: blur(14px); padding: 20px; border-radius:16px; box-shadow:0 10px 28px rgba(0,0,0,0.12); margin-top:10px; }
.divider { height:3px; border-radius:5px; background: linear-gradient(90deg,#1e3c72,#2a5298); margin:25px 0 10px 0; }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------
# LOAD DATA
# ---------------------------------------------------
df = pd.read_csv("US_Accidents_all_5k.csv")  # replace with your CSV

# ---------------------------------------------------
# SCALE Latitude, Longitude, Severity
# ---------------------------------------------------
scaler = StandardScaler()
scaled_data = scaler.fit_transform(df[['Start_Lat','Start_Lng','Severity']])

# ---------------------------------------------------
# SIDEBAR DBSCAN PARAMETERS
# ---------------------------------------------------
st.sidebar.header("DBSCAN Parameters")
eps = st.sidebar.slider("Epsilon (eps)", 0.1, 5.0, 1.3, 0.1)
min_samples = st.sidebar.slider("Min Samples", 1, 20, 10)

# ---------------------------------------------------
# APPLY DBSCAN
# ---------------------------------------------------
db = DBSCAN(eps=eps, min_samples=min_samples)
df['Cluster'] = db.fit_predict(scaled_data)

# ---------------------------------------------------
# SILHOUETTE SCORE
# ---------------------------------------------------
if len(set(df['Cluster'])) > 1:
    try:
        mask = df['Cluster'] != -1
        sil_score = silhouette_score(scaled_data[mask], df['Cluster'][mask])
        st.write(f"Silhouette Score: {sil_score:.3f}")
    except:
        st.write("Silhouette Score cannot be computed (too few clusters or only noise).")

# ---------------------------------------------------
# TABS UI
# ---------------------------------------------------
tabs = st.tabs(["Home","Clusters","Maps","Analysis"])

# --------------------
# HOME TAB
# --------------------
with tabs[0]:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.title("🚦 Road Accident Dashboard")
    col1, col2, col3 = st.columns(3)
    col1.metric("Total Accidents", len(df))
    col2.metric("Total Clusters", len(set(df['Cluster'])) - (1 if -1 in df['Cluster'].values else 0))
    col3.metric("Unique Cities", df['City'].nunique())
    st.markdown('</div>', unsafe_allow_html=True)

# --------------------
# CLUSTERS TAB
# --------------------
with tabs[1]:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.header("🎯 Clustered Data Table")
    st.dataframe(df[['Start_Lat','Start_Lng','Severity','City','County','Cluster']])
    st.markdown('</div>', unsafe_allow_html=True)

# --------------------
# MAPS TAB
# --------------------
with tabs[2]:
    st.subheader("Accident Hotspot Map")
    clustered_df = df[df['Cluster'] != -1]  # remove noise
    fig = px.scatter_mapbox(
        clustered_df,
        lat="Start_Lat",
        lon="Start_Lng",
        color="Cluster",
        hover_name="City",
        hover_data=["State","Severity"],
        zoom=3,
        height=600
    )
    fig.update_layout(mapbox_style="open-street-map")
    st.plotly_chart(fig)

    # -------------------------------
    # Heatmap
    st.subheader("Accident Density Heatmap")
    fig2 = px.density_mapbox(
        clustered_df,
        lat='Start_Lat',
        lon='Start_Lng',
        z='Severity',
        radius=10,
        center=dict(lat=37.0902, lon=-95.7129), # center of USA, adjust if needed
        zoom=3,
        mapbox_style="open-street-map",
        height=600
    )
    st.plotly_chart(fig2)

# --------------------
# ANALYSIS TAB
# --------------------
with tabs[3]:   
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.header("📈 Top Cities by Accidents")
    top_cities = df['City'].value_counts().head(10).reset_index()
    top_cities.columns = ['City','Count']
    fig_bar = px.bar(top_cities, x='City', y='Count', text='Count', color='Count', color_continuous_scale='Blues')
    st.plotly_chart(fig_bar,use_container_width=True)

    st.header("🥧 Accident Cluster Distribution")
    fig_pie = px.pie(df, names='Cluster', title="Cluster Distribution")
    st.plotly_chart(fig_pie,use_container_width=True)

    st.header("📊 Scatter Plot of Clusters")
    st.scatter_chart(df, x="Start_Lat", y="Start_Lng", color="Cluster")

    st.header("📥 Download Processed CSV")
    csv = df.to_csv(index=False).encode('utf-8')
    st.download_button(
        label="Download CSV",
        data=csv,
        file_name='accidents_processed.csv',
        mime='text/csv'
    )
    st.markdown('</div>', unsafe_allow_html=True)