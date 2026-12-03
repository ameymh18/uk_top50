import itertools
import numpy as np
import networkx as nx
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from data_prep import load_clean, exploded

st.set_page_config(page_title="UK Top 50 Market Structure", layout="wide")

@st.cache_data
def get_data():
    return load_clean("Atlantic_United_Kingdom.csv")

df = get_data()

# ---------------- Sidebar filters ----------------
st.sidebar.header("Filters")
dmin, dmax = df["date"].min().date(), df["date"].max().date()
dr = st.sidebar.date_input("Date range", (dmin, dmax), min_value=dmin, max_value=dmax)
if isinstance(dr, tuple) and len(dr) == 2:
    start, end = dr
else:
    start, end = dmin, dmax
mode = st.sidebar.radio("Track type", ["All", "Solo only", "Collaborations only"])
types = st.sidebar.multiselect("Album type", sorted(df["album_type"].unique()),
                               default=sorted(df["album_type"].unique()))
all_artists = sorted({a for l in df["artist_list"] for a in l})
sel_artists = st.sidebar.multiselect("Artist (optional)", all_artists)

f = df[(df["date"].dt.date >= start) & (df["date"].dt.date <= end)]
if mode == "Solo only":
    f = f[~f["is_collab"]]
elif mode == "Collaborations only":
    f = f[f["is_collab"]]
f = f[f["album_type"].isin(types)]
if sel_artists:
    f = f[f["artist_list"].apply(lambda l: any(a in sel_artists for a in l))]

if f.empty:
    st.warning("No data for these filters.")
    st.stop()

e = exploded(f)
ap = e["artist_single"].value_counts()
share = ap / ap.sum()

# ---------------- KPIs ----------------
st.title("UK Top 50: Market Structure, Artist Diversity & Content Localization")
k = st.columns(6)
k[0].metric("Artist Concentration (Top 5 share)", f"{share.head(5).sum():.1%}")
k[1].metric("Unique Artists", f"{e['artist_single'].nunique()}")
k[2].metric("Collaboration Ratio", f"{f['is_collab'].mean():.1%}")
k[3].metric("Explicit Share", f"{f['is_explicit'].mean():.1%}")
singles, albums = (f["album_type"] == "single").sum(), (f["album_type"] == "album").sum()
k[4].metric("Single : Album", f"{singles / max(albums, 1):.2f}")
def norm_entropy(s):
    p = s.value_counts(normalize=True)
    return float(-(p * np.log(p)).sum() / np.log(len(p))) if len(p) > 1 else 0.0
variety = np.mean([norm_entropy(e["artist_single"]), norm_entropy(f["album_type"]),
                   norm_entropy(f["is_explicit"]), norm_entropy(f["duration_bucket"].astype(str))])
k[5].metric("Content Variety Index", f"{variety:.2f}")

tabs = st.tabs(["Artist Dominance", "Collaboration", "Explicit vs Clean",
                "Album Structure", "Duration", "Data"])

# ---------------- Tab 1 ----------------
with tabs[0]:
    c1, c2 = st.columns(2)
    top = ap.head(15).reset_index()
    top.columns = ["artist", "appearances"]
    c1.plotly_chart(px.bar(top[::-1], x="appearances", y="artist", orientation="h",
                           title="Top 15 artists by chart appearances"), use_container_width=True)
    daily = f.groupby("date").apply(
        lambda x: len({a for l in x["artist_list"] for a in l}) / len(x)).reset_index(name="diversity")
    c2.plotly_chart(px.line(daily, x="date", y="diversity",
                            title="Daily diversity score (unique artists / entries)"),
                    use_container_width=True)
    cum = (share.sort_values(ascending=False).cumsum().reset_index(drop=True) * 100)
    st.plotly_chart(px.line(x=range(1, len(cum) + 1), y=cum, title="Cumulative share of appearances (artist rank)",
                            labels={"x": "Artist rank", "y": "% of all appearances"}),
                    use_container_width=True)
    st.caption(f"HHI concentration index: {(share ** 2).sum():.4f}")
    lb = ap.reset_index()
    lb.columns = ["Artist", "Appearances"]
    lb["Share %"] = (lb["Appearances"] / lb["Appearances"].sum() * 100).round(2)
    lb.insert(0, "Rank", range(1, len(lb) + 1))
    st.subheader("Artist leaderboard")
    st.dataframe(lb.head(20), hide_index=True, use_container_width=True)

# ---------------- Tab 2 ----------------
with tabs[1]:
    c1, c2 = st.columns(2)
    g = f.groupby("rank_group", observed=True)["is_collab"].mean().reset_index()
    c1.plotly_chart(px.bar(g, x="rank_group", y="is_collab", title="Collaboration ratio by rank group"),
                    use_container_width=True)
    p = f.groupby("is_collab")[["popularity", "position"]].mean().reset_index()
    p["type"] = p["is_collab"].map({True: "Collab", False: "Solo"})
    c2.plotly_chart(px.bar(p, x="type", y="popularity", title="Avg popularity: solo vs collab"),
                    use_container_width=True)
    st.subheader("Collaboration network")
    topn = st.slider("Show top N artists", 15, 80, 40)
    keep = set(ap.head(topn).index)
    G = nx.Graph()
    for l in f.loc[f["is_collab"], "artist_list"]:
        for a, b in itertools.combinations(sorted(set(l)), 2):
            if a in keep and b in keep:
                w = G[a][b]["weight"] + 1 if G.has_edge(a, b) else 1
                G.add_edge(a, b, weight=w)
    if G.number_of_edges() == 0:
        st.info("No collaborations among the top artists for these filters.")
    else:
        pos = nx.spring_layout(G, seed=7, k=0.6)
        ex, ey = [], []
        for a, b in G.edges():
            ex += [pos[a][0], pos[b][0], None]; ey += [pos[a][1], pos[b][1], None]
        fig = go.Figure(go.Scatter(x=ex, y=ey, mode="lines", line=dict(width=0.7, color="#999"),
                                   hoverinfo="none"))
        nodes = list(G.nodes())
        fig.add_trace(go.Scatter(
            x=[pos[n][0] for n in nodes], y=[pos[n][1] for n in nodes], mode="markers+text",
            text=nodes, textposition="top center",
            marker=dict(size=[8 + 2 * G.degree(n) for n in nodes], color=[G.degree(n) for n in nodes],
                        colorscale="Viridis", showscale=True, colorbar=dict(title="Collabs"))))
        fig.update_layout(showlegend=False, xaxis_visible=False, yaxis_visible=False, height=650)
        st.plotly_chart(fig, use_container_width=True)

# ---------------- Tab 3 ----------------
with tabs[2]:
    c1, c2 = st.columns(2)
    c1.plotly_chart(px.pie(f, names="is_explicit", title="Explicit vs clean share"), use_container_width=True)
    g = f.groupby("rank_group", observed=True)["is_explicit"].mean().reset_index()
    c2.plotly_chart(px.bar(g, x="rank_group", y="is_explicit", title="Explicit share by rank group"),
                    use_container_width=True)
    m = f.groupby(f["date"].dt.to_period("M").astype(str))["is_explicit"].mean().reset_index()
    st.plotly_chart(px.line(m, x="date", y="is_explicit", title="Explicit share by month"),
                    use_container_width=True)
    st.dataframe(f.groupby("is_explicit")[["popularity", "position"]].mean().round(2))

# ---------------- Tab 4 ----------------
with tabs[3]:
    c1, c2 = st.columns(2)
    c1.plotly_chart(px.pie(f, names="album_type", title="Album type share"), use_container_width=True)
    t = f.groupby("tracks_bucket", observed=True).agg(entries=("song", "size"),
                                                      avg_position=("position", "mean")).reset_index()
    c2.plotly_chart(px.bar(t, x="tracks_bucket", y="entries",
                           title="Playlist entries by album size (total_tracks)"), use_container_width=True)
    a = f.groupby("album_type")[["popularity", "position"]].mean().round(2)
    st.dataframe(a)
    st.dataframe(t.round(2))

# ---------------- Tab 5 ----------------
with tabs[4]:
    c1, c2 = st.columns(2)
    c1.plotly_chart(px.histogram(f, x="duration_min", nbins=40, title="Track duration (minutes)"),
                    use_container_width=True)
    d = f.groupby("duration_bucket", observed=True).agg(entries=("song", "size"),
                                                        avg_pop=("popularity", "mean"),
                                                        avg_pos=("position", "mean")).reset_index()
    c2.plotly_chart(px.bar(d, x="duration_bucket", y="avg_pop", title="Avg popularity by duration bucket"),
                    use_container_width=True)
    y = f.groupby(f["date"].dt.to_period("M").astype(str))["duration_min"].mean().reset_index()
    st.plotly_chart(px.line(y, x="date", y="duration_min", title="Average duration over time"),
                    use_container_width=True)

# ---------------- Tab 6 ----------------
with tabs[5]:
    st.dataframe(f.drop(columns=["artist_list", "album_cover_url"]).head(1000))
