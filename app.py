import json, pandas as pd, plotly.graph_objects as go, pycountry, streamlit as st
st.set_page_config(page_title="Technology Specialization Forecast", layout="wide")
BLUE, ORANGE, GREY, INK, MUTE, GRID = "#2a78d6", "#eb6834", "#c3c8cf", "#16202c", "#5c6773", "#e8ebef"
NAMES = {"XK": "Kosovo", "TW": "Taiwan", "KR": "South Korea", "VN": "Vietnam", "RU": "Russia", "IR": "Iran", "BO": "Bolivia",
         "VE": "Venezuela", "TZ": "Tanzania", "MD": "Moldova", "LA": "Laos", "SY": "Syria", "BN": "Brunei", "CD": "DR Congo",
         "PS": "Palestine", "TR": "Türkiye", "US": "United States", "HK": "Hong Kong", "MO": "Macao"}
def name(c):
    p = pycountry.countries.get(alpha_2=c)
    return NAMES.get(c, p.name if p else c)

@st.cache_data
def load():
    kw = dict(keep_default_na=False)
    return (pd.read_csv("forecast_2027.csv", **kw), pd.read_csv("rca_history.csv", **kw),
            pd.read_csv("collab_2025.csv", **kw), pd.read_csv("dev.csv", **kw), json.load(open("eval.json")))
F, R, C, D, E = load()
for d, cols in ((F, ["p", "rca", "density", "exposure_in"]), (R, ["rca"])):
    d[cols] = d[cols].astype(float)

st.markdown("""<style>
.block-container{padding:0 40px 64px;max-width:1600px} header[data-testid=stHeader]{display:none}
h1{font-size:30px!important;font-weight:700!important;padding:0!important;letter-spacing:-.02em}
.sub{color:#5c6773;font-size:15px;margin:4px 0 8px}
.k{background:#fff;border:1px solid #e2e6eb;border-radius:10px;padding:12px 18px;min-height:86px;margin-bottom:16px}
.k b{display:block;font-size:27px;line-height:1.25;font-weight:650;letter-spacing:-.01em}.k span{display:block;color:#5c6773;font-size:13.5px;line-height:1.35}
[data-testid=stHorizontalBlock]:has(.k) [data-testid=stColumn] *:has(>.k){height:100%}
@media(max-width:700px){.block-container{padding:0 14px 64px}.k{margin-bottom:0;min-height:0}.st-key-a .annotation{display:none}h1{font-size:25px!important}}
div[data-testid=stMarkdownContainer] p.d{font-size:14px}div[data-testid=stMarkdownContainer] p.f{font-size:13px}.t{font-size:17px;font-weight:650;margin:0}.d{color:#5c6773;font-size:13.5px;margin:0 0 -4px}
div[data-testid=stVerticalBlockBorderWrapper],.st-key-a,.st-key-b,.st-key-c,.st-key-e{background:#fff;border-radius:10px}
.f{color:#5c6773;font-size:12.5px;margin-top:2px}
</style>""", unsafe_allow_html=True)

h, s1, s2 = st.columns([5.2, 1.6, 1.6], vertical_alignment="bottom")
eco = s1.selectbox("Economy", sorted(F.eco.unique(), key=name), index=sorted(F.eco.unique(), key=name).index("ID"), format_func=name)
f = F[F.eco == eco].sort_values("p", ascending=False)
lang = s2.selectbox("Target language", f.lang.tolist())
h.markdown('<h1>Technology Specialization Forecast</h1><p class="sub">Which programming languages could each of 145 economies specialize in by 2027?</p>', unsafe_allow_html=True)

r = R[R.eco == eco]
spec = r[r.rca >= 1].groupby("year").size()
dv = D[D.iso2_code == eco].sort_values(["year", "quarter"]).iloc[-1]
top = f.iloc[0]; sel = f[f.lang == lang].iloc[0]
def kpi(c, v, l): c.markdown(f'<div class="k"><span>{l}</span><b>{v}</b></div>', unsafe_allow_html=True)
k = st.columns(4)
kpi(k[0], f"{top.lang}, {top.p:.0%}", "Closest new specialization by 2027")
kpi(k[1], f"{spec.get(2025, 0)} languages", f"Current specializations, 2025 (was {spec.get(2020, 0)} in 2020)")
kpi(k[2], f"{len(f)} languages", "Candidates scored by the model")
kpi(k[3], f"{int(dv.developers)/1e6:.1f} million" if int(dv.developers) >= 1e6 else f"{int(dv.developers):,}", f"GitHub developer accounts, Q{dv.quarter} {dv.year}")

def style(fig, h, **m):
    fig.update_layout(height=h, margin={**dict(l=0, r=10, t=6, b=0), **m}, paper_bgcolor="#fff", plot_bgcolor="#fff", showlegend=False,
                      font=dict(family="Inter, Arial, sans-serif", size=13.5, color=INK), bargap=.34, barcornerradius=4, hoverlabel=dict(font_family="Inter, Arial, sans-serif"))
    fig.update_xaxes(gridcolor=GRID, zeroline=False, tickfont_color=MUTE, automargin=True); fig.update_yaxes(gridcolor=GRID, zeroline=False, automargin=True)
    return fig
def show(fig): st.plotly_chart(fig, width="stretch", config=dict(displayModeBar=False), theme=None)
def head(t, d): st.markdown(f'<p class="t">{t}</p><p class="d">{d}</p>', unsafe_allow_html=True)

L, Rr = st.columns(2)
with L.container(border=True, key="a"):
    head("Recommendations", f"Probability that {name(eco)} becomes a specialist (RCA of 1 or more) by 2027. Columns show 2025 values")
    g = f.head(8).iloc[::-1]; mx = max(g.p.max(), .05)
    fig = go.Figure(go.Bar(x=g.p, y=g.lang, orientation="h", marker_color=[BLUE if l == lang else "#9ec5f4" for l in g.lang],
        text=[f"{p:.0%}" for p in g.p], textposition="outside", cliponaxis=False, hovertemplate="%{y}: %{x:.1%}<extra></extra>"))
    for x, t, col in ((.70, "RCA", "rca"), (.84, "Density", "density"), (1.0, "Exposure", "exposure_in")):
        fig.add_annotation(x=x, xref="paper", y=1.0, yref="paper", yanchor="bottom", text=t, showarrow=False, font=dict(size=12.5, color=MUTE), xanchor="right")
        for l, v in zip(g.lang, g[col]): fig.add_annotation(x=x, xref="paper", y=l, text=f"{v:.2f}", showarrow=False, xanchor="right")
    fig.update_xaxes(visible=False, range=[0, 1.2*mx], domain=[0, .62]); fig.update_yaxes(showgrid=False, ticksuffix="  ")
    show(style(fig, 286, t=24))
with Rr.container(border=True, key="b"):
    w = pd.concat([C[C.source == eco].rename(columns={"destination": "p"})[["p", "weight"]], C[C.destination == eco].rename(columns={"source": "p"})[["p", "weight"]]])
    w["weight"] = w.weight.astype(float); w = w.groupby("p").weight.sum(); w = (w / w.sum()).nlargest(8).iloc[::-1]
    rr = R[(R.year == 2025) & (R.lang == lang)].set_index("eco").rca
    isp = [rr.get(p, 0) >= 1 for p in w.index]
    head("Collaboration partners", f"Share of {name(eco)}'s two-way collaboration, 2025.&nbsp; <span style='color:{BLUE}'>■</span> already a {lang} specialist &nbsp;<span style='color:{GREY}'>■</span> not yet")
    fig = go.Figure(go.Bar(x=w.values, y=[name(p) for p in w.index], orientation="h", marker_color=[BLUE if i else GREY for i in isp],
        text=[f"{v:.1%}" for v in w.values], textposition="outside", cliponaxis=False, hovertemplate="%{y}: %{x:.1%}<extra></extra>"))
    fig.update_xaxes(visible=False, range=[0, w.max()*1.2] if len(w) else None); fig.update_yaxes(showgrid=False, ticksuffix="  ")
    show(style(fig, 286))
L, Rr = st.columns(2)
with L.container(border=True, key="c"):
    head("RCA history", f"{lang} in {name(eco)}. Above the line means specialist")
    q = r[r.lang == lang].set_index("year").rca.reindex(range(2020, 2027)).fillna(0)
    x = [str(y) for y in range(2020, 2026)] + ["2026 H1"]
    fig = go.Figure(go.Scatter(x=x, y=q.values, mode="lines+markers+text", line=dict(color=BLUE, width=2.5), marker=dict(size=9, line=dict(color="#fff", width=2)),
        text=[f"{v:.2f}" for v in q.values], textposition="bottom center", cliponaxis=False, hovertemplate="%{x}: %{y:.2f}<extra></extra>"))
    lo, hi = min(q.min(), 1), max(q.max(), 1); pad = max((hi-lo)*.35, .05)
    fig.add_hline(y=1, line=dict(color=ORANGE, width=1.5, dash="dash"), annotation_text="Specialist threshold (RCA = 1)", annotation_position="top left", annotation_font=dict(size=12.5, color=MUTE))
    fig.update_yaxes(range=[lo-pad, hi+pad], showticklabels=False, showgrid=False); fig.update_xaxes(showgrid=False, type="category")
    show(style(fig, 226, l=4, r=20))
with Rr.container(border=True, key="e"):
    head("About the model", "AUC-ROC on 9,702 held-out pairs, and what drives the predictions (mean |SHAP|)")
    a, b = st.columns(2, gap="medium")
    m = [("Global trend", E["Tren"]["roc"]), ("Relatedness", E["Density"]["roc"]), ("LightGBM", E["LGBM"]["roc"])]
    fig = go.Figure(go.Bar(x=[i[1] for i in m], y=[i[0] for i in m], orientation="h", marker_color=[GREY, GREY, BLUE], text=[f"{i[1]:.2f}" for i in m], textposition="outside", cliponaxis=False, hovertemplate="%{y}: %{x:.3f}<extra></extra>"))
    fig.update_xaxes(visible=False, range=[0, 1.1]); fig.update_yaxes(showgrid=False, ticksuffix="  ")
    with a: show(style(fig, 226))
    lab = dict(rca="Current RCA", log_world_share="World share", momentum="Momentum", log_size="Community size", density="Density", ubiquity="Ubiquity", exposure_in="Inbound collab.", exposure_out="Outbound collab.", global_trend="Global trend", diversity="Diversity")
    s = pd.Series(E["shap"]).nlargest(6).iloc[::-1]
    fig = go.Figure(go.Bar(x=s.values, y=[lab[i] for i in s.index], orientation="h", marker_color=BLUE, text=[f"{v:.2f}" for v in s.values], textposition="outside", cliponaxis=False, hovertemplate="%{y}: %{x:.3f}<extra></extra>"))
    fig.update_xaxes(visible=False, range=[0, s.max()*1.35]); fig.update_yaxes(showgrid=False, ticksuffix="  ")
    with b: show(style(fig, 226))
st.markdown('<p class="f">Data: GitHub Innovation Graph (CC0-1.0), 2020 to 2026 H1. RCA compares a language\'s share in an economy with its world share; 0.00 means below the 100-developer reporting threshold. Read probabilities as a priority ranking, not a guarantee.</p>', unsafe_allow_html=True)
