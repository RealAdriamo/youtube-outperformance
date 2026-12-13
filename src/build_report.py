"""Build a self-contained, offline HTML presentation dashboard (no server)."""

from pathlib import Path
import html, json
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.offline import get_plotlyjs
from advanced import ROOT, OUT


def main():
    d = pd.read_csv(ROOT / "data/processed/videos_features.csv")
    p = pd.read_csv(OUT / "training_only_predictions.csv")
    b = pd.read_csv(OUT / "breakout_predictions.csv")
    o = pd.read_csv(OUT / "original_snapshot_test_metrics.csv")
    m = pd.read_csv(OUT / "training_only_test_metrics.csv")
    old = pd.read_csv(ROOT / "outputs/model_metrics.csv").iloc[0]
    w = m[m.selected].iloc[0]
    ow = o[o.selected].iloc[0]
    s = json.loads((OUT / "summary.json").read_text())
    now = pd.read_csv(OUT / "engagement_nowcast_metrics.csv").iloc[0]
    cb = pd.read_csv(OUT / "breakout_metrics.csv").iloc[1]
    budget = pd.read_csv(OUT / "review_budget.csv")
    importance = pd.read_csv(OUT / "grouped_importance.csv")
    patterns = pd.read_csv(OUT / "content_patterns.csv")
    ge = pd.read_csv(OUT / "sample_group_errors.csv")

    def chart(fig):
        fig.update_layout(
            template="plotly_white",
            font_family="Arial",
            font_color="#203047",
            margin=dict(l=40, r=20, t=55, b=40),
            paper_bgcolor="white",
            plot_bgcolor="white",
            height=390,
            legend_title_text="",
        )
        return fig.to_html(
            full_html=False,
            include_plotlyjs=False,
            config={"responsive": True, "displaylogo": False},
        )

    def tile(label, value, detail):
        return f'<div class="tile"><small>{label}</small><strong>{value}</strong><span>{detail}</span></div>'

    def section(name, desc, body, id):
        return f'<section id="{id}"><h2>{name}</h2><p class="lead">{desc}</p>{body}</section>'

    def pair(a, b):
        return (
            '<div class="pair"><div class="panel">'
            + a
            + '</div><div class="panel">'
            + b
            + "</div></div>"
        )

    def table(x):
        return x.to_html(
            index=False, float_format=lambda v: f"{v:.3f}", border=0, classes="data"
        )

    html_parts = []
    tiles = "".join(
        [
            tile(
                "Eligible library",
                f"{s['eligible_rows']:,}",
                "34 channels · 8 content groups",
            ),
            tile(
                "Balanced analysis",
                f"{len(d):,}",
                f"{int(d.breakout.sum())} original-definition breakouts",
            ),
            tile(
                "Original-target R²",
                f"{ow.r2:.3f}",
                f"vs {old.r2:.3f} initial random forest",
            ),
            tile("Training-only R²", f"{w.r2:.3f}", f'{s["test"]} held-out videos'),
        ]
    )
    hist = px.histogram(
        d,
        x="log_outperformance",
        nbins=45,
        title="Most videos cluster around typical performance",
        color_discrete_sequence=["#275f83"],
    )
    hist.add_vline(x=0, line_dash="dash")
    hist.add_vline(x=1, line_dash="dot", line_color="#b35c21")
    hist.update_xaxes(title="log₂(outperformance)")
    scat = px.scatter(
        d,
        x="view_count",
        y="outperformance_ratio",
        log_x=True,
        log_y=True,
        color="sample_group",
        hover_name="title",
        title="Raw popularity ≠ relative success",
    )
    scat.add_hline(y=1, line_dash="dash")
    scat.add_hline(y=2, line_dash="dot")
    scat.update_layout(showlegend=False)
    html_parts.append(
        section(
            "01 / Executive overview",
            "The business question: which videos outperform their creator’s normal results, and how can creators prioritize deeper investigation?",
            f'<div class="tiles">{tiles}</div>'
            + pair(chart(hist), chart(scat))
            + '<p class="callout"><b>Decision lens:</b> compare videos against a channel-specific median. 1× means typical performance, 2× is a breakout. Use the model to prioritize review, not to promise virality.</p>',
            "overview",
        )
    )
    dur = patterns[patterns.feature.eq("duration_band")].copy()
    dur["upper"] = dur.median_high - dur.median_ratio
    dur["lower"] = dur.median_ratio - dur.median_low
    group = patterns[patterns.feature.eq("sample_group")].copy()
    group["rate"] = group.breakout_rate * 100
    fig = px.bar(
        dur,
        x="level",
        y="median_ratio",
        error_y="upper",
        error_y_minus="lower",
        hover_data=["n", "channels"],
        title="Duration bands • median and 95% cluster interval",
        color_discrete_sequence=["#275f83"],
    )
    fig.add_hline(y=1, line_dash="dash")
    fig.update_xaxes(title="Minutes")
    fig.update_yaxes(title="Median ratio")
    fig2 = px.bar(
        group.sort_values("rate"),
        x="rate",
        y="level",
        orientation="h",
        hover_data=["n", "channels"],
        title="Breakout rates across content groups",
        color_discrete_sequence=["#b35c21"],
    )
    fig2.update_xaxes(title="Breakout rate (%)")
    fig2.update_yaxes(title="")
    html_parts.append(
        section(
            "02 / Content strategy",
            "Original snapshot definition, balanced sample. Intervals resample channels; differences are descriptive and may reflect creator mix or other confounders.",
            pair(chart(fig), chart(fig2))
            + table(
                patterns[
                    [
                        "feature",
                        "level",
                        "n",
                        "channels",
                        "median_ratio",
                        "breakout_rate",
                        "median_low",
                        "median_high",
                    ]
                ]
            ),
            "patterns",
        )
    )
    metrics = pd.DataFrame(
        [
            {
                "model": "Original random forest",
                "r2": old.r2,
                "mae": old.mae,
                "rmse": old.rmse,
            },
            {
                "model": "Upgraded ensemble (original target)",
                "r2": ow.r2,
                "mae": ow.mae,
                "rmse": ow.rmse,
            },
        ]
    )
    fig = px.bar(
        metrics,
        x="r2",
        y="model",
        orientation="h",
        title="Direct comparison • identical 352 test IDs and original target",
        color_discrete_sequence=["#275f83"],
    )
    fig.update_xaxes(range=[0, 0.17])
    fig.update_yaxes(title="")
    scatter = px.scatter(
        p,
        x="actual",
        y="prediction",
        hover_name="title",
        color="sample_group",
        title="Training-only model • predicted vs observed",
    )
    scatter.add_shape(
        type="line", x0=-5, y0=-5, x1=4, y1=4, line=dict(dash="dash", color="#7a8795")
    )
    scatter.update_layout(showlegend=False)
    scatter.update_xaxes(title="Observed log₂ ratio")
    scatter.update_yaxes(title="Predicted log₂ ratio")
    imp = px.bar(
        importance.sort_values("mae_increase"),
        x="mae_increase",
        y="feature_group",
        orientation="h",
        title="Grouped permutation importance",
        color_discrete_sequence=["#275f83"],
    )
    imp.update_yaxes(title="")
    imp.update_xaxes(title="Increase in MAE after shuffle")
    err = px.bar(
        ge.sort_values("mae"),
        x="mae",
        y="sample_group",
        orientation="h",
        hover_data=["n", "baseline_mae"],
        title="Model error by content group",
        color_discrete_sequence=["#b35c21"],
    )
    err.update_yaxes(title="")
    html_parts.append(
        section(
            "03 / Model evaluation",
            "Model selection used the earlier 289-video validation partition. The original test set has been used previously, so new independent data is still needed.",
            pair(chart(fig), chart(scatter))
            + table(metrics)
            + "<h3>Training-only reference: all candidates</h3>"
            + table(m.sort_values("mae"))
            + pair(chart(imp), chart(err))
            + f'<p class="callout"><b>Uncertainty:</b> the training-only model reduces MAE by {s["paired_mae_gain"]:.3f} vs zero; paired channel-bootstrap 95% interval [{s["paired_gain_cluster_bootstrap_95"][0]:.3f}, {s["paired_gain_cluster_bootstrap_95"][1]:.3f}]. Approximate 80% prediction ranges covered {s["strict_interval_coverage"]:.1%} of the held-out rows. Not guaranteed coverage.</p>',
            "models",
        )
    )
    f = px.line(
        budget,
        x="review_fraction",
        y="recall",
        markers=True,
        title="How much review effort captures how many breakouts?",
        color_discrete_sequence=["#275f83"],
    )
    f.add_shape(
        type="line", x0=0, y0=0, x1=1, y1=1, line=dict(dash="dash", color="gray")
    )
    f.update_xaxes(tickformat=".0%", title="Share of videos reviewed")
    f.update_yaxes(tickformat=".0%", title="Share of actual breakouts captured")
    l = px.bar(
        budget,
        x=budget.review_fraction.map(lambda x: f"{x:.0%}"),
        y="lift",
        title="Precision lift vs random review",
        color_discrete_sequence=["#b35c21"],
    )
    l.update_xaxes(title="Review budget")
    l.add_hline(y=1, line_dash="dash")
    l.update_yaxes(title="Lift (×)")
    html_parts.append(
        section(
            "04 / Breakout prioritization",
            "An imbalanced classification problem: 27 of 352 test videos reach 2× their training-only reference. The goal is to surface candidates for human review.",
            f'<div class="tiles">{tile("ROC AUC",f"{cb.roc_auc:.3f}","Ranking discrimination")}{tile("Average precision",f"{cb.average_precision:.3f}","vs 0.077 prevalence")}{tile("Top 10% lift",f"{budget.iloc[1].lift:.2f}×","10 of 27 breakouts captured")}{tile("Decision threshold",f"{cb.threshold:.2f}","Chosen on validation")}</div>'
            + pair(chart(f), chart(l))
            + table(budget)
            + f'<p class="callout"><b>Separate diagnostic:</b> same-snapshot likes and comments improve engagement-based estimation to R² {now.r2:.3f}. This is post-publication estimation, NOT an upload-time forecast.</p>',
            "breakouts",
        )
    )
    # New experiments are reported separately, retaining the validated primary metadata model.
    km = pd.read_csv(OUT / "kernel_validation_metrics.csv")
    kt = pd.read_csv(OUT / "kernel_test_metrics.csv")
    sm = pd.read_csv(OUT / "similarity_test_metrics.csv")
    em = pd.read_csv(OUT / "engagement_upgrade_test.csv")
    ep = pd.read_csv(OUT / "engagement_upgrade_predictions.csv")
    win = em[em.selected].iloc[0]
    ep = (
        ep[["video_id", "actual", win.model]]
        .rename(columns={win.model: "prediction"})
        .merge(p[["video_id", "title", "sample_group"]], on="video_id")
    )
    a = px.scatter(
        ep,
        x="actual",
        y="prediction",
        color="sample_group",
        hover_name="title",
        title="Post-publication estimator • predicted vs observed",
    )
    lo = min(ep.actual.min(), ep.prediction.min()) - 0.1
    hi = max(ep.actual.max(), ep.prediction.max()) + 0.1
    a.add_shape(
        type="line", x0=lo, y0=lo, x1=hi, y1=hi, line=dict(color="#7a8795", dash="dash")
    )
    a.update_xaxes(range=[lo, hi])
    a.update_yaxes(range=[lo, hi], scaleanchor="x", scaleratio=1)
    a.update_layout(showlegend=False)
    z = pd.concat(
        [
            p[["actual", "prediction"]].assign(model="Metadata ensemble"),
            ep[["actual", "prediction"]].assign(model="Engagement estimator"),
        ]
    )
    z = z.melt(id_vars="model", var_name="Series", value_name="Log₂ ratio")
    f = px.histogram(
        z,
        x="Log₂ ratio",
        color="Series",
        facet_row="model",
        barmode="overlay",
        opacity=0.65,
        nbins=35,
        title="Observed and predicted distributions",
    )
    html_parts.append(
        section(
            "Regression diagnostic extension",
            "The primary metadata ensemble remains unchanged: new metadata candidates did not consistently outperform it on validation. The engagement estimator is a separate same-snapshot task, not an upload-time forecast.",
            pair(chart(a), chart(f))
            + f'<p class="callout"><b>Post-publication estimation:</b> R² {win.r2:.3f}; MAE {win.mae:.3f}; prediction SD {win.prediction_std:.3f} versus observed SD {ep.actual.std():.3f}. Uses likes/comments.</p>'
            + "<h3>Historical similarity candidates</h3>"
            + table(sm)
            + "<h3>Kernel validation candidates</h3>"
            + table(km)
            + "<h3>Kernel test candidates (reused test set)</h3>"
            + table(kt)
            + "<h3>Engagement model comparison</h3>"
            + table(em),
            "diagnostics",
        )
    )
    # A lightweight browser-only data explorer; no external resources or server.
    records = (
        d[
            [
                "channel_title",
                "sample_group",
                "title",
                "video_id",
                "view_count",
                "duration_minutes",
                "outperformance_ratio",
                "breakout",
            ]
        ]
        .to_json(orient="records", force_ascii=False)
        .replace("</", "<\\/")
    )
    explorer = """<div class="controls"><label>Content group<select id="group"><option value="">All groups</option></select></label><label>Channel<select id="channel"><option value="">All channels</option></select></label><label>Title contains<input id="search" placeholder="Search videos"></label><label>Sort<select id="sort"><option value="outperformance_ratio">Relative performance</option><option value="view_count">Raw views</option><option value="duration_minutes">Duration</option></select></label><button id="download">Export CSV</button></div><div id="explorer_stats" class="tiles"></div><div id="explorer_chart" style="height:420px"></div><p id="explorer_count"></p><div class="scroll"><table class="data"><thead><tr><th>Channel</th><th>Title</th><th>Views</th><th>Ratio</th><th>Minutes</th></tr></thead><tbody id="rows"></tbody></table></div>"""
    html_parts.append(
        section(
            "05 / Interactive video explorer",
            "Filter the original balanced sample and export the selected rows. All charts and records work offline.",
            explorer,
            "explorer",
        )
    )
    html_parts.append(
        section(
            "06 / Method and next steps",
            "Data snapshot: September 10, 2026. Eligibility: 90–730 days old, ≥3 minutes, at least 20 eligible videos per retained channel; no new API requests.",
            f'<div class="panel"><h3>Evaluation design</h3><p>Original benchmark: earlier per-channel videos form training, 289 later videos form validation, 352 latest sample videos form test. Expanded training draws only older eligible videos. Train-only references use {s["refit_expanded"]:,} older eligible videos. Text vectorizers are fitted on training only. Classifier threshold and ensemble selection use validation. No held-out view count, likes or comments enter metadata features.</p><h3>Limits and follow-up</h3><p>Counts are one cumulative snapshot, not views at a common age or as of upload. Metadata may have changed after publication; training-only baselines fix test-row leakage but not retrospective timing. The model is restricted to sampled established creators; results do not generalize to all channels. Same-snapshot engagement is a separate task. Obtain longitudinal 7/30/90-day snapshots, validate on an unseen later cohort, and use controlled title/thumbnail experiments to establish causality.</p><p>Run the Streamlit dashboard for the live scenario lab, or use <code>python src/scenario.py</code> for an offline scoring demonstration.</p></div>',
            "method",
        )
    )
    css = """*{box-sizing:border-box}body{margin:0;background:#f4f6fa;color:#203047;font:15px Arial,sans-serif}header{background:#162b43;color:white;padding:48px max(24px,calc((100vw - 1240px)/2));}header h1{font-size:40px;margin:8px 0 12px}header p{color:#cbd9e8;max-width:800px;line-height:1.5}small{font-size:12px;letter-spacing:.07em;text-transform:uppercase}nav{position:sticky;top:0;background:#fff;border-bottom:1px solid #d8e1eb;padding:16px;z-index:10;display:flex;justify-content:center;gap:25px;flex-wrap:wrap}nav a{color:#275f83;text-decoration:none;font-weight:bold}main{max-width:1240px;margin:auto;padding:0 22px 50px}section{padding-top:35px;scroll-margin-top:65px}h2{font-size:25px;margin:0 0 8px}.lead{color:#5b6c7e;line-height:1.55}.tiles{display:grid;grid-template-columns:repeat(4,1fr);gap:14px;margin:18px 0}.tile,.panel{background:#fff;border:1px solid #dbe3ec;border-radius:12px;padding:16px;min-width:0}.tile strong{display:block;font-size:30px;margin:12px 0;color:#163a58}.tile span{color:#617185;font-size:13px}.pair{display:grid;grid-template-columns:1fr 1fr;gap:16px;margin:18px 0}.callout{background:#e9eff6;border-left:4px solid #275f83;padding:16px;line-height:1.55}.data{border-collapse:collapse;width:100%;background:#fff;margin:16px 0;font-size:13px}.data td,.data th{padding:10px;text-align:left;border-bottom:1px solid #e0e6ee}.data th{background:#e8eef5}.scroll{overflow:auto;max-height:560px}.controls{display:flex;gap:12px;flex-wrap:wrap;align-items:end}.controls label{display:flex;flex-direction:column;gap:6px;font-size:12px}.controls input,.controls select,.controls button{padding:10px;border:1px solid #bac8d7;border-radius:5px;background:white;color:#203047}.controls button{background:#275f83;color:white;cursor:pointer}footer{text-align:center;color:#6c7886;padding:20px}.panel p{line-height:1.65}@media(max-width:850px){.pair,.tiles{grid-template-columns:1fr 1fr}nav{position:static}.data{font-size:11px}}@media(max-width:600px){.pair,.tiles{grid-template-columns:1fr}header h1{font-size:30px}}"""
    js = r"""const data=RECORDS;const $=id=>document.getElementById(id);const group=$('group'),channel=$('channel');const fmt=new Intl.NumberFormat();function options(el,values){const current=el.value;el.replaceChildren(new Option('All '+(el.id==='group'?'groups':'channels'),''));for(const v of values)el.add(new Option(v,v));if(values.includes(current))el.value=current}options(group,[...new Set(data.map(x=>x.sample_group))].sort());function channels(){options(channel,[...new Set(data.filter(x=>!group.value||x.sample_group===group.value).map(x=>x.channel_title))].sort())}channels();let selected=[];function render(){let q=$('search').value.toLowerCase(),sort=$('sort').value;selected=data.filter(x=>(!group.value||x.sample_group===group.value)&&(!channel.value||x.channel_title===channel.value)&&x.title.toLowerCase().includes(q)).sort((a,b)=>b[sort]-a[sort]);let ratios=selected.map(x=>x.outperformance_ratio).sort((a,b)=>a-b),n=ratios.length,med=n?(ratios[Math.floor((n-1)/2)]+ratios[Math.floor(n/2)])/2:0;let rate=n?selected.reduce((a,b)=>a+b.breakout,0)/n:0;$('explorer_stats').innerHTML=[['Videos',fmt.format(n)],['Median ratio',n?med.toFixed(2)+'×':'—'],['Breakout rate',n?(100*rate).toFixed(1)+'%':'—']].map(x=>'<div class="tile"><small>'+x[0]+'</small><strong>'+x[1]+'</strong></div>').join('');Plotly.react('explorer_chart',[{x:selected.map(x=>x.duration_minutes),y:selected.map(x=>x.outperformance_ratio),text:selected.map(x=>x.title),type:'scatter',mode:'markers',marker:{color:'#275f83',opacity:.65,size:7},hovertemplate:'%{text}<br>%{x:.1f} min<br>%{y:.2f}×<extra></extra>'}],{margin:{t:30,l:60,r:20,b:55},xaxis:{title:'Duration (minutes)'},yaxis:{title:'Outperformance ratio',type:'log'},shapes:[{type:'line',xref:'paper',x0:0,x1:1,y0:1,y1:1,line:{dash:'dash',color:'#8899aa'}}]},{responsive:true,displaylogo:false});$('rows').replaceChildren();for(const x of selected.slice(0,200)){const tr=document.createElement('tr');for(const v of [x.channel_title,x.title,fmt.format(x.view_count),x.outperformance_ratio.toFixed(2)+'×',x.duration_minutes.toFixed(1)]){const td=document.createElement('td');td.textContent=v;tr.append(td)}$('rows').append(tr)}$('explorer_count').textContent=`Showing ${Math.min(200,n)} of ${n} selected records; export includes all.`}group.onchange=()=>{channels();render()};channel.onchange=render;$('search').oninput=render;$('sort').onchange=render;$('download').onclick=()=>{const cols=['video_id','channel_title','sample_group','title','view_count','duration_minutes','outperformance_ratio','breakout'];function quote(v){let s=String(v??'');if(/^[=+@-]/.test(s))s="'"+s;return '"'+s.replaceAll('"','""')+'"'}const csv=[cols.join(','),...selected.map(x=>cols.map(c=>quote(x[c])).join(','))].join('\n');const u=URL.createObjectURL(new Blob([csv],{type:'text/csv'}));const a=document.createElement('a');a.href=u;a.download='outperformance_filtered.csv';a.click();URL.revokeObjectURL(u)};render();""".replace(
        "RECORDS", records
    )
    nav = "".join(
        f'<a href="#{id}">{label}</a>'
        for id, label in [
            ("overview", "Overview"),
            ("patterns", "Content patterns"),
            ("models", "Models"),
            ("diagnostics", "Diagnostics"),
            ("breakouts", "Breakouts"),
            ("explorer", "Explore"),
            ("method", "Method"),
        ]
    )
    doc = (
        '<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>YouTube Outperformance Lab</title><style>'
        + css
        + "</style><script>"
        + get_plotlyjs()
        + "</script></head><body><header><small>BUSI 405 / FINAL PROJECT / SEPTEMBER 2026 DATA</small><h1>YouTube Outperformance Lab</h1><p>Channel-relative analytics, stronger predictive benchmarks, and a practical review workflow for content strategy.</p></header><nav>"
        + nav
        + "</nav><main>"
        + "".join(html_parts)
        + "</main><footer>Offline analytical dashboard • Original data snapshot preserved • Exploratory evidence, not causal recommendations</footer><script>"
        + js
        + "</script></body></html>"
    )
    (ROOT / "dashboard" / "report.html").write_text(doc, encoding="utf-8")
    print("Offline dashboard generated.")


if __name__ == "__main__":
    main()
