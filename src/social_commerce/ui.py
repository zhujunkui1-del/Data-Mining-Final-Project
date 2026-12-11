from html import escape

import altair as alt
import streamlit as st


def chrome(title, accent):
    st.set_page_config(page_title=title, layout="wide", initial_sidebar_state="expanded")
    st.markdown(f"""
    <style>
    :root {{ --study-accent: {accent}; }}
    header[data-testid="stHeader"] {{
        background: var(--secondary-background-color);
        border-bottom: 1px solid rgba(128, 145, 166, .25);
    }}
    header[data-testid="stHeader"]::before {{
        content: "{escape(title)}"; position: absolute; left: 50%; top: 50%;
        transform: translate(-50%, -50%); font-weight: 700; pointer-events: none;
        max-width: 58vw; white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
    }}
    [data-testid="stAppDeployButton"] {{ display: none; }}
    .block-container {{ max-width: 1230px; padding-top: 4.5rem; padding-bottom: 3rem; }}
    .study-head {{
        padding: 1rem 0 1.15rem; border-bottom: 1px solid rgba(128,145,166,.28);
        margin-bottom: 1.25rem;
    }}
    .study-head h1 {{ font-size: clamp(1.65rem, 3.4vw, 2.7rem); margin: .15rem 0 .45rem; }}
    .study-kicker {{ color: var(--study-accent); font-weight: 700; font-size: .86rem; }}
    .study-head p {{ margin: 0; max-width: 58rem; line-height: 1.7; }}
    .study-note {{
        margin: .2rem 0 1rem; padding: .8rem 1rem; border-left: 3px solid var(--study-accent);
        background: var(--secondary-background-color); line-height: 1.65;
    }}
    [data-testid="stMetric"] {{
        background: var(--secondary-background-color); border: 1px solid rgba(128,145,166,.25);
        border-radius: 9px; padding: .8rem 1rem;
    }}
    </style>
    """, unsafe_allow_html=True)


def heading(question, explanation, context=""):
    st.markdown(
        f'<div class="study-head"><div class="study-kicker">{escape(context)}</div>'
        f'<h1>{escape(question)}</h1><p>{escape(explanation)}</p></div>',
        unsafe_allow_html=True,
    )


def note(text):
    st.markdown(f'<div class="study-note">{escape(text)}</div>', unsafe_allow_html=True)


def story_chart(frame, category, value, color, percent=False, group=None):
    order = frame[category].drop_duplicates().tolist()
    fmt = ".1%" if percent else ".3f"
    chart = alt.Chart(frame).mark_bar(color=color, cornerRadiusTopLeft=3,
                                     cornerRadiusTopRight=3, size=36).encode(
        x=alt.X(f"{category}:N", sort=order, axis=alt.Axis(title=None, labelAngle=0, labelLimit=0)),
        y=alt.Y(f"{value}:Q", axis=alt.Axis(format=fmt), scale=alt.Scale(zero=True)),
        tooltip=[category, alt.Tooltip(f"{value}:Q", format=fmt)],
    )
    if group:
        chart = chart.encode(
            xOffset=f"{group}:N",
            color=alt.Color(f"{group}:N", scale=alt.Scale(range=[color, "#8093ab"]),
                            legend=alt.Legend(orient="bottom", title=None)),
            tooltip=[category, group, alt.Tooltip(f"{value}:Q", format=fmt)],
        )
    st.altair_chart(chart.properties(height=255), use_container_width=True)
