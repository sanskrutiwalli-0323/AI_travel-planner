import ast
import html
import json
import re
import uuid
from datetime import date, timedelta

import streamlit as st
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.types import Command

from config import get_llm
from graph import AGENT_ORDER, app

st.set_page_config(page_title="AI Travel Planner", page_icon="✈️", layout="wide",
                   initial_sidebar_state="collapsed")

# ---------------------------------------------------------------- styling
CSS = """<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');
html,body,[class*="css"],.stApp{font-family:'Plus Jakarta Sans',sans-serif}
:root{--bg:#0e1020;--card:#171a33;--ink:#eef0ff;--mut:#a5abd0;--line:#2b2f58;--soft:#222650;--b:#6c8cff;--p:#a779ff}
#MainMenu,header,footer,[data-testid="stSidebar"],[data-testid="collapsedControl"]{display:none!important}
.stApp,[data-testid="stAppViewContainer"],[data-testid="stMain"]{background:var(--bg)!important}
.block-container{max-width:1180px;padding:1rem 1.2rem 4rem}
[data-testid="stMarkdownContainer"]{color:var(--ink)}
.stApp :is(p,li,label,h1,h2,h3,h4,h5,td,th,summary,small,span,strong,em,code){color:var(--ink)!important}
.stApp a{color:#9db4ff!important}
.stApp .muted,.stApp .card p,.stApp .dest p,.stApp .metric small,.stApp .step small,.stApp [data-testid="stCaptionContainer"] *{color:var(--mut)!important}
.stApp .price{color:#9db4ff!important;font-weight:700}
.stApp .chip{color:#c9b3ff!important}
.stApp .hero *{color:#fff!important}
h1,h2,h3{letter-spacing:-.02em}
.brand{font-weight:800;font-size:1.25rem;color:var(--ink);padding-top:.35rem}.stApp .brand span{color:var(--p)!important}
.stButton>button,.stFormSubmitButton>button,.stDownloadButton>button{border-radius:999px;font-weight:600;background:var(--card);
 border:1px solid var(--line);padding:.55rem 1.3rem;transition:all .2s}
.stButton>button:hover,.stDownloadButton>button:hover{border-color:var(--p);transform:translateY(-1px)}
button[kind="primary"],button[data-testid="stBaseButton-primary"],button[data-testid="stBaseButton-primaryFormSubmit"]{
 background:linear-gradient(135deg,#3b4fd8,#7c3aed)!important;border:0!important;box-shadow:0 8px 20px rgba(124,58,237,.35)}
input,textarea,[data-baseweb="input"],[data-baseweb="base-input"],[data-baseweb="textarea"],[data-baseweb="select"]>div{
 background:var(--card)!important;color:var(--ink)!important;border-color:var(--line)!important}
[data-baseweb="input"],[data-baseweb="textarea"],[data-baseweb="select"]>div{border:1px solid var(--line)!important;border-radius:12px!important}
::placeholder{color:var(--mut)!important;opacity:1}
[data-testid="stNumberInput"] button{background:var(--soft)!important}
[data-baseweb="popover"],[data-baseweb="calendar"],[data-baseweb="menu"]{background:var(--card)!important}
[data-testid="stForm"]{border:1px solid var(--line)!important;border-radius:20px!important;background:var(--card)!important}
[data-testid="stAlert"]{background:var(--soft)!important;border:1px solid var(--line);border-radius:14px}
[data-testid="stExpander"]{border:1px solid var(--line)!important;border-left:4px solid var(--p)!important;border-radius:16px!important;background:var(--card)}
[data-testid="stExpander"] summary{background:var(--card)!important}
[data-testid="stVerticalBlockBorderWrapper"]{border-radius:20px}
.stTabs [data-baseweb="tab"]{font-weight:600;padding:10px 16px}
.stApp .stTabs [aria-selected="true"] p{color:#c9b3ff!important}
.hero{border-radius:28px;padding:84px 56px;margin:.5rem 0 1rem;
 background:linear-gradient(105deg,rgba(14,16,60,.93),rgba(109,63,209,.55)),url(HERO) center/cover,#1e2a78}
.hero h1{font-size:3.2rem;font-weight:800;line-height:1.1;margin:0 0 14px;max-width:620px}
.hero p{font-size:1.1rem;max-width:520px;opacity:.92;margin:0}
.card{background:var(--card);border:1px solid var(--line);border-radius:20px;padding:20px;box-shadow:0 6px 22px rgba(0,0,0,.25);
 transition:transform .2s,box-shadow .2s;height:100%}
.card:hover{transform:translateY(-4px);box-shadow:0 14px 30px rgba(0,0,0,.4)}
.card h4{margin:.2rem 0 .3rem}.card p,.muted{font-size:.92rem;margin:0}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));gap:18px;margin:.6rem 0 1rem}
.dest{border-radius:20px;overflow:hidden;border:1px solid var(--line);background:var(--card);transition:transform .2s}
.dest:hover{transform:translateY(-4px)}
.img{height:150px;background-size:cover;background-position:center;background-color:#2a2d5c}
.dest .t{padding:14px 16px}
.chip{display:inline-block;background:var(--soft);border-radius:999px;padding:3px 11px;font-size:.78rem;font-weight:600;margin:2px 4px 2px 0}
.flow{display:flex;flex-wrap:wrap;gap:10px;align-items:stretch;margin:.4rem 0 1rem}
.step{flex:1 1 105px;border:1.5px solid var(--line);border-radius:16px;padding:12px 8px;text-align:center;background:var(--card)}
.step b{display:block;font-size:.85rem;color:var(--ink)}.step small{font-size:.72rem}.step .e{font-size:1.4rem}
.step.done{border-color:#22c55e;background:#10291c}.step.failed{border-color:#ef4444;background:#35141a}
.step.running{border-color:var(--p);background:var(--soft);animation:pulse 1.2s infinite}
.step.waiting{border-color:#f59e0b;background:#33280f}.step.skipped{opacity:.45}
@keyframes pulse{50%{box-shadow:0 0 0 6px rgba(167,121,255,.2)}}
@media(prefers-reduced-motion:reduce){.step.running{animation:none}}
.metric{background:var(--soft);border-radius:16px;padding:16px}.metric small{font-size:.8rem}
.metric div{font-size:1.5rem;font-weight:800;color:var(--ink)}
.bar{background:#2a2e5c;border-radius:99px;height:12px;overflow:hidden}
.bar i{display:block;height:100%;background:linear-gradient(90deg,#3b4fd8,#a779ff);border-radius:99px}
.tw{overflow-x:auto;margin:.5rem 0 1rem;border:1px solid var(--line);border-radius:16px}
.tbl{width:100%;border-collapse:collapse;font-size:.92rem;background:var(--card)}
.tbl th{background:var(--soft);text-align:left;padding:12px 14px;font-weight:700;white-space:nowrap}
.tbl td{padding:12px 14px;border-top:1px solid var(--line);vertical-align:top}
.tbl tr:hover td{background:var(--soft)}
@media(max-width:700px){.hero{padding:48px 26px}.hero h1{font-size:2.1rem}}
</style>"""
HERO_IMG = "https://images.unsplash.com/photo-1493976040374-85c8e12f0c0e?auto=format&fit=crop&w=1600&q=70"
st.markdown(CSS.replace("HERO", HERO_IMG), unsafe_allow_html=True)

DESTS = [
    ("Tokyo, Japan", "Neon cities and quiet temples", "photo-1540959733332-eab4deabeeaf"),
    ("Bali, Indonesia", "Beaches, rice terraces, culture", "photo-1537996194471-e657df975ab4"),
    ("Paris, France", "Art, cafés and the Seine", "photo-1502602898657-3e91760cbb34"),
    ("Dubai, UAE", "Skylines and desert escapes", "photo-1512453979798-5ea266f8880c"),
]
NODES = [("supervisor", "Supervisor", "🧭"), ("flight_agent", "Flights", "✈️"), ("hotel_agent", "Hotels", "🏨"),
         ("weather_agent", "Weather", "🌦️"), ("currency_agent", "Currency", "💱"), ("budget_agent", "Budget", "💰"),
         ("itinerary_agent", "Itinerary", "🗓️"), ("human_approval", "Your approval", "✅"),
         ("final_response", "Final plan", "🎉")]
STATUS_LABEL = {"pending": "Pending", "running": "Processing", "done": "Completed", "failed": "Failed",
                "skipped": "Not needed", "waiting": "Awaiting you"}


def H(s):  # collapse HTML so markdown never treats indentation as a code block
    return "".join(line.strip() for line in s.splitlines())


def esc(x):
    return html.escape(str(x))


# ---------------------------------------------------------------- session
ss = st.session_state
ss.setdefault("page", "Home")
ss.setdefault("user_id", "demo_user")
ss.setdefault("trips", [])
ss.setdefault("result", None)
ss.setdefault("status", {})
ss.setdefault("interrupt", None)
ss.setdefault("error", None)
ss.setdefault("blocked", None)
ss.setdefault("form", {"origin": "", "dest": "", "dep": date.today() + timedelta(days=30),
                       "ret": date.today() + timedelta(days=37), "trav": 2, "budget": 200000,
                       "style": "Budget", "prefs": ""})


def fresh_status():
    return {n: "pending" for n, _, _ in NODES}


def go(page):
    ss.page = page


def quick_start(dest):
    """Home-page destination click: prefill the destination and start the agents immediately."""
    f = ss.form
    f["dest"] = dest
    if f["dep"] < date.today() or f["ret"] <= f["dep"]:
        f["dep"], f["ret"] = date.today() + timedelta(days=30), date.today() + timedelta(days=37)
    ss.result, ss.interrupt, ss.error, ss.blocked = None, None, None, None
    ss.autostart = True
    ss.page = "Plan Your Trip"


# ---------------------------------------------------------------- parsing helpers
def parse_blob(text):
    """Best-effort parse of MCP/LLM output that is really JSON / a Python repr."""
    s = str(text or "")
    cands = [s]
    for m in re.finditer(r"text=(['\"])(.*?)\1,\s*annotations", s, re.S):
        try:
            cands.append(m.group(2).encode().decode("unicode_escape"))
        except Exception:
            cands.append(m.group(2))
    for c in cands:
        c = c.strip()
        for sub in (c, c[c.find("{"): c.rfind("}") + 1] if "{" in c else "",
                    c[c.find("["): c.rfind("]") + 1] if "[" in c else ""):
            if not sub:
                continue
            for loader in (json.loads, ast.literal_eval):
                try:
                    obj = loader(sub)
                    if isinstance(obj, (dict, list)):
                        return obj
                except Exception:
                    pass
    return None


def unwrap(obj):
    """Recursively parse JSON/dict strings nested inside parsed MCP output."""
    if isinstance(obj, str):
        t = obj.strip()
        if t[:1] in ("{", "["):
            for loader in (json.loads, ast.literal_eval):
                try:
                    return unwrap(loader(t))
                except Exception:
                    pass
        return obj
    if isinstance(obj, dict):
        return {k: unwrap(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [unwrap(v) for v in obj]
    return obj


def _flat(c):
    return re.sub(r"\s+", " ", str(c))


def html_table(headers, rows):
    th = "".join("<th>" + esc(h) + "</th>" for h in headers)
    body = "".join("<tr>" + "".join("<td>" + _flat(c) + "</td>" for c in row) + "</tr>" for row in rows)
    return '<div class="tw"><table class="tbl"><thead><tr>' + th + "</tr></thead><tbody>" + body + "</tbody></table></div>"


def dicts_with(obj, key):
    out = []
    if isinstance(obj, dict):
        if key in obj:
            out.append(obj)
        for v in obj.values():
            out += dicts_with(v, key)
    elif isinstance(obj, list):
        for v in obj:
            out += dicts_with(v, key)
    return out


def first_val(obj, pats):
    if isinstance(obj, dict):
        for k, v in obj.items():
            if any(p in k.lower() for p in pats) and isinstance(v, (str, int, float)):
                return v
        for v in obj.values():
            r = first_val(v, pats)
            if r is not None:
                return r
    elif isinstance(obj, list):
        for v in obj:
            r = first_val(v, pats)
            if r is not None:
                return r
    return None


def pretty(text):
    """Turn structured blobs into readable markdown; leave normal prose alone."""
    obj = unwrap(parse_blob(text))
    if obj is None:
        return re.sub(r"<br\s*/?>", "; ", str(text or "")).strip()

    def flat(o, d=0):
        pad = "  " * d
        if isinstance(o, dict):
            return "\n".join(f"{pad}- **{str(k).replace('_', ' ').title()}:** "
                             + (flat(v, d + 1) if isinstance(v, (dict, list)) else str(v)) for k, v in o.items())
        if isinstance(o, list):
            return "\n" + "\n".join(f"{pad}- " + flat(v, d + 1).lstrip() for v in o[:12])
        return str(o)

    return flat(obj)


def highlights(text, mapping):
    out = {}
    for line in str(text).splitlines():
        low = line.lower()
        for label, keys in mapping.items():
            if label not in out and any(k in low for k in keys) and 8 < len(line) < 220:
                out[label] = re.sub(r"[*#_`>-]+", "", line).strip()
    return out


def split_days(md):
    parts = re.split(r"(?im)^\s*(?:#{1,6}\s*|\*\*)\s*(day\s*\d+[^\n]*)$", md or "")
    days = [(re.sub(r"[*:#]+", "", parts[i]).strip(), parts[i + 1].strip()) for i in range(1, len(parts) - 1, 2)]
    return (parts[0].strip() if parts else ""), days


CATS = {"Flights": ["flight", "airfare"], "Hotels": ["hotel", "accommodation", "stay"], "Food": ["food", "meal", "dining"],
        "Local transport": ["transport", "metro", "rail pass", "taxi"],
        "Sightseeing": ["sightseeing", "activit", "attraction", "entry"]}


def parse_budget(text):
    found = {}
    for line in str(text).splitlines():
        low = line.lower()
        if "total" in low:
            continue
        for cat, keys in CATS.items():
            if cat in found:
                continue
            pos = min([low.find(k) for k in keys if k in low] or [-1])
            if pos < 0:
                continue
            nums = [float(n.replace(",", "")) for n in re.findall(r"\d[\d,]*\.?\d*", line[pos:]) if float(n.replace(",", "") or 0) >= 100]
            if nums:
                found[cat] = (nums[0] + nums[1]) / 2 if len(nums) > 1 and nums[1] > nums[0] else nums[0]
    return found


def parse_currency(text):
    t = str(text or "")
    if "Currency Conversion Result" not in t:
        return None
    g = lambda p: (re.search(p, t) or [None, None])[1]
    try:
        m = re.search(r"Original Amount:\s*([\d.,]+)\s*([A-Z]{3})", t)
        r = re.search(r"1\s*([A-Z]{3})\s*=\s*([\d.,]+)\s*([A-Z]{3})", t)
        c = re.search(r"Converted Amount:\s*([\d.,]+)\s*([A-Z]{3})", t)
        return {"amt": m[1], "frm": r[1], "rate": float(r[2].replace(",", "")), "to": r[3], "conv": c[1],
                "date": g(r"Rate Date:\s*(.+)"), "src": g(r"Source:\s*(.+)"), "why": g(r"Reason:\s*(.+)")}
    except Exception:
        return None


# ---------------------------------------------------------------- reusable components
def pipeline_html(status):
    steps = []
    for n, label, emoji in NODES:
        s = status.get(n, "pending")
        icon = {"done": "✓", "failed": "✕"}.get(s, emoji)
        steps.append(f'<div class="step {s}"><div class="e">{icon}</div><b>{label}</b><small>{STATUS_LABEL[s]}</small></div>')
    return H('<div class="flow"><div class="step done"><div class="e">💬</div><b>Your request</b><small>Received</small></div>'
             + "".join(steps) + "</div>")


def metric(label, value):
    return f'<div class="metric"><small>{esc(label)}</small><div>{esc(value)}</div></div>'


def fmt(n):
    return f"₹{n:,.0f}"


def build_query(f):
    nights = max((f["ret"] - f["dep"]).days, 1)
    frm = f" from {f['origin'].strip()}" if f["origin"].strip() else ""
    q = (f"Plan a {nights + 1}-day trip{frm} to {f['dest']} for {f['trav']} traveller(s). "
         f"Departure date: {f['dep'].isoformat()}. Return date: {f['ret'].isoformat()}. "
         f"Total budget: Rs. {f['budget']:,} INR. Travel style: {f['style']}.")
    return q + (f" Preferences: {f['prefs'].strip()}" if f["prefs"].strip() else "")


# ---------------------------------------------------------------- backend execution (real agent states)
def execute(payload, resume=False):
    cfg = {"configurable": {"thread_id": ss.thread_id}}
    ph = st.empty()
    ss.error, ss.interrupt = None, None
    if not resume:
        ss.status["supervisor"] = "running"
    else:
        ss.status["human_approval"] = "running"
    ph.markdown(pipeline_html(ss.status), unsafe_allow_html=True)
    try:
        stop = False
        for chunk in app.stream(payload, config=cfg, stream_mode="updates"):
            for node, upd in chunk.items():
                if node == "__interrupt__":
                    ss.interrupt = node and chunk[node][0].value
                    ss.status["human_approval"] = "waiting"
                    continue
                upd = upd or {}
                ss.status[node] = "done"
                ss.result.update({k: v for k, v in upd.items() if k not in ("messages", "llm_calls")})
                if node == "supervisor":
                    sel = upd.get("selected_agents", [])
                    if not sel and upd.get("final_response"):  # guardrail rejected the request
                        ss.blocked = upd["final_response"]
                        ss.status = {k: ("done" if k == "supervisor" else "skipped") for k in ss.status}
                        stop = True
                        break
                    for a in AGENT_ORDER:
                        if a not in sel:
                            ss.status[a] = "skipped"
                nxt = next((n for n, _, _ in NODES if ss.status[n] == "pending"), None)
                if nxt and not ss.interrupt:
                    ss.status[nxt] = "running"
                ph.markdown(pipeline_html(ss.status), unsafe_allow_html=True)
            if stop:
                break
    except Exception as e:
        ss.error = str(e)
        ss.status = {k: ("failed" if v == "running" else v) for k, v in ss.status.items()}
    finally:
        if ss.result and not ss.blocked:
            trip = {"thread": ss.thread_id, "form": dict(ss.form), "result": dict(ss.result),
                    "status": dict(ss.status), "interrupt": ss.interrupt}
            ss.trips = [t for t in ss.trips if t["thread"] != ss.thread_id] + [trip]
    ph.markdown(pipeline_html(ss.status), unsafe_allow_html=True)


def start_run():
    ss.thread_id = f"{ss.user_id}_{uuid.uuid4().hex[:8]}"  # new checkpoint thread for every generation
    ss.result, ss.status, ss.blocked = {}, fresh_status(), None
    q = build_query(ss.form)
    execute({"messages": [HumanMessage(content=q)], "user_id": ss.user_id, "user_query": q,
             "flight_results": "", "hotel_results": "", "weather_results": "", "currency_results": "",
             "budget_results": "", "itinerary": "", "final_response": "", "llm_calls": 0})


# ---------------------------------------------------------------- navigation
def navbar():
    c = st.columns([3, 1, 1.3, 1, 1])
    c[0].markdown('<div class="brand">✈️ AI <span>Travel Planner</span></div>', unsafe_allow_html=True)
    for col, p in zip(c[1:], ["Home", "Plan Your Trip", "My Trips", "About"]):
        col.button(p, key=f"nav_{p}", on_click=go, args=(p,), use_container_width=True,
                   type="primary" if ss.page == p else "secondary")


# ---------------------------------------------------------------- pages
def page_home():
    st.markdown(H('<div class="hero"><h1>Your Journey, Powered by AI</h1>'
                  '<p>Tell us where you want to go. A team of specialist AI agents finds flights and hotels, checks the weather, '
                  'plans your budget and builds a day-by-day itinerary.</p></div>'), unsafe_allow_html=True)
    st.button("Plan My Trip", type="primary", on_click=go, args=("Plan Your Trip",))
    st.subheader("Popular destinations")
    cols = st.columns(len(DESTS))
    for col, (name, tag, img) in zip(cols, DESTS):
        col.markdown(H(f'<div class="dest"><div class="img" style="background-image:url(https://images.unsplash.com/{img}?auto=format&fit=crop&w=600&q=70)"></div>'
                       f'<div class="t"><b>{name}</b><p class="muted">{tag}</p></div></div>'), unsafe_allow_html=True)
        col.button("Plan this trip", key=f"d_{name}", on_click=quick_start, args=(name,))
    st.subheader("Why plan with us")
    st.markdown(H('<div class="grid">'
                  '<div class="card"><h4>Real data, not guesses</h4><p>Live airport, airline, hotel and weather lookups feed every plan.</p></div>'
                  '<div class="card"><h4>Budget you can trust</h4><p>See where every rupee goes, with currency conversion built in.</p></div>'
                  '<div class="card"><h4>You stay in control</h4><p>Review the draft itinerary and request changes before it is finalised.</p></div></div>'),
                unsafe_allow_html=True)
    st.subheader("AI Travel Planning Process")
    st.markdown(pipeline_html(fresh_status()), unsafe_allow_html=True)


def page_plan():
    if ss.pop("autostart", False):
        st.subheader(f"Planning your trip to {ss.form['dest']}")
        st.caption("Your agents are working. This can take a minute or two.")
        start_run()
        st.rerun()
        return
    if ss.result is not None:
        return dashboard()
    st.subheader("Where would you like to go?")
    f = ss.form
    with st.form("trip"):
        a, b = st.columns(2)
        origin = a.text_input("Starting city (optional)", f["origin"], placeholder="e.g. Mumbai")
        dest = b.text_input("Destination (city or country)", f["dest"], placeholder="e.g. Tokyo, Japan")
        c1, c2, c3 = st.columns(3)
        dep = c1.date_input("Departure date", f["dep"], min_value=date.today())
        ret = c2.date_input("Return date", f["ret"], min_value=date.today())
        trav = c3.number_input("Travellers", 1, 20, f["trav"])
        d1, d2 = st.columns([1, 2])
        budget = d1.number_input("Total budget (₹)", 5000, 10_000_000, f["budget"], step=5000)
        style = d2.radio("Travel style", ["Budget", "Standard", "Luxury"], index=["Budget", "Standard", "Luxury"].index(f["style"]), horizontal=True)
        prefs = st.text_area("Anything else we should know?", f["prefs"], height=80,
                             placeholder="e.g. vegetarian food, no overnight flights, love temples")
        go_btn = st.form_submit_button("Generate My Travel Plan", type="primary")
    with st.expander("Traveller profile"):
        ss.user_id = st.text_input("User ID", ss.user_id)
    if go_btn:
        if not dest.strip():
            st.warning("Enter a destination.")
        elif ret <= dep:
            st.warning("The return date must be after the departure date.")
        else:
            ss.form = dict(origin=origin, dest=dest, dep=dep, ret=ret, trav=int(trav), budget=int(budget), style=style, prefs=prefs)
            st.subheader("Your agents are working")
            start_run()
            st.rerun()


def dashboard():
    f = ss.form
    top = st.columns([4, 1.2, 1.2])
    top[0].subheader(f"Trip to {f['dest']}")
    top[1].button("Modify request", on_click=lambda: ss.update(result=None, interrupt=None, error=None, blocked=None),
                  use_container_width=True)
    if top[2].button("Regenerate", use_container_width=True):
        start_run()
        st.rerun()
    st.markdown("**AI Travel Planning Process**")
    st.markdown(pipeline_html(ss.status), unsafe_allow_html=True)
    r = ss.result

    if ss.blocked:
        st.error(f"We couldn't plan this request. {ss.blocked}")
        return
    if ss.error:
        st.error("Something went wrong while the agents were working. Your inputs are saved, so you can try again.")
        with st.expander("Technical details"):
            st.code(ss.error)
        return

    chips = "".join(f'<span class="chip">{esc(a.replace("_agent", "").title())}</span>' for a in r.get("selected_agents", []))
    if r.get("supervisor_reasoning"):
        st.markdown(H(f'<div class="card"><b>Supervisor plan</b><p class="muted">{esc(r["supervisor_reasoning"])}</p>{chips}</div>'),
                    unsafe_allow_html=True)

    if ss.interrupt is not None and not r.get("final_response"):
        approval_panel()
    elif r.get("final_response"):
        st.success("Your final travel plan is ready.")

    tabs = st.tabs(["✈️ Flights", "🏨 Hotels", "🌦️ Weather", "💰 Budget", "🗓️ Itinerary", "💱 Currency"])
    with tabs[0]:
        tab_flights(r)
    with tabs[1]:
        tab_hotels(r)
    with tabs[2]:
        tab_weather(r)
    with tabs[3]:
        tab_budget(r)
    with tabs[4]:
        tab_itinerary(r)
    with tabs[5]:
        tab_currency(r)


def approval_panel():
    with st.container(border=True):
        st.markdown("#### Review your draft itinerary")
        st.caption("Check the Itinerary tab, then approve it or tell us what to change.")
        with st.form("approve"):
            choice = st.radio("Your decision", ["Approve this plan", "Request changes"], horizontal=True)
            fb = st.text_area("What should change? (only needed for changes)")
            if st.form_submit_button("Submit decision", type="primary"):
                approved = choice.startswith("Approve")
                if not approved and not fb.strip():
                    st.warning("Tell us what to change so the agents can revise the plan.")
                else:
                    execute(Command(resume={"approved": approved, "feedback": fb}), resume=True)
                    st.rerun()


def not_needed(msg="This agent wasn't needed for your request."):
    st.info(msg)


def tab_flights(r):
    t = r.get("flight_results")
    if not t:
        return not_needed()
    with st.container(border=True):
        st.markdown(pretty(t))


def structure_hotels(raw):
    """Turn raw search results into a short list of real hotels, using only what the results say."""
    items = dicts_with(unwrap(parse_blob(raw)), "url")
    src = [{"title": str(i.get("title", ""))[:120], "url": str(i["url"]), "content": str(i.get("content", ""))[:1100]}
           for i in items[:8]]
    if not src:
        return [], src
    urls = {x["url"] for x in src}
    blob = json.dumps(src, ensure_ascii=False)
    prompt = ("Extract specific hotels from ONLY these web search results. Return strict JSON only: "
              '{"hotels":[{"name":"","area":"","description":"max 20 words","price_per_night":"exactly as written in the results, or empty",'
              '"link":"url of the result that mentions it"}]} '
              "Rules: at most 6 hotels; never invent names, prices or links; leave price empty if not stated; "
              "link must be one of the given urls.\n\nResults:\n" + blob)
    hotels = []
    try:
        txt = get_llm().invoke([SystemMessage(content="You extract structured data. Return JSON only."),
                                HumanMessage(content=prompt)]).content
        data = json.loads(txt[txt.index("{"): txt.rindex("}") + 1])
        for h in data.get("hotels", [])[:6]:
            price = str(h.get("price_per_night") or "")
            nums = re.findall(r"\d[\d,]*", price)
            if nums and nums[0] not in blob:
                price = ""
            if h.get("name"):
                hotels.append({"name": str(h["name"]), "area": str(h.get("area") or ""), "description": str(h.get("description") or ""),
                               "price": price, "link": h.get("link") if h.get("link") in urls else ""})
    except Exception:
        pass
    return hotels, src


def tab_hotels(r):
    t = r.get("hotel_results")
    if not t:
        return not_needed()
    cache = ss.setdefault("hotel_cache", {})
    key = str(hash(t))
    if key not in cache:
        with st.spinner("Organising hotel options..."):
            cache[key] = structure_hotels(t)
    hotels, src = cache[key]
    if hotels:
        rows = []
        for h in hotels:
            about = (f'<b>{esc(h["name"])}</b>' + (f' <span class="chip">{esc(h["area"])}</span>' if h["area"] else "")
                     + f'<br><span class="muted">{esc(h["description"])}</span>')
            link = f'<a href="{esc(h["link"])}" target="_blank" rel="noopener">View hotel</a>' if h["link"] else '<span class="muted">Not available</span>'
            price = f'<span class="price">{esc(h["price"])}</span>' if h["price"] else '<span class="muted">Check on site</span>'
            rows.append([about, link, price])
        st.markdown(html_table(["Hotel and description", "Link", "Price per night"], rows), unsafe_allow_html=True)
        st.caption("Taken from live web search results. Confirm prices and availability before booking.")
    elif src:
        rows = []
        for x in src:
            pr = re.search(r"(?:₹|Rs\.?\s?|INR\s?|USD\s?|\$|¥|JPY\s?|€)\s?\d[\d,]*", x["content"])
            rows.append([f'<b>{esc(x["title"][:90])}</b><br><span class="muted">{esc(x["content"][:140])}…</span>',
                         f'<a href="{esc(x["url"])}" target="_blank" rel="noopener">Open page</a>',
                         f'<span class="price">{esc(pr[0])}</span>' if pr else '<span class="muted">Check on site</span>'])
        st.markdown(html_table(["Source and summary", "Link", "Price"], rows), unsafe_allow_html=True)
    else:
        with st.container(border=True):
            st.markdown(pretty(t))
    if src:
        with st.expander("Search sources"):
            for x in src:
                st.markdown(f"- [{x['title'] or x['url']}]({x['url']})")


def tab_weather(r):
    t = r.get("weather_results")
    if not t:
        return not_needed()
    cur_txt, _, fc_txt = t.partition("Forecast:")
    cur, fc = unwrap(parse_blob(cur_txt.replace("Current weather:", ""))), unwrap(parse_blob(fc_txt))
    if cur:
        temp = first_val(cur, ["temp"])
        vals = [("Temperature", f"{temp}°" if temp is not None else None), ("Conditions", first_val(cur, ["condition", "description", "weather", "summary"])),
                ("Humidity", first_val(cur, ["humid"])), ("Wind", first_val(cur, ["wind"]))]
        st.markdown(H('<div class="grid">' + "".join(f'<div>{metric(k, v)}</div>' for k, v in vals if v is not None) + "</div>"),
                    unsafe_allow_html=True)
    rows = max((x for x in ([fc] if isinstance(fc, list) else [v for v in (fc or {}).values() if isinstance(v, list)]) if x and isinstance(x[0], dict)),
               key=len, default=[])
    if rows:
        keep = ("date", "time", "temp", "min", "max", "condition", "description", "rain", "humid", "wind")
        table = [{k.replace("_", " ").title(): v for k, v in x.items() if isinstance(v, (str, int, float)) and any(p in k.lower() for p in keep)} for x in rows[:10]]
        cols = list(dict.fromkeys(k for x in table for k in x))
        st.markdown(html_table(cols, [[esc(x.get(c, "")) for c in cols] for x in table]), unsafe_allow_html=True)
    if not cur and not rows:
        with st.container(border=True):
            st.markdown(pretty(t))
    low = t.lower()
    tips = []
    tv = first_val(cur, ["temp"]) if cur else None
    try:
        tv = float(tv)
        tips += ["Pack light, breathable clothes and stay hydrated."] if tv >= 30 else ["Bring warm layers."] if tv <= 10 else []
    except (TypeError, ValueError):
        pass
    if "rain" in low or "shower" in low:
        tips.append("Rain is possible. Carry a compact umbrella or rain jacket.")
    if tips:
        st.markdown("**Travel tips for this weather**\n\n" + "\n".join(f"- {x}" for x in tips))


def inr_to_local(r):
    c = parse_currency(r.get("currency_results"))
    if not c:
        return None
    if c["frm"] == "INR":
        return c["to"], c["rate"]
    if c["to"] == "INR" and c["rate"]:
        return c["frm"], 1 / c["rate"]
    return None


def tab_budget(r):
    t = r.get("budget_results")
    if not t:
        return not_needed()
    total = ss.form["budget"]
    cats = parse_budget(t)
    loc = inr_to_local(r)
    if len(cats) >= 2:
        spent = sum(cats.values())
        st.markdown(H('<div class="grid">' + metric("Your budget", fmt(total)) + metric("Estimated expenses", fmt(spent))
                      + metric("Remaining", fmt(total - spent)) + "</div>"), unsafe_allow_html=True)
        st.progress(min(spent / total, 1.0), text=f"{spent / total:.0%} of budget used")
        bars = "".join(
            f'<div style="margin:12px 0"><div style="display:flex;justify-content:space-between"><b>{k}</b>'
            f'<span>{fmt(v)}' + (f' <span class="muted">· {loc[0]} {v * loc[1]:,.0f}</span>' if loc else "") + '</span></div>'
            f'<div class="bar"><i style="width:{min(v / total * 100, 100):.0f}%"></i></div></div>' for k, v in cats.items())
        with st.container(border=True):
            st.markdown(H(bars), unsafe_allow_html=True)
        st.caption("Category amounts are read from the Budget Agent's analysis and are estimates.")
    else:
        st.markdown(H('<div class="grid">' + metric("Your budget", fmt(total)) + "</div>"), unsafe_allow_html=True)
        st.info("The Budget Agent gave a written assessment without itemised amounts, so no chart is shown.")
    with st.expander("Full budget analysis", expanded=len(cats) < 2):
        st.markdown(pretty(t))


def tab_itinerary(r):
    final, draft = r.get("final_response"), r.get("itinerary") or (ss.interrupt or {}).get("draft_itinerary", "")
    text = final or draft
    if not text:
        return not_needed("The itinerary appears here once the agents finish.")
    st.caption("Final travel plan" if final else "Draft itinerary, awaiting your approval")
    intro, days = split_days(text)
    if intro:
        with st.container(border=True):
            st.markdown(intro)
    if len(days) >= 2:
        for i, (title, body) in enumerate(days):
            with st.expander(f"📍 {title}", expanded=i == 0):
                st.markdown(body)
    elif not intro:
        with st.container(border=True):
            st.markdown(text)
    st.download_button("Download itinerary", text, file_name=f"itinerary_{ss.form['dest'].split(',')[0].lower().replace(' ', '_')}.md",
                       mime="text/markdown")


def tab_currency(r):
    t = r.get("currency_results")
    if not t:
        return not_needed("Currency conversion wasn't needed for this trip.")
    c = parse_currency(t)
    if not c:
        return st.info(pretty(t).replace("\n", " ") or "No conversion available.")
    st.markdown(H('<div class="grid">' + metric("Exchange rate", f"1 {c['frm']} = {c['rate']:g} {c['to']}")
                  + metric("Converted amount", f"{c['conv']} {c['to']}") + metric("Original amount", f"{c['amt']} {c['frm']}") + "</div>"),
                unsafe_allow_html=True)
    st.caption(f"Rate date: {c['date']} · Source: {c['src']}")
    amt = st.number_input(f"Try an amount in {c['frm']}", 0.0, value=1000.0, step=500.0)
    st.markdown(f"**{amt:,.2f} {c['frm']} = {amt * c['rate']:,.2f} {c['to']}**")


def page_trips():
    st.subheader("My trips")
    if not ss.trips:
        st.info("Trips you generate in this session will appear here.")
        return st.button("Plan a trip", type="primary", on_click=go, args=("Plan Your Trip",))
    for t in reversed(ss.trips):
        f = t["form"]
        with st.container(border=True):
            a, b = st.columns([4, 1])
            a.markdown(f"**{esc(f['dest'])}** from {esc(f['origin'])}  \n{f['dep']} to {f['ret']} · {f['trav']} traveller(s) · {f['style']}")
            if b.button("Open", key=f"open_{t['thread']}"):
                ss.thread_id, ss.form, ss.result = t["thread"], dict(f), dict(t["result"])
                ss.status, ss.interrupt, ss.error, ss.blocked, ss.page = dict(t["status"]), t["interrupt"], None, None, "Plan Your Trip"
                st.rerun()


def page_about():
    st.subheader("About AI Travel Planner")
    st.write("A supervisor agent reads your request and chooses which specialists to run. Each one works on a real data source, "
             "then you review a draft itinerary before the final plan is written.")
    st.markdown(pipeline_html(fresh_status()), unsafe_allow_html=True)
    st.caption("Built with LangGraph, LangChain, Groq, MCP tools and PostgreSQL checkpointing.")


navbar()
{"Home": page_home, "Plan Your Trip": page_plan, "My Trips": page_trips, "About": page_about}[ss.page]()