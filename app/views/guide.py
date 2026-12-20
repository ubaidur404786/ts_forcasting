# User-guide page: step-by-step walkthrough of the dashboard with real screenshots.
# Opened by app/dashboard.py (st.navigation); not run on its own. Images: app/static/guide/*.png
from pathlib import Path

import streamlit as st

from app.components import ui

IMG = Path(__file__).resolve().parents[1] / "static" / "guide"

ui.hero("Help · User guide", "How to use EvidenceCast, step by step",
        "A 5-minute tour for first-time visitors. No coding needed: pick a moment in time, read the "
        "forecast, see what pushed it up or down, then check whether you can trust it.")

ui.section("Before you start")
ui.cards([("What you need", "Just a browser.", "Nothing to install or upload. The app is read-only."),
          ("Waiting time", "~20 s per forecast", "Free shared CPU. First visit after a pause: ~1 min."),
          ("The data", "One French household", "Hourly electricity use in kW, 2006–2010 (UCI).")])

STEPS = [
    ("story", "Step 1 · Read the story",
     "Open <b>The story</b> in the left menu. It explains in plain words what the app does and "
     "shows the key numbers. Start here if you have never seen the project."),
    ("forecast", "Step 2 · Pick a moment and read the forecast",
     "Open <b>1 · Forecast</b>. Use the <b>Dataset</b> switch in the left menu to choose one "
     "household (kW) or the whole French grid (MW). Use the <b>Forecast start</b> slider in the left menu to choose a "
     "moment. The <span style='color:#1A73E8'><b>blue line</b></span> is the forecast for the next "
     "24 hours, the <b>black line</b> is what really happened, and the grey line is the past week "
     "the model looked at. The cards on top show the expected energy, the peak and the error."),
    ("evidence", "Step 3 · See what pushed the forecast up or down",
     "Open <b>2 · Evidence</b>. <span style='color:#E8710A'><b>Orange</b></span> bars pushed the "
     "forecast up, <span style='color:#12A4B6'><b>cyan</b></span> bars pushed it down. The "
     "<b>Additivity check</b> card confirms that baseline + all evidence equals the forecast exactly."),
    ("investigate", "Step 4 · Check whether the story is believable",
     "Open <b>3 · Investigate</b>. <b>Surprises</b> flags hours where reality differed a lot from "
     "the forecast. <b>What-if</b> removes one signal and reruns the model. <b>Candidate drivers</b> "
     "runs a statistical test. These are hints to explore, not proof of a cause."),
    ("scenario", "Step 5 · Try a what-if scenario",
     "Open <b>Scenario lab</b>. Choose a signal, how many recent hours to edit and what to replace "
     "them with. The chart compares the original and the edited forecast. This shows how sensitive "
     "the model is, not what would physically happen."),
    ("workspace", "Step 6 · Browse saved investigation reports",
     "Open <b>Investigation workspace</b> and pick a dataset and an event in the left menu. Each "
     "report puts three separate rankings side by side: model evidence, what-if sensitivity and a "
     "statistical test."),
    ("monitoring", "Step 7 · See how the model held up over time",
     "Open <b>Monitoring</b>. It replays the held-out test period one forecast at a time and shows "
     "the rolling error and input drift. It is a replay, not live traffic."),
    ("benchmark", "Step 8 · Compare with other models",
     "Open <b>Benchmark</b>. Every model forecast the same unseen weeks; lower is better. A simpler "
     "model is slightly more accurate here, and we say so. Forecast-SEA's advantage is that it "
     "explains every forecast exactly."),
    ("how", "Step 9 · Look under the hood (optional)",
     "Open <b>How it works</b> for the architecture diagram and a short glossary. "
     "<b>System</b> lists the saved models and the runtime."),
]

for img, title, text in STEPS:
    ui.section(title)
    left, right = st.columns([2, 3], vertical_alignment="center")
    left.markdown(f"<div class='ec-story'>{text}</div>", unsafe_allow_html=True)
    right.image(str(IMG / f"{img}.png"), width="stretch")

ui.section("Stuck?")
ui.note("Open <b>Questions? Plain-English FAQ</b> in the left menu for answers to common questions. "
        "If a page shows an error, reload it; a sleeping app may need a minute to wake up.")
