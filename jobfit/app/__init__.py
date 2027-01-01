"""Dashboard (Day 7).

  data.py           everything the pages show, as plain Python (no Streamlit),
                    so it is tested on Windows too
  streamlit_app.py  the pages: Feed, Notices, Tracker, Insights, Sources, Profile

Run it in Ubuntu (WSL), where Streamlit's compiled files are not blocked:

    python -m streamlit run jobfit/app/streamlit_app.py

(.streamlit/config.toml holds the colours and server options), then open http://localhost:8501 in your Windows browser.
"""