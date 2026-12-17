"""The Admin view switch: the browser's localStorage key `is_kartify_admin`.

    is_kartify_admin = false                            created by the app on a browser's first visit (Admin hidden)
    localStorage.setItem('is_kartify_admin', 'true')    in the browser console, or edit the value in DevTools →
                                                        Application → Local Storage: the Admin page appears
    localStorage.setItem('is_kartify_admin', 'false')   hides it again
    ?admin=on / ?admin=off                              on any page URL: sets the key to true / false (handy on a phone)

Streamlit runs in Python on the server, so a small JS component (Streamlit custom components v2) reads the key in the
browser and sends it back as component state. It also watches the key, so a change in the console or another tab is
picked up within a couple of seconds, without a reload.

This is a view switch, not security: anyone can set the key in their own browser. To protect the controls on a public
deployment, also set KARTIFY_ADMIN_PASSWORD (ui/admin.py then asks for it before anything can be changed).
"""
from __future__ import annotations

import streamlit as st

KEY = "is_kartify_admin"
WIDGET_KEY = "kartify_admin_flag"

_JS = """
export default function (component) {
  const { data, setStateValue } = component;
  const KEY = (data && data.key) || "is_kartify_admin";
  const read = () => {
    try {
      const v = window.localStorage.getItem(KEY);
      return v !== null && ["true", "1", "yes", "on"].includes(String(v).trim().replace(/^"|"$/g, "").toLowerCase());
    } catch (e) { return false; }                       // storage blocked (private mode, policies): Admin stays off
  };
  try {
    if (data && typeof data.set === "boolean") window.localStorage.setItem(KEY, data.set ? "true" : "false");  // ?admin=on|off
    else if (window.localStorage.getItem(KEY) === null) window.localStorage.setItem(KEY, "false");  // visible, off by default
  } catch (e) {}
  let known = data ? data.known : null;                // what the server already has: send only real changes
  const report = () => { const v = read(); if (v !== known) { known = v; setStateValue("admin", v); } };
  report();
  if (window.__kartifyAdminPoll) clearInterval(window.__kartifyAdminPoll);
  window.__kartifyAdminPoll = setInterval(report, 1500);   // same-tab console changes fire no "storage" event
  if (window.__kartifyAdminStorage) window.removeEventListener("storage", window.__kartifyAdminStorage);
  window.__kartifyAdminStorage = (e) => { if (e.key === KEY || e.key === null) report(); };   // other tabs
  window.addEventListener("storage", window.__kartifyAdminStorage);
}
"""

_component = None


def _mount():
    global _component
    if _component is None:
        _component = st.components.v2.component("kartify_admin_flag", js=_JS)
    return _component


def sync() -> bool | None:
    """Call once per run, before st.navigation. Returns True/False once the browser has answered, None before that."""
    ss = st.session_state
    want = str(st.query_params.get("admin", "")).lower()
    data = {"key": KEY, "known": ss.get("is_admin")}
    if want in ("on", "true", "1", "off", "false", "0"):
        data["set"] = want in ("on", "true", "1")
        ss["_admin_set"] = data["set"]
        del st.query_params["admin"]
    elif "_admin_set" in ss:                    # keep sending it until the browser has confirmed the new value
        data["set"] = ss["_admin_set"]
    st.markdown(f"<style>.st-key-{WIDGET_KEY}{{display:none}}</style>", unsafe_allow_html=True)
    result = _mount()(key=WIDGET_KEY, data=data, default={"admin": None}, on_admin_change=lambda: None)
    value = getattr(result, "admin", None)
    if value is not None and ss.get("_admin_set") in (None, value):
        ss.pop("_admin_set", None)
        ss["is_admin"] = bool(value)
    return ss.get("is_admin")


def is_admin() -> bool:
    return bool(st.session_state.get("is_admin"))
