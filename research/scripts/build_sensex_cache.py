"""Build the SENSEX full minute cache (same format as _nifty_days_full.pkl) by reusing ema_pullback_scalp.build."""
import importlib.util
from pathlib import Path
spec = importlib.util.spec_from_file_location("e", "research/scripts/ema_pullback_scalp.py")
e = importlib.util.module_from_spec(spec); spec.loader.exec_module(e)
import glob
src = Path("research/scripts/ema_pullback_scalp.py").read_text()
src = (src.replace('index_NIFTY.parquet', 'index_SENSEX.parquet').replace('options_NIFTY_*', 'options_SENSEX_*')
       .replace('_nifty_days_full.pkl', '_sensex_days_full.pkl').replace('min(wk) - 300', 'min(wk) - 1000')
       .replace('max(wk) + 300', 'max(wk) + 1000'))
ns = {}
exec(compile(src.split("\ndef ema(")[0], "sx", "exec"), ns)
ns["build"]()
