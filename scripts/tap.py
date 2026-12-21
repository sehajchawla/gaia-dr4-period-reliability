"""Minimal Gaia archive TAP helper (sync for small, async for large queries)."""
import subprocess, time, re, sys, io
import pandas as pd

BASE = "https://gea.esac.esa.int/tap-server/tap"


def _curl(args):
    r = subprocess.run(["curl", "-s", "-m", "900"] + args, capture_output=True, text=True)
    return r.stdout


def sync(query, out=None):
    txt = _curl([f"{BASE}/sync", "--data-urlencode", "REQUEST=doQuery", "--data-urlencode", "LANG=ADQL",
                 "--data-urlencode", "FORMAT=csv", "--data-urlencode", f"QUERY={query}"])
    if txt.lstrip().startswith("<"):
        if "overloaded" not in txt:
            raise RuntimeError(txt[:2000])
        import tempfile, os                      # sync queue full: run the same query as an async job
        fd, tmp = tempfile.mkstemp(suffix=".csv"); os.close(fd)
        asyncq(query, tmp); txt = open(tmp).read(); os.remove(tmp)
    if out:
        open(out, "w").write(txt)
    return pd.read_csv(io.StringIO(txt))


def asyncq(query, out):
    hdr = subprocess.run(["curl", "-s", "-i", "-m", "120", f"{BASE}/async", "--data-urlencode", "REQUEST=doQuery",
                          "--data-urlencode", "LANG=ADQL", "--data-urlencode", "FORMAT=csv", "--data-urlencode", "PHASE=RUN",
                          "--data-urlencode", f"QUERY={query}"], capture_output=True, text=True).stdout
    loc = re.search(r"[Ll]ocation:\s*(\S+)", hdr).group(1)
    while True:
        ph = _curl([f"{loc}/phase"]).strip()
        if ph in ("COMPLETED", "ERROR", "ABORTED"):
            break
        time.sleep(5)
    if ph != "COMPLETED":
        raise RuntimeError(_curl([loc])[:3000])
    subprocess.run(["curl", "-s", "-L", "-m", "1800", "-o", out, f"{loc}/results/result"], check=True)
    return out


if __name__ == "__main__":
    print(sync(sys.argv[1]))
