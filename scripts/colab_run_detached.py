#!/usr/bin/env python3
"""Run a Python experiment script on an active Colab session as a detached OS subprocess.

Avoids Jupyter websocket timeouts on 10-30 min GPU runs, streams remote stdout/stderr incrementally,
and guarantees 100% GPU VRAM cleanup when the child process exits.
"""
import argparse, json, os, subprocess, sys, tempfile, time

def run_cli(cfg, args, input_text=None, check=True, timeout=None):
    cmd = ["colab"]
    if cfg:
        cmd += ["--config", cfg]
    cmd += args
    try:
        return subprocess.run(cmd, input=input_text, text=True, capture_output=True, check=check, timeout=timeout)
    except subprocess.TimeoutExpired:   # `colab exec` can hang when its websocket connects slowly; callers retry
        return subprocess.CompletedProcess(cmd, 124, "", "timed out")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-s", "--session", required=True)
    ap.add_argument("--gpu", default="L4")
    ap.add_argument("--config", default=None)
    ap.add_argument("-f", "--file", required=True, help="Local Python script to upload and execute")
    ap.add_argument("--remote-out", required=True, help="Remote output path, e.g. /content/out.json")
    ap.add_argument("--local-out", required=True, help="Local destination path")
    ap.add_argument("--env-json", required=True, help="JSON dict of environment variables")
    ap.add_argument("--extra", action="append", default=[], help="Extra local modules uploaded next to the job")
    args = ap.parse_args()

    env_dict = json.loads(args.env_json)
    st = run_cli(args.config, ["status", "-s", args.session], check=False)
    st_out = st.stdout + st.stderr
    if st.returncode != 0 or "not found" in st_out.lower() or f"[{args.session}]" not in st_out:
        print(f"[detached] creating session {args.session} (--gpu {args.gpu})...", flush=True)
        cr = run_cli(args.config, ["new", "-s", args.session, "--gpu", args.gpu], check=False)
        if cr.returncode != 0:   # e.g. "Allocation refused": no capacity, or another session on the account
            sys.exit("[detached] could not create the session: " + " ".join((cr.stderr + cr.stdout).split())[-400:])
        print(cr.stdout.strip().splitlines()[-1] if cr.stdout.strip() else "READY", flush=True)

    remote_py = "/content/_detached_job.py"
    run_cli(args.config, ["upload", "-s", args.session, args.file, remote_py])
    for extra in args.extra:
        run_cli(args.config, ["upload", "-s", args.session, extra, "/content/" + os.path.basename(extra)])

    launch_code = f"""
import json, os, signal, subprocess
try: os.killpg(int(open("/content/_job.pid").read()), signal.SIGKILL)
except (FileNotFoundError, ProcessLookupError, ValueError): pass
for fn in ({args.remote_out!r}, {args.remote_out + '.partial'!r}, '/content/_job.log', '/content/_job.rc'):
    try: os.remove(fn)
    except FileNotFoundError: pass
env = os.environ.copy()
env.update(json.loads({json.dumps(env_dict)!r}))
cmd = "python3 -u /content/_detached_job.py > /content/_job.log 2>&1; echo $? > /content/_job.rc"
p = subprocess.Popen(["bash", "-c", cmd], env=env, start_new_session=True)
open("/content/_job.pid", "w").write(str(p.pid))
print("LAUNCHED_PID", p.pid)
"""
    for attempt in range(4):
        lr = run_cli(args.config, ["exec", "-s", args.session], input_text=launch_code, check=False, timeout=90)
        if "LAUNCHED_PID" in lr.stdout:
            break
        print(f"[detached] launch attempt {attempt + 1} failed, retrying", flush=True)
        time.sleep(15)
    else:
        sys.exit("launch failed")
    print(lr.stdout.strip(), flush=True)

    offset = 0
    while True:
        time.sleep(20)
        poll_code = f"""
import json, os
off = {offset}
data = b""
if os.path.exists("/content/_job.log"):
    with open("/content/_job.log", "rb") as f:
        f.seek(off)
        data = f.read(65536)
rc = open("/content/_job.rc").read().strip() if os.path.exists("/content/_job.rc") else None
print("POLL_JSON:" + json.dumps({{"n": len(data), "txt": data.decode("utf-8", "replace"), "rc": rc}}))
"""
        pr = run_cli(args.config, ["exec", "-s", args.session], input_text=poll_code, check=False, timeout=45)
        for line in pr.stdout.splitlines():
            if line.startswith("POLL_JSON:"):
                info = json.loads(line[len("POLL_JSON:"):])
                offset += info["n"]
                for l in info["txt"].splitlines():
                    if l.startswith("[") or "Error" in l or "Traceback" in l or "Assertion" in l or "PASSED" in l:
                        if "warn" not in l.lower():
                            print(l, flush=True)
                if info["rc"] is not None and info["n"] == 0:
                    rc = int(info["rc"])
                    if rc != 0:
                        tail = run_cli(args.config, ["exec", "-s", args.session],
                                       input_text='print(open("/content/_job.log").read()[-3000:])', check=False, timeout=60)
                        print(f"[detached] job exited rc={rc}:\n{tail.stdout}", flush=True)
                    for _ in range(3):
                        dl = run_cli(args.config, ["download", "-s", args.session, args.remote_out, args.local_out], check=False, timeout=300)
                        if dl.returncode == 0 or rc != 0:
                            break
                        time.sleep(10)
                    if dl.returncode != 0:
                        run_cli(args.config, ["download", "-s", args.session, args.remote_out + ".partial", args.local_out + ".partial"], check=False, timeout=300)
                    sys.exit(rc or (dl.returncode and 1))

if __name__ == "__main__":
    main()
