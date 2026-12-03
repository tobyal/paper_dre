import importlib.metadata as md
import json, os, platform, subprocess, sys
from datetime import datetime, timezone
from mixwell import ROOT

def command(*args):
    p = subprocess.run(args, capture_output=True, text=True)
    return {"exit_code": p.returncode, "stdout": p.stdout.strip(), "stderr": p.stderr.strip()}

def inspect():
    result = dict(timestamp=datetime.now(timezone.utc).isoformat(), os=platform.platform(),
                  python=sys.version, executable=sys.executable, cpu=command("lscpu"),
                  memory=command("free", "-b"), gpu=command("nvidia-smi"),
                  compiler=command("g++", "--version"), cpu_threads=1,
                  cpu_flags="-O3 -std=c++17 -shared -fPIC -ffp-contract=off (no fast-math)",
                  gpu_flags="GLSL 430; driver default optimization/FMA; no source rewriting",
                  upstream_sha=command("git", "-C", str(ROOT/"upstream/mixwell-2026"), "rev-parse", "HEAD"),
                  project_sha=command("git", "rev-parse", "HEAD"),
                  libraries={})
    for name in ["numpy", "scipy", "moderngl", "glcontext", "pytest", "Pillow", "matplotlib", "PyYAML", "pypdf"]:
        try: result["libraries"][name] = md.version(name)
        except md.PackageNotFoundError: result["libraries"][name] = None
    try:
        import moderngl
        c = moderngl.create_standalone_context(backend="egl", require=430)
        result["opengl"] = {k:v for k,v in c.info.items() if k.startswith("GL_")}
        result["real_gpu"] = "NVIDIA" in c.info["GL_VENDOR"]
        c.release()
    except Exception as e: result["gpu_error"] = repr(e)
    return result

if __name__ == "__main__":
    r = inspect()
    (ROOT/"experiments/environment.json").write_text(json.dumps(r, indent=2))
    print(json.dumps(r, indent=2))
