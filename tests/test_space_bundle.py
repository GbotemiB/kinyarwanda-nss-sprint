import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _bundle(tmp_path):
    out = tmp_path / "space"
    subprocess.run(["bash", str(ROOT / "deploy" / "space" / "make_space.sh"), str(out)], check=True, capture_output=True)
    return out, {p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file()}


def test_bundle_has_what_the_space_needs(tmp_path):
    _, files = _bundle(tmp_path)
    for f in ["Dockerfile", "README.md", "requirements-app.txt", "download_models.py", "app/server.py", "app/engine.py",
              "app/static/index.html", "app/phrases/ky_everyday.csv", "app/phrases/en_everyday.csv", "src/models.py"]:
        assert f in files


def test_bundle_has_no_private_files(tmp_path):
    _, files = _bundle(tmp_path)
    assert not any(f.startswith(("data/", "results/", "paper/", "runs/")) for f in files)
    assert not any(f.endswith("_cdli.csv") or f.endswith(".env") or f.endswith(".wav") for f in files)


def test_bundle_has_every_src_module_the_app_imports(tmp_path):
    """Import the app from the bundle in a fresh interpreter: a missing src/ file fails here, not on the Space."""
    out, _ = _bundle(tmp_path)
    code = "import sys; sys.path.insert(0, 'app'); import server, engine; print(engine.available_groups())"
    result = subprocess.run(["python", "-c", code], cwd=out, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "['everyday']"


def test_space_readme_points_docker_at_the_server_port():
    readme = (ROOT / "deploy" / "space" / "README.md").read_text()
    dockerfile = (ROOT / "deploy" / "space" / "Dockerfile").read_text()
    assert "sdk: docker" in readme and "app_port: 7860" in readme
    assert '"--port", "7860"' in dockerfile and '"--host", "0.0.0.0"' in dockerfile
